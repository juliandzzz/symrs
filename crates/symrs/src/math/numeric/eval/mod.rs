//! Bounded numerical evaluation of the exact scalar expression DAG.
//!
//! All input symbols need explicit values at one common precision. Domain
//! guards are checked before evaluation; known guards are decided with exact
//! rational arithmetic over the supplied binary values, and undecidable guards
//! fail closed rather than being assumed true.

mod algebraic;
pub(super) mod certified;
mod evaluator;
mod exact;
mod power;
mod special;
pub(super) use power::{rational_power, rational_power_sign};
pub use special::{EXP_INTEGRAL_E_ORDER_ERROR, SpecialKernel};

use std::collections::BTreeMap;

use thiserror::Error;

use super::special_eval::{SpecialEvalError, SpecialFunction};
use crate::math::{BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal};
use crate::{Expr, Symbol};

use evaluator::NumericEvaluator;

/// Maximum number of distinct expression nodes inspected by one evaluation.
pub const MAX_NUMERIC_EVALUATION_NODES: usize = 4_096;
/// Maximum recursive expression depth inspected by one evaluation.
pub const MAX_NUMERIC_EVALUATION_DEPTH: usize = 256;
const PRODUCT_LOG_HEADS: [&str; 3] = ["ProductLog", "productlog", "product_log"];

/// Fractional working precision that exactly embeds every finite binary64 input.
/// Extra low bits avoid rounding away f64 subnormals before the final cast.
#[must_use]
pub fn binary64_work_precision() -> BinaryPrecision {
    BinaryPrecision::new(1074 + f64::MANTISSA_DIGITS * 2)
        .expect("binary64 working precision is within the fixed-point limit")
}

pub(super) fn underflows_binary64(value: &num_rational::BigRational) -> bool {
    use num_traits::{ToPrimitive, Zero};
    !value.is_zero() && value.to_f64() == Some(0.0)
}

/// Raises a binary64 base to an integer power without overflowing the
/// positive power before taking a representable reciprocal.
#[must_use]
pub fn binary64_integer_power(base: f64, exponent: i32) -> f64 {
    if exponent >= 0 {
        base.powi(exponent)
    } else if exponent == i32::MIN {
        let reciprocal = base.recip();
        reciprocal.powi(i32::MAX) * reciprocal
    } else {
        base.recip().powi(-exponent)
    }
}

/// Errors from evaluating exact expression DAGs at finite binary precision.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum NumericEvaluationError {
    /// Evaluation was interrupted by the caller or a deadline.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// A value-level operation failed.
    #[error(transparent)]
    HighPrecision(HighPrecisionError),
    /// A symbol has no binding in the supplied environment.
    #[error("symbol {0} has no numerical binding")]
    UnboundSymbol(String),
    /// A function head is outside the supported numerical subset.
    #[error("numerical evaluation does not support function {0}")]
    UnsupportedFunction(String),
    /// A supported function received the wrong number of arguments.
    #[error("function {function} expects {expected} arguments, received {actual}")]
    FunctionArity {
        function: String,
        expected: usize,
        actual: usize,
    },
    /// An evaluation attempted to use a real binary64 special function at higher precision.
    #[error(
        "function {function} is only supported at binary64 precision, requested {requested} fractional bits"
    )]
    SpecialFunctionPrecision { function: String, requested: u32 },
    /// A real special-function kernel rejected the supplied point.
    #[error("cannot evaluate {function}: {source}")]
    SpecialFunction {
        function: String,
        source: SpecialEvalError,
    },
    /// A function requiring a real input received a non-real value.
    #[error("real function {0} requires a real-valued argument")]
    NonRealFunctionArgument(String),
    /// The finite result exceeds the binary64 representation.
    #[error("numeric result is not representable as a finite f64")]
    Binary64Range,
    /// A real-only expression evaluation produced a nonzero imaginary component.
    #[error("real evaluation produced a nonzero imaginary component")]
    NonRealResult,
    /// An explicit source guard is false at the supplied exact numeric values.
    #[error("source domain condition is false: {0}")]
    DomainViolation(String),
    /// A source guard could not be decided within the exact supported subset.
    #[error("source domain condition is undecidable: {0}")]
    UndeterminedDomainPredicate(String),
    /// A real-valued source predicate was applied to non-real values.
    #[error("real domain predicate {0} received a non-real argument")]
    NonRealDomainPredicate(String),
    /// An expression or exact guard check exceeded an explicit resource limit.
    #[error("numeric evaluation resource limit reached: {resource} (limit {limit})")]
    ResourceLimit {
        resource: &'static str,
        limit: usize,
    },
}

impl From<HighPrecisionError> for NumericEvaluationError {
    fn from(error: HighPrecisionError) -> Self {
        match error {
            HighPrecisionError::Cancelled(e) => Self::Cancelled(e),
            HighPrecisionError::Domain(reason) => Self::DomainViolation(reason.to_owned()),
            other => Self::HighPrecision(other),
        }
    }
}

/// Checks only the explicit source-domain conditions, without evaluating the result.
/// Bindings retain the exact values read by the domain checker.
pub fn check_source_conditions(
    conditions: &[crate::DomainCondition],
    bindings: &BTreeMap<Symbol, HighPrecisionComplex>,
) -> Result<(), NumericEvaluationError> {
    NumericEvaluator::new(bindings, binary64_work_precision()).check_conditions(conditions)
}

/// Evaluates a finite real result for a binary64 consumer.
/// Rational-only DAGs round once, directly from the exact result.
pub fn evaluate_real_binary64(
    expression: &Expr,
    bindings: &BTreeMap<Symbol, HighPrecisionReal>,
) -> Result<f64, NumericEvaluationError> {
    let precision = binary64_work_precision();
    let bindings = bindings
        .iter()
        .map(|(symbol, value)| {
            value
                .with_precision(precision)
                .map(|value| (symbol.clone(), HighPrecisionComplex::from_real(value)))
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    let mut evaluator = NumericEvaluator::new(&bindings, precision).for_binary64();
    evaluator.check_conditions(expression.domain_conditions())?;
    let result = if let Some(exact) = evaluator.exact_value(expression)? {
        use num_traits::ToPrimitive;
        exact
            .as_rational()
            .ok_or(NumericEvaluationError::NonRealResult)?
            .to_f64()
    } else {
        let value = evaluator.evaluate(expression, 0)?;
        if !value.imaginary().is_zero() {
            return Err(NumericEvaluationError::NonRealResult);
        }
        value.real().to_f64()
    };
    result
        .filter(|value| value.is_finite())
        .ok_or(NumericEvaluationError::Binary64Range)
}

/// Evaluates an expression to a finite real value at explicit binary precision.
///
/// Certified special-function kernels refine their enclosures before binary rounding.
/// Binary64-only heads reject higher precision. Source guards use exact bindings.
pub fn evaluate_real(
    expression: &Expr,
    bindings: &BTreeMap<Symbol, HighPrecisionReal>,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, NumericEvaluationError> {
    let complex_bindings = bindings
        .iter()
        .map(|(symbol, value)| {
            (
                symbol.clone(),
                HighPrecisionComplex::from_real(value.clone()),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let value = evaluate_complex(expression, &complex_bindings, precision)?;
    if !value.imaginary().is_zero() {
        return Err(NumericEvaluationError::NonRealResult);
    }
    Ok(value.real().clone())
}

/// Evaluates an expression to a finite complex value at explicit binary precision.
///
/// Certified special functions accept complex arguments on their supported branches.
/// Other function heads retain their real argument restrictions.
pub fn evaluate_complex(
    expression: &Expr,
    bindings: &BTreeMap<Symbol, HighPrecisionComplex>,
    precision: BinaryPrecision,
) -> Result<HighPrecisionComplex, NumericEvaluationError> {
    for value in bindings.values() {
        if value.precision() != precision {
            return Err(HighPrecisionError::PrecisionMismatch {
                left: precision.bits(),
                right: value.precision().bits(),
            }
            .into());
        }
    }
    let mut evaluator = NumericEvaluator::new(bindings, precision);
    evaluator.check_conditions(expression.domain_conditions())?;
    evaluator.evaluate(expression, 0)
}

#[derive(Clone, Copy)]
enum NumericFunction {
    Pi,
    E,
    ImaginaryUnit,
    Abs,
    Exp,
    Log,
    LogAbs,
    RealPower,
    Power,
    Sqrt,
    Sin,
    Cos,
    Tan,
    Cot,
    Sec,
    Csc,
    Sinh,
    Cosh,
    Tanh,
    Coth,
    Sech,
    Csch,
    ArcSin,
    ArcCos,
    ArcTan,
    ArcTan2XY,
    ArcTan2YX,
    ArcCot,
    ArcSec,
    ArcCsc,
    ArcSinh,
    ArcCosh,
    ArcTanh,
    ArcCoth,
    ArcSech,
    ArcCsch,
    Heaviside,
    Special(SpecialHead),
}

#[derive(Clone, Copy)]
enum SpecialHead {
    Unary(SpecialFunction),
    LogGamma,
    Bessel(fn(i32) -> SpecialFunction),
    PolyGamma,
    PolyLog,
    ExpIntegralE,
    ProductLog,
}

impl NumericFunction {
    fn parse(name: &str, actual: usize) -> Result<Self, NumericEvaluationError> {
        use SpecialFunction as S;
        use SpecialHead::{Bessel, Unary};
        let head = match name {
            "Pi" => Self::Pi,
            "E" => Self::E,
            "I" => Self::ImaginaryUnit,
            "abs" | "Abs" => Self::Abs,
            "exp" | "Exp" => Self::Exp,
            "log" | "Log" | "ln" => Self::Log,
            "log_abs" => Self::LogAbs,
            "real_power" | "RealPower" => Self::RealPower,
            "Power" | "power" => Self::Power,
            "sqrt" | "Sqrt" => Self::Sqrt,
            "sin" | "Sin" => Self::Sin,
            "cos" | "Cos" => Self::Cos,
            "tan" | "Tan" => Self::Tan,
            "cot" | "Cot" => Self::Cot,
            "sec" | "Sec" => Self::Sec,
            "csc" | "Csc" => Self::Csc,
            "sinh" | "Sinh" => Self::Sinh,
            "cosh" | "Cosh" => Self::Cosh,
            "tanh" | "Tanh" => Self::Tanh,
            "coth" | "Coth" => Self::Coth,
            "sech" | "Sech" => Self::Sech,
            "csch" | "Csch" => Self::Csch,
            "ArcSin" | "arcsin" | "asin" => Self::ArcSin,
            "ArcCos" | "arccos" | "acos" => Self::ArcCos,
            "ArcTan" | "arctan" | "atan" if actual == 2 => Self::ArcTan2XY,
            "atan2" | "ArcTan2" => Self::ArcTan2YX,
            "ArcTan" | "arctan" | "atan" => Self::ArcTan,
            "ArcCot" | "arccot" | "acot" => Self::ArcCot,
            "ArcSec" | "arcsec" | "asec" => Self::ArcSec,
            "ArcCsc" | "arccsc" | "acsc" => Self::ArcCsc,
            "ArcSinh" | "arcsinh" | "asinh" => Self::ArcSinh,
            "ArcCosh" | "arccosh" | "acosh" => Self::ArcCosh,
            "ArcTanh" | "arctanh" | "atanh" => Self::ArcTanh,
            "ArcCoth" | "arccoth" | "acoth" => Self::ArcCoth,
            "ArcSech" | "arcsech" | "asech" => Self::ArcSech,
            "ArcCsch" | "arccsch" | "acsch" => Self::ArcCsch,
            "Heaviside" => Self::Heaviside,
            "gamma" | "Gamma" => Self::Special(Unary(S::Gamma)),
            "lgamma" => Self::Special(Unary(S::LogAbsGamma)),
            "LogGamma" | "loggamma" | "log_gamma" => Self::Special(SpecialHead::LogGamma),
            "digamma" | "Digamma" => Self::Special(Unary(S::Digamma)),
            "trigamma" | "Trigamma" => Self::Special(Unary(S::PolyGamma(1))),
            "PolyGamma" | "Polygamma" | "polygamma" => Self::Special(SpecialHead::PolyGamma),
            "zeta" | "Zeta" => Self::Special(Unary(S::Zeta)),
            "erf" | "Erf" => Self::Special(Unary(S::Erf)),
            "Erfc" | "erfc" => Self::Special(Unary(S::Erfc)),
            "Erfi" | "erfi" => Self::Special(Unary(S::Erfi)),
            "BesselJ" | "besselj" => Self::Special(Bessel(S::BesselJ)),
            "BesselY" | "bessely" => Self::Special(Bessel(S::BesselY)),
            "BesselI" | "besseli" => Self::Special(Bessel(S::BesselI)),
            "BesselK" | "besselk" => Self::Special(Bessel(S::BesselK)),
            "EllipticK" | "elliptic_k" => Self::Special(Unary(S::EllipticK)),
            "EllipticE" | "elliptic_e" => Self::Special(Unary(S::EllipticE)),
            "ExpIntegralEi" | "Ei" => Self::Special(Unary(S::ExpIntegralEi)),
            "LogIntegral" | "log_integral" | "li" => Self::Special(Unary(S::LogIntegral)),
            "ExpIntegralE" | "expintegrale" | "exp_integral_e" => {
                Self::Special(SpecialHead::ExpIntegralE)
            }
            name if PRODUCT_LOG_HEADS.contains(&name) => Self::Special(SpecialHead::ProductLog),
            "SinIntegral" | "Si" => Self::Special(Unary(S::SinIntegral)),
            "CosIntegral" | "Ci" => Self::Special(Unary(S::CosIntegral)),
            "FresnelS" | "fresnels" => Self::Special(Unary(S::FresnelS)),
            "FresnelC" | "fresnelc" => Self::Special(Unary(S::FresnelC)),
            "Li2" => Self::Special(Unary(S::Dilog)),
            "PolyLog" | "polylog" => Self::Special(SpecialHead::PolyLog),
            _ => return Err(NumericEvaluationError::UnsupportedFunction(name.to_owned())),
        };
        let expected = match head {
            Self::Pi | Self::E | Self::ImaginaryUnit => 0,
            Self::RealPower | Self::Power | Self::ArcTan2XY | Self::ArcTan2YX => 2,
            Self::Special(
                Bessel(_)
                | SpecialHead::PolyGamma
                | SpecialHead::PolyLog
                | SpecialHead::ExpIntegralE,
            ) => 2,
            Self::Special(SpecialHead::ProductLog) if actual == 2 => 2,
            _ => 1,
        };
        if expected != actual {
            return Err(NumericEvaluationError::FunctionArity {
                function: name.to_owned(),
                expected,
                actual,
            });
        }
        Ok(head)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Signed};

    use super::{
        NumericEvaluationError, SpecialEvalError, check_source_conditions, evaluate_complex,
        evaluate_real,
    };
    use crate::math::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};
    use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DOMAIN_PREDICATE};
    use crate::{DomainCondition, Expr, Symbol};

    fn precision() -> BinaryPrecision {
        BinaryPrecision::new(192).unwrap()
    }

    fn real(numerator: i64, denominator: i64) -> HighPrecisionReal {
        HighPrecisionReal::from_rational(
            &BigRational::new(BigInt::from(numerator), BigInt::from(denominator)),
            precision(),
        )
        .unwrap()
    }

    fn exact(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn real_bindings(name: &str, value: HighPrecisionReal) -> BTreeMap<Symbol, HighPrecisionReal> {
        BTreeMap::from([(Symbol::new(name), value)])
    }

    #[test]
    fn binary64_reciprocals_round_once_after_exact_arithmetic() {
        let x = Expr::symbol("x");
        for (exponent, point, expected) in [(-1, 1e100, 1e-100_f64), (-2, 1e155, 1e-310)] {
            let source = Expr::pow(x.clone(), exponent).unwrap();
            let bound =
                HighPrecisionReal::from_f64(point, super::binary64_work_precision()).unwrap();
            let bindings = real_bindings("x", bound);
            let value = super::evaluate_real_binary64(&source, &bindings).unwrap();
            assert_eq!(value.to_bits(), expected.to_bits());
            let compiled = crate::math::CompiledEvaluator::compile(&source).unwrap();
            assert_eq!(
                compiled.evaluate_binary64(&bindings).unwrap().to_bits(),
                value.to_bits()
            );
        }
    }

    #[test]
    fn binary64_evaluates_integer_bessel_and_heaviside() {
        let x = Expr::symbol("x");
        let bindings = |point| {
            real_bindings(
                "x",
                HighPrecisionReal::from_f64(point, super::binary64_work_precision()).unwrap(),
            )
        };
        let bessel = Expr::apply("BesselJ", [Expr::integer(0), x.clone()]);
        let value = super::evaluate_real_binary64(&bessel, &bindings(1.0)).unwrap();
        assert!((value - 0.765_197_686_557_966_6).abs() <= 2.0 * f64::EPSILON);
        let step = Expr::apply("Heaviside", [x]);
        for (point, expected) in [(-1.0, 0.0), (-0.0, 0.5), (1.0, 1.0)] {
            assert_eq!(
                super::evaluate_real_binary64(&step, &bindings(point)).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn real_atanh_dispatch_checks_the_source_interval() {
        let function = Expr::apply("ArcTanh", [Expr::symbol("x")]);
        let value = evaluate_real(&function, &real_bindings("x", real(1, 2)), precision()).unwrap();
        assert!((value.to_f64().unwrap() - 0.5_f64.atanh()).abs() <= f64::EPSILON);
        for value in [real(-1, 1), real(1, 1), real(2, 1)] {
            assert!(matches!(
                evaluate_real(&function, &real_bindings("x", value), precision()),
                Err(NumericEvaluationError::DomainViolation(_))
            ));
        }
    }

    #[test]
    fn tangent_derivative_retains_and_proves_nonzero_cosine_guard() {
        let x = Expr::symbol("x");
        let tangent = Expr::apply("tan", [x]);
        let derivative = crate::differentiate(&tangent, &Symbol::new("x")).unwrap();
        assert!(!derivative.domain_conditions().is_empty());
        let value = evaluate_real(&derivative, &real_bindings("x", real(1, 2)), precision())
            .unwrap()
            .to_f64()
            .unwrap();
        assert!((value - 0.5_f64.cos().powi(-2)).abs() <= 2.0 * f64::EPSILON);
    }

    #[test]
    fn evaluates_exact_rational_dag_with_explicit_real_bindings() {
        let x = Expr::symbol("x");
        let expression = Expr::add([Expr::pow(x, 2).unwrap(), Expr::rational(1, 3).unwrap()]);
        let value =
            evaluate_real(&expression, &real_bindings("x", real(2, 3)), precision()).unwrap();
        let error = (value.to_rational() - exact(7, 9)).abs();
        assert!(error < BigRational::new(BigInt::from(8), BigInt::one() << 192));
    }

    #[test]
    fn evaluates_supported_real_functions_and_checks_their_domains() {
        let log_two = Expr::apply("log", [Expr::integer(2)]);
        let log_value = evaluate_real(&log_two, &BTreeMap::new(), precision()).unwrap();
        let reference = BigRational::new(
            BigInt::parse_bytes(b"69314718055994530941723212145817656807550013436026", 10).unwrap(),
            BigInt::from(10).pow(50),
        );
        assert!(
            (log_value.to_rational() - reference).abs()
                < BigRational::new(BigInt::one(), BigInt::from(10).pow(45))
        );

        let x = Expr::symbol("x");
        let log_x = Expr::apply("log", [x.clone()]);
        let zero_binding = real_bindings("x", real(0, 1));
        assert!(matches!(
            evaluate_real(&log_x, &zero_binding, precision()),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
        let negative_binding = real_bindings("x", real(-1, 1));
        assert!(matches!(
            evaluate_real(&log_x, &negative_binding, precision()),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
        let sqrt_negative = Expr::apply("sqrt", [Expr::integer(-1)]);
        assert!(matches!(
            evaluate_real(&sqrt_negative, &BTreeMap::new(), precision()),
            Err(NumericEvaluationError::HighPrecision(
                super::HighPrecisionError::NegativeSquareRoot
            ))
        ));
    }

    #[test]
    fn checks_inherited_domain_conditions_before_numeric_simplification() {
        let x = Expr::symbol("x");
        let reciprocal = Expr::pow(x, -1).unwrap();
        assert!(matches!(
            evaluate_real(&reciprocal, &real_bindings("x", real(0, 1)), precision()),
            Err(NumericEvaluationError::DomainViolation(_))
        ));

        let guarded = Expr::integer(7).with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [Expr::integer(-1)],
        ));
        assert!(matches!(
            evaluate_real(&guarded, &BTreeMap::new(), precision()),
            Err(NumericEvaluationError::DomainViolation(_))
        ));

        let opaque = Expr::integer(7).with_domain_condition(DomainCondition::predicate(
            "test::opaque_domain",
            [Expr::integer(1)],
        ));
        assert!(matches!(
            evaluate_real(&opaque, &BTreeMap::new(), precision()),
            Err(NumericEvaluationError::UndeterminedDomainPredicate(_))
        ));
    }

    #[test]
    fn complex_off_cut_predicates_check_exact_real_and_imaginary_signs() {
        let argument = Expr::symbol("z");
        let work = precision();
        for predicate in [
            crate::math::COMPLEX_LOG_BRANCH_PREDICATE,
            crate::math::COMPLEX_SQRT_BRANCH_PREDICATE,
        ] {
            let guards = [DomainCondition::predicate(predicate, [argument.clone()])];
            for (re, im, valid) in [
                (1.0, 0.0, true),
                (-1.0, -0.0, false),
                (0.0, 0.0, false),
                (-1.0, 1.0, true),
            ] {
                let value = HighPrecisionComplex::new(
                    HighPrecisionReal::from_f64(re, work).unwrap(),
                    HighPrecisionReal::from_f64(im, work).unwrap(),
                )
                .unwrap();
                let bindings = BTreeMap::from([(Symbol::new("z"), value)]);
                assert_eq!(
                    super::check_source_conditions(&guards, &bindings).is_ok(),
                    valid
                );
            }
        }
    }

    #[test]
    fn complex_rational_arithmetic_is_supported_but_analytic_branches_are_not() {
        let z = Expr::symbol("z");
        let expression = Expr::add([Expr::pow(z, 2).unwrap(), Expr::integer(1)]);
        let p = precision();
        let binding = HighPrecisionComplex::new(
            HighPrecisionReal::from_integer(&BigInt::from(1), p).unwrap(),
            HighPrecisionReal::from_integer(&BigInt::from(2), p).unwrap(),
        )
        .unwrap();
        let bindings = BTreeMap::from([(Symbol::new("z"), binding)]);
        let value = evaluate_complex(&expression, &bindings, p).unwrap();
        assert_eq!(
            value.real().to_rational(),
            BigRational::from_integer(BigInt::from(-2))
        );
        assert_eq!(
            value.imaginary().to_rational(),
            BigRational::from_integer(BigInt::from(4))
        );

        let exp_z = Expr::apply("exp", [Expr::symbol("z")]);
        assert!(matches!(
            evaluate_complex(&exp_z, &bindings, p),
            Err(NumericEvaluationError::NonRealFunctionArgument(_))
        ));
    }

    #[test]
    fn numeric_bindings_must_match_the_explicit_precision() {
        let x = Expr::symbol("x");
        let wrong_precision = BTreeMap::from([(
            Symbol::new("x"),
            HighPrecisionReal::one(BinaryPrecision::new(64).unwrap()),
        )]);
        assert!(matches!(
            evaluate_real(&x, &wrong_precision, precision()),
            Err(NumericEvaluationError::HighPrecision(
                super::HighPrecisionError::PrecisionMismatch { .. }
            ))
        ));
    }

    #[test]
    fn exact_domain_checks_fail_closed_for_undetermined_function_valued_guards() {
        let x = Expr::symbol("x");
        let trig_sum = Expr::add([
            Expr::apply("sin", [x.clone()]),
            Expr::apply("cos", [x.clone()]),
        ]);
        let guarded_reciprocal = Expr::pow(trig_sum, -1).unwrap();
        let bindings = real_bindings("x", real(1, 1));
        // sin(1) + cos(1) > 1.38 is rigorously certified nonzero via RealBall.
        let val = evaluate_real(&guarded_reciprocal, &bindings, precision())
            .unwrap()
            .to_f64()
            .unwrap();
        assert!((val - 1.0 / (1.0_f64.sin() + 1.0_f64.cos())).abs() < 1e-12);

        // sin(Pi) = 0 encloses zero in its ball, so 1/sin(Pi) still fails closed.
        let sin_pi_recip = Expr::pow(Expr::apply("sin", [Expr::apply("Pi", [])]), -1).unwrap();
        assert!(matches!(
            evaluate_real(&sin_pi_recip, &bindings, precision()),
            Err(NumericEvaluationError::UndeterminedDomainPredicate(_))
        ));

        let exp_reciprocal = Expr::pow(Expr::apply("exp", [x]), -1).unwrap();
        let exp_val = evaluate_real(&exp_reciprocal, &bindings, precision())
            .unwrap()
            .to_f64()
            .unwrap();
        assert!((exp_val - (-1.0_f64).exp()).abs() <= 2.0 * f64::EPSILON);

        let r = Expr::symbol("r");
        let theta = Expr::symbol("theta");
        let sin_sq = Expr::pow(Expr::apply("sin", [theta]), 2).unwrap();
        let denom = Expr::add([
            Expr::mul([
                Expr::integer(-4),
                Expr::pow(r.clone(), 2).unwrap(),
                sin_sq.clone(),
            ]),
            Expr::mul([Expr::pow(r, 4).unwrap(), sin_sq]),
        ]);
        let metric_inv = Expr::pow(denom, -1).unwrap();
        let interior = BTreeMap::from([
            (Symbol::new("r"), real(5, 1)),
            (Symbol::new("theta"), real(1, 1)),
        ]);
        assert!(evaluate_real(&metric_inv, &interior, precision()).is_ok());
        let horizon = BTreeMap::from([
            (Symbol::new("r"), real(2, 1)),
            (Symbol::new("theta"), real(1, 1)),
        ]);
        assert!(matches!(
            evaluate_real(&metric_inv, &horizon, precision()),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
        let axis = BTreeMap::from([
            (Symbol::new("r"), real(5, 1)),
            (Symbol::new("theta"), real(0, 1)),
        ]);
        assert!(matches!(
            evaluate_real(&metric_inv, &axis, precision()),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
    }

    #[test]
    fn precise_special_heads_keep_more_than_a_binary64_mantissa() {
        let p = BinaryPrecision::new(160).unwrap();
        let evaluate = |expr| evaluate_real(&expr, &BTreeMap::new(), p).unwrap();
        let pi = HighPrecisionReal::pi(p).unwrap().to_rational();
        let pi_sq_over_six = &pi * &pi / BigInt::from(6);
        let half = Expr::rational(1, 2).unwrap();
        let one = Expr::integer(1);
        let tolerance = BigRational::new(BigInt::one(), BigInt::one() << 155);
        let sqrt_pi = HighPrecisionReal::pi(p).unwrap().sqrt().unwrap();
        for (expr, expected) in [
            (
                Expr::apply("Zeta", [Expr::integer(2)]),
                pi_sq_over_six.clone(),
            ),
            (
                Expr::apply("PolyGamma", [one.clone(), one.clone()]),
                pi_sq_over_six,
            ),
            (Expr::apply("Gamma", [half.clone()]), sqrt_pi.to_rational()),
            (
                crate::math::log_gamma(half.clone()),
                sqrt_pi.ln().unwrap().to_rational(),
            ),
            (
                Expr::apply("lgamma", [-half.clone()]),
                (sqrt_pi.checked_add(&sqrt_pi).unwrap())
                    .ln()
                    .unwrap()
                    .to_rational(),
            ),
            (
                Expr::apply("Digamma", [one.clone()]),
                BigRational::new(
                    -BigInt::parse_bytes(b"57721566490153286060651209008240243104215933593992", 10)
                        .unwrap(),
                    BigInt::from(10).pow(50),
                ),
            ),
        ] {
            let actual = evaluate(expr.clone());
            assert_eq!(actual.precision(), p);
            assert!(
                (actual.to_rational() - expected).abs() <= tolerance,
                "{expr}"
            );
        }
        let tiny = BigInt::one() << 120u32;
        let near_pole = Expr::rational(&tiny + 1, tiny.clone()).unwrap();
        let value = evaluate(Expr::apply("Zeta", [near_pole]));
        let residual = value.to_rational() - tiny;
        assert!(
            (residual + evaluate(Expr::apply("digamma", [one])).to_rational()).abs()
                < BigRational::new(BigInt::one(), BigInt::one() << 119)
        );
    }

    #[test]
    fn both_product_log_branches_recover_the_argument_at_high_precision() {
        let p = BinaryPrecision::new(160).unwrap();
        let x = Expr::rational(-1, 4).unwrap();
        for (expr, lower) in [
            (Expr::apply("ProductLog", [x.clone()]), false),
            (Expr::apply("ProductLog", [Expr::integer(-1), x]), true),
        ] {
            let w = evaluate_real(&expr, &BTreeMap::new(), p).unwrap();
            assert_eq!(w.to_rational() < -BigRational::one(), lower);
            let residual = w.checked_mul(&w.exp().unwrap()).unwrap().to_rational() + exact(1, 4);
            assert!(residual.abs() <= BigRational::new(BigInt::one(), BigInt::one() << 156));
        }
    }

    #[test]
    fn high_precision_dispatch_does_not_round_unsupported_heads_or_poles() {
        let p = BinaryPrecision::new(128).unwrap();
        let at = |expr| evaluate_real(&expr, &BTreeMap::new(), p);
        for expr in [
            Expr::apply("FresnelS", [Expr::integer(1)]),
            Expr::apply("BesselY", [Expr::integer(0), Expr::integer(2)]),
        ] {
            assert!(matches!(
                at(expr),
                Err(NumericEvaluationError::SpecialFunctionPrecision { requested: 128, .. })
            ));
        }
        for expr in [
            Expr::apply("Zeta", [Expr::integer(1)]),
            Expr::apply("Gamma", [Expr::integer(-3)]),
        ] {
            assert!(matches!(
                at(expr),
                Err(NumericEvaluationError::SpecialFunction {
                    source: SpecialEvalError::Pole,
                    ..
                })
            ));
        }
        assert!(matches!(
            at(Expr::apply(
                "ProductLog",
                [Expr::integer(-2), Expr::integer(1)]
            )),
            Err(NumericEvaluationError::UnsupportedFunction(_))
        ));
        assert!(matches!(
            at(Expr::apply("LogGamma", [Expr::rational(-1, 2).unwrap()])),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
        assert!(matches!(
            at(Expr::apply("atan2", [Expr::integer(0), Expr::integer(0)])),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
    }

    #[test]
    fn validates_special_function_domains_before_fixed_point_rounding() {
        let bits = BinaryPrecision::new(2).unwrap();
        let bindings = BTreeMap::new();
        let below_branch = Expr::rational(-369, 1000).unwrap();
        let below_zero = Expr::rational(-1, 1000).unwrap();
        // Both arguments round into the binary64 domain via 2-bit fixed point.
        for expression in [
            Expr::apply("ProductLog", [below_branch]),
            Expr::apply("ExpIntegralE", [Expr::integer(2), below_zero]),
        ] {
            assert!(matches!(
                evaluate_real(&expression, &bindings, bits),
                Err(NumericEvaluationError::SpecialFunction {
                    source: SpecialEvalError::Domain,
                    ..
                })
            ));
        }
    }

    #[test]
    fn guarded_product_log_compares_rationals_without_binary64_rounding() {
        let bits = BinaryPrecision::new(53).unwrap();
        let guard = |z: Expr| {
            Expr::apply("ProductLog", [z.clone()]).with_domain_condition(
                DomainCondition::predicate(REAL_PRODUCT_LOG_DOMAIN_PREDICATE, [z]),
            )
        };
        let bindings = BTreeMap::new();
        assert!(evaluate_real(&guard(Expr::rational(-9, 25).unwrap()), &bindings, bits).is_ok());
        assert!(matches!(
            evaluate_real(&guard(Expr::rational(-37, 100).unwrap()), &bindings, bits),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
        let uncertain = Expr::rational(
            -367_879_441_171_442_321_595_523_770_161_i128,
            10_i128.pow(30),
        )
        .unwrap();
        assert!(matches!(
            evaluate_real(&guard(uncertain), &bindings, bits),
            Err(NumericEvaluationError::UndeterminedDomainPredicate(_))
        ));
    }

    #[test]
    fn certifies_algebraic_product_log_domain_near_the_branch_point() {
        for (denominator, valid) in [(7, false), (8, true)] {
            let argument =
                -Expr::pow_rational(Expr::rational(1, denominator).unwrap(), exact(1, 2)).unwrap();
            let guard = DomainCondition::predicate(REAL_PRODUCT_LOG_DOMAIN_PREDICATE, [argument]);
            let result = check_source_conditions(&[guard], &BTreeMap::new());
            if valid {
                assert_eq!(result, Ok(()));
            } else {
                assert!(matches!(
                    result,
                    Err(NumericEvaluationError::DomainViolation(_))
                ));
            }
        }
    }

    #[test]
    fn certifies_real_ball_guards_with_unrelated_complex_bindings() {
        let guard =
            DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [Expr::apply("E", [])]);
        let bindings = BTreeMap::from([(
            Symbol::new("unused"),
            HighPrecisionComplex::new(real(0, 1), real(1, 1)).unwrap(),
        )]);
        assert_eq!(check_source_conditions(&[guard], &bindings), Ok(()));
    }

    #[test]
    fn symbolic_integer_power_checks_nonzero_base_for_nonpositive_exponents() {
        let power = Expr::apply("Power", [Expr::symbol("x"), Expr::symbol("n")]);
        let point = |x, n| {
            BTreeMap::from([
                (Symbol::new("x"), real(x, 1)),
                (Symbol::new("n"), real(n, 1)),
            ])
        };
        for exponent in [-1, 0] {
            assert!(matches!(
                evaluate_real(&power, &point(0, exponent), precision()),
                Err(NumericEvaluationError::DomainViolation(_))
            ));
        }
        let value = evaluate_real(&power, &point(-2, -3), precision()).unwrap();
        assert_eq!(value.to_rational(), exact(-1, 8));
    }

    #[test]
    fn exactly_proves_nonzero_guards_at_product_log_zero() {
        let bits = BinaryPrecision::new(53).unwrap();
        let binding = real_bindings("x", HighPrecisionReal::zero(bits));
        let x = Expr::symbol("x");
        let zero = Expr::integer(0);
        for w in [
            Expr::apply("ProductLog", [x.clone()]),
            Expr::apply("product_log", [zero, x]),
        ] {
            let reciprocal = Expr::pow(Expr::add([Expr::integer(1), w]), -1).unwrap();
            assert_eq!(
                evaluate_real(&reciprocal, &binding, bits).unwrap(),
                HighPrecisionReal::one(bits),
            );
        }
    }

    #[test]
    fn evaluates_real_rational_powers_and_checks_the_exact_base_domain() {
        let x = Expr::symbol("x");
        let bindings = real_bindings("x", real(-8, 1));
        let tolerance = BigRational::new(BigInt::one(), BigInt::one() << 180);
        for (exponent, expected) in [(exact(1, 3), exact(-2, 1)), (exact(2, 3), exact(4, 1))] {
            let value = evaluate_real(
                &Expr::pow_rational(x.clone(), exponent).unwrap(),
                &bindings,
                precision(),
            )
            .unwrap();
            assert!((value.to_rational() - expected).abs() < tolerance);
        }
        let invalid = Expr::pow_rational(x.clone(), exact(3, 2)).unwrap();
        assert!(matches!(
            evaluate_real(&invalid, &bindings, precision()),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
        let reciprocal =
            Expr::pow(Expr::pow_rational(x.clone(), exact(1, 2)).unwrap(), -1).unwrap();
        let value =
            evaluate_real(&reciprocal, &real_bindings("x", real(4, 1)), precision()).unwrap();
        assert_eq!(value.to_rational(), exact(1, 2));
        let named = crate::math::real_power(x, Expr::rational(3, 2).unwrap());
        let value = evaluate_real(&named, &real_bindings("x", real(4, 1)), precision()).unwrap();
        assert!((value.to_rational() - exact(8, 1)).abs() < tolerance);
    }

    #[test]
    fn evaluates_real_arccos_on_closed_unit_interval_and_rejects_outside() {
        let x = Expr::symbol("x");
        let arccos = Expr::apply("ArcCos", [x]);
        for (num, den, expected) in [
            (1, 1, 0.0_f64),
            (0, 1, std::f64::consts::FRAC_PI_2),
            (-1, 1, std::f64::consts::PI),
            (1, 2, std::f64::consts::FRAC_PI_3),
            (-1, 2, 2.0 * std::f64::consts::FRAC_PI_3),
        ] {
            let val = evaluate_real(&arccos, &real_bindings("x", real(num, den)), precision())
                .unwrap()
                .to_f64()
                .unwrap();
            assert!((val - expected).abs() <= 4.0 * f64::EPSILON);
        }
        let half_sqrt3 = Expr::mul([
            Expr::rational(1, 2).unwrap(),
            Expr::apply("sqrt", [Expr::integer(3)]),
        ]);
        let pi_sixth = evaluate_real(
            &Expr::apply("ArcCos", [half_sqrt3]),
            &BTreeMap::new(),
            precision(),
        )
        .unwrap()
        .to_f64()
        .unwrap();
        assert!((pi_sixth - std::f64::consts::FRAC_PI_6).abs() <= 4.0 * f64::EPSILON);
        for out in [real(2, 1), real(-3, 2)] {
            assert!(matches!(
                evaluate_real(&arccos, &real_bindings("x", out), precision()),
                Err(NumericEvaluationError::DomainViolation(_))
            ));
        }
    }

    #[test]
    fn certifies_real_algebraic_domain_guards_exactly() {
        let sqrt_two = Expr::pow_rational(Expr::integer(2), exact(1, 2)).unwrap();
        let pos_gap = Expr::add([Expr::integer(-1), sqrt_two.clone()]);
        let neg_gap = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), sqrt_two.clone()]),
        ]);
        let zero_alg = Expr::add([Expr::pow(sqrt_two.clone(), 2).unwrap(), Expr::integer(-2)]);
        let one_plus_sqrt_two = Expr::add([Expr::integer(1), sqrt_two.clone()]);
        let guarded_tail = Expr::add([
            Expr::mul([
                Expr::integer(-7),
                Expr::pow_rational(Expr::integer(2), exact(-3, 2)).unwrap(),
            ]),
            Expr::mul([
                Expr::rational(-3, 2).unwrap(),
                Expr::apply("log", [pos_gap]),
            ]),
            Expr::apply(
                "log",
                [Expr::pow_rational(one_plus_sqrt_two.clone(), exact(3, 2)).unwrap()],
            ),
        ])
        .with_domain_condition(DomainCondition::predicate(
            crate::math::REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
            [one_plus_sqrt_two, Expr::rational(3, 2).unwrap()],
        ));
        let value = super::evaluate_real_binary64(&guarded_tail, &BTreeMap::new()).unwrap();
        let expected = 3.0
            * ((1.0_f64 / 2.0_f64.sqrt()).atanh()
                - 1.0 / 2.0_f64.sqrt()
                - 1.0 / (6.0 * 2.0_f64.sqrt()));
        assert!((value - expected).abs() <= 1e-14);

        let atanh_alg = Expr::apply(
            "atanh",
            [Expr::pow_rational(Expr::integer(2), exact(-1, 2)).unwrap()],
        );
        let atanh_val = super::evaluate_real_binary64(&atanh_alg, &BTreeMap::new()).unwrap();
        assert!((atanh_val - (1.0_f64 / 2.0_f64.sqrt()).atanh()).abs() <= 1e-14);

        assert!(matches!(
            evaluate_real(
                &Expr::apply("log", [neg_gap]),
                &BTreeMap::new(),
                precision()
            ),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
        assert!(matches!(
            evaluate_real(
                &Expr::apply("log", [zero_alg.clone()]),
                &BTreeMap::new(),
                precision()
            ),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
        assert!(matches!(
            evaluate_real(
                &Expr::pow(zero_alg, -1).unwrap(),
                &BTreeMap::new(),
                precision()
            ),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
    }
}
