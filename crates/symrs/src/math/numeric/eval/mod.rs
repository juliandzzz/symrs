//! Bounded numerical evaluation of the exact scalar expression DAG.
//!
//! All input symbols need explicit values at one common precision. Domain
//! guards are checked before evaluation; known guards are decided with exact
//! rational arithmetic over the supplied binary values, and undecidable guards
//! fail closed rather than being assumed true.

mod evaluator;
mod exact;
mod power;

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

/// Errors from evaluating exact expression DAGs at finite binary precision.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum NumericEvaluationError {
    /// A value-level operation failed.
    #[error(transparent)]
    HighPrecision(#[from] HighPrecisionError),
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

/// Evaluates an expression to a finite real value at explicit binary precision.
///
/// In addition to elementary functions, real special functions are supported
/// up to 53 fractional bits via binary64 kernels; higher requested precision
/// returns [`NumericEvaluationError::SpecialFunctionPrecision`]. Source guards
/// are still checked exactly over supplied bindings.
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
/// Complex integer-power arithmetic is supported. Function heads accept real
/// arguments only; no complex analytic branches are inferred or selected.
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
    evaluator.check_source_domain(expression)?;
    evaluator.evaluate(expression, 0)
}

#[derive(Clone, Copy)]
enum NumericFunction {
    Pi,
    Exp,
    Log,
    LogAbs,
    RealPower,
    Sqrt,
    Sin,
    Cos,
    Special(SpecialHead),
}

#[derive(Clone, Copy)]
enum SpecialHead {
    Unary(SpecialFunction),
    Bessel(fn(i32) -> SpecialFunction),
    PolyGamma,
    PolyLog,
    ExpIntegralE,
    ProductLog,
}

#[derive(Clone, Copy)]
enum SpecialKernel {
    Standard(SpecialFunction),
    ExpIntegralE(u32),
    ProductLog,
}

impl NumericFunction {
    fn parse(name: &str, actual: usize) -> Result<Self, NumericEvaluationError> {
        use SpecialFunction as S;
        use SpecialHead::{Bessel, Unary};
        let head = match name {
            "Pi" => Self::Pi,
            "exp" => Self::Exp,
            "log" => Self::Log,
            "log_abs" => Self::LogAbs,
            "real_power" => Self::RealPower,
            "sqrt" => Self::Sqrt,
            "sin" => Self::Sin,
            "cos" => Self::Cos,
            "gamma" | "Gamma" => Self::Special(Unary(S::Gamma)),
            "lgamma" => Self::Special(Unary(S::LogAbsGamma)),
            "digamma" => Self::Special(Unary(S::Digamma)),
            "trigamma" => Self::Special(Unary(S::PolyGamma(1))),
            "PolyGamma" | "polygamma" => Self::Special(SpecialHead::PolyGamma),
            "zeta" | "Zeta" => Self::Special(Unary(S::Zeta)),
            "erf" | "Erf" => Self::Special(Unary(S::Erf)),
            "Erfc" | "erfc" => Self::Special(Unary(S::Erfc)),
            "Erfi" | "erfi" => Self::Special(Unary(S::Erfi)),
            "BesselJ" => Self::Special(Bessel(S::BesselJ)),
            "BesselY" => Self::Special(Bessel(S::BesselY)),
            "BesselI" => Self::Special(Bessel(S::BesselI)),
            "BesselK" => Self::Special(Bessel(S::BesselK)),
            "EllipticK" => Self::Special(Unary(S::EllipticK)),
            "EllipticE" => Self::Special(Unary(S::EllipticE)),
            "ExpIntegralEi" => Self::Special(Unary(S::ExpIntegralEi)),
            "ExpIntegralE" | "expintegrale" | "exp_integral_e" => {
                Self::Special(SpecialHead::ExpIntegralE)
            }
            name if PRODUCT_LOG_HEADS.contains(&name) => Self::Special(SpecialHead::ProductLog),
            "SinIntegral" => Self::Special(Unary(S::SinIntegral)),
            "CosIntegral" => Self::Special(Unary(S::CosIntegral)),
            "FresnelS" => Self::Special(Unary(S::FresnelS)),
            "FresnelC" => Self::Special(Unary(S::FresnelC)),
            "Li2" => Self::Special(Unary(S::Dilog)),
            "PolyLog" => Self::Special(SpecialHead::PolyLog),
            _ => return Err(NumericEvaluationError::UnsupportedFunction(name.to_owned())),
        };
        let expected = match head {
            Self::Pi => 0,
            Self::RealPower => 2,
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

    use super::{NumericEvaluationError, SpecialEvalError, evaluate_complex, evaluate_real};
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
    fn exact_domain_checks_fail_closed_for_function_valued_guards() {
        let x = Expr::symbol("x");
        let exponential = Expr::apply("exp", [x]);
        let guarded_reciprocal = Expr::pow(exponential, -1).unwrap();
        let bindings = real_bindings("x", real(1, 1));
        assert!(matches!(
            evaluate_real(&guarded_reciprocal, &bindings, precision()),
            Err(NumericEvaluationError::UndeterminedDomainPredicate(_))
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
}
