//! Bounded numerical evaluation of the exact scalar expression DAG.
//!
//! All input symbols need explicit values at one common precision. Domain
//! guards are checked before evaluation; known guards are decided with exact
//! rational arithmetic over the supplied binary values, and undecidable guards
//! fail closed rather than being assumed true.

#![allow(clippy::mutable_key_type)] // Expr's cached hash is derived and ignored by equality.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use super::special_eval::{
    SpecialEvalError, SpecialFunction, eval_exp_integral_e_f64, eval_product_log_f64,
    product_log_domain,
};
use crate::math::primitives::domain_predicates::{
    REAL_POLYGAMMA_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
    REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
};

use crate::math::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
    MAX_NUMERIC_POWER_EXPONENT, MAX_NUMERIC_RATIONAL_BITS, REAL_ERF_DOMAIN_PREDICATE,
    REAL_GAMMA_DOMAIN_PREDICATE, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, Expr, ExprView, FunctionSymbol, Symbol};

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

struct NumericEvaluator<'a> {
    bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>,
    precision: BinaryPrecision,
    visited: usize,
    memo: HashMap<Expr, HighPrecisionComplex>,
    realness_visited: usize,
    realness_memo: HashMap<Expr, bool>,
    exact_evaluator: ExactEvaluator<'a>,
}

impl<'a> NumericEvaluator<'a> {
    fn new(
        bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>,
        precision: BinaryPrecision,
    ) -> Self {
        Self {
            bindings,
            precision,
            visited: 0,
            memo: HashMap::new(),
            realness_visited: 0,
            realness_memo: HashMap::new(),
            exact_evaluator: ExactEvaluator::new(bindings),
        }
    }

    fn evaluate(
        &mut self,
        expression: &Expr,
        depth: usize,
    ) -> Result<HighPrecisionComplex, NumericEvaluationError> {
        if depth > MAX_NUMERIC_EVALUATION_DEPTH {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "expression depth",
                limit: MAX_NUMERIC_EVALUATION_DEPTH,
            });
        }
        if let Some(value) = self.memo.get(expression) {
            return Ok(value.clone());
        }
        self.visited += 1;
        if self.visited > MAX_NUMERIC_EVALUATION_NODES {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "expression nodes",
                limit: MAX_NUMERIC_EVALUATION_NODES,
            });
        }
        let value = match expression.view() {
            ExprView::Rational(value) => HighPrecisionComplex::from_real(
                HighPrecisionReal::from_rational(value, self.precision)?,
            ),
            ExprView::Symbol(symbol) => {
                self.bindings.get(symbol).cloned().ok_or_else(|| {
                    NumericEvaluationError::UnboundSymbol(symbol.name().to_owned())
                })?
            }
            ExprView::Add(terms) => {
                let mut sum = HighPrecisionComplex::zero(self.precision);
                for term in terms {
                    sum = sum.checked_add(&self.evaluate(term, depth + 1)?)?;
                }
                sum
            }
            ExprView::Mul(factors) => {
                let mut product = HighPrecisionComplex::one(self.precision);
                for factor in factors {
                    product = product.checked_mul(&self.evaluate(factor, depth + 1)?)?;
                }
                product
            }
            ExprView::Pow { base, exponent } => {
                self.evaluate(base, depth + 1)?.checked_pow(exponent)?
            }
            ExprView::RationalPow { .. } => {
                return Err(NumericEvaluationError::UnsupportedFunction(
                    "noninteger rational power (nth root unsupported)".to_owned(),
                ));
            }
            ExprView::Function { function, args } => {
                self.evaluate_function(function, args, depth + 1)?
            }
        };
        self.memo.insert(expression.clone(), value.clone());
        Ok(value)
    }

    fn evaluate_function(
        &mut self,
        function: &FunctionSymbol,
        args: &[Expr],
        depth: usize,
    ) -> Result<HighPrecisionComplex, NumericEvaluationError> {
        let name = function.name();
        let head = NumericFunction::parse(name, args.len())?;
        let Some(argument) = args.last() else {
            return Ok(HighPrecisionComplex::from_real(HighPrecisionReal::pi(
                self.precision,
            )?));
        };
        if !self.is_real_expression(argument, 0)? {
            return Err(NumericEvaluationError::NonRealFunctionArgument(
                name.to_owned(),
            ));
        }
        if let NumericFunction::Special(special) = head {
            return self.evaluate_special(name, special, args, argument, depth);
        }
        if matches!(
            head,
            NumericFunction::Log | NumericFunction::LogAbs | NumericFunction::Sqrt
        ) {
            let exact = self.exact_value(argument)?.ok_or_else(|| {
                NumericEvaluationError::UndeterminedDomainPredicate(format!("domain of {name}"))
            })?;
            if !exact.imaginary.is_zero() {
                return Err(NumericEvaluationError::NonRealFunctionArgument(
                    name.to_owned(),
                ));
            }
            match head {
                NumericFunction::Log if !exact.real.is_positive() => {
                    return Err(NumericEvaluationError::DomainViolation(
                        "real logarithm requires a positive argument".to_owned(),
                    ));
                }
                NumericFunction::LogAbs if exact.real.is_zero() => {
                    return Err(NumericEvaluationError::DomainViolation(
                        "log_abs requires a nonzero argument".to_owned(),
                    ));
                }
                NumericFunction::Sqrt if exact.real.is_negative() => {
                    return Err(HighPrecisionError::NegativeSquareRoot.into());
                }
                _ => {}
            }
        }
        let argument = self.evaluate(argument, depth)?;
        let real = argument.real();
        let value = match head {
            NumericFunction::Exp => real.exp()?,
            NumericFunction::Log => real.ln()?,
            NumericFunction::LogAbs => real.abs().ln()?,
            NumericFunction::Sqrt => real.sqrt()?,
            NumericFunction::Sin => real.sin()?,
            NumericFunction::Cos => real.cos()?,
            _ => unreachable!("elementary arity and head validated above"),
        };
        Ok(HighPrecisionComplex::from_real(value))
    }

    fn evaluate_special(
        &mut self,
        name: &str,
        head: SpecialHead,
        args: &[Expr],
        argument: &Expr,
        depth: usize,
    ) -> Result<HighPrecisionComplex, NumericEvaluationError> {
        if self.precision.bits() > f64::MANTISSA_DIGITS {
            return Err(NumericEvaluationError::SpecialFunctionPrecision {
                function: name.to_owned(),
                requested: self.precision.bits(),
            });
        }
        let special_error = |source| NumericEvaluationError::SpecialFunction {
            function: name.to_owned(),
            source,
        };
        let function = match head {
            SpecialHead::Unary(function) => SpecialKernel::Standard(function),
            SpecialHead::ProductLog if args.len() == 1 => SpecialKernel::ProductLog,
            ordered => {
                let order = self.exact_value(&args[0])?.and_then(|value| {
                    (value.imaginary.is_zero() && value.real.is_integer())
                        .then(|| value.real.to_integer())
                });
                let invalid = || special_error(SpecialEvalError::Domain);
                match ordered {
                    SpecialHead::Bessel(make) => SpecialKernel::Standard(make(
                        order.and_then(|n| n.to_i32()).ok_or_else(invalid)?,
                    )),
                    SpecialHead::PolyGamma => SpecialKernel::Standard(SpecialFunction::PolyGamma(
                        order.and_then(|n| n.to_u32()).ok_or_else(invalid)?,
                    )),
                    SpecialHead::PolyLog
                        if order.as_ref().is_some_and(|n| n == &BigInt::from(2)) =>
                    {
                        SpecialKernel::Standard(SpecialFunction::Dilog)
                    }
                    SpecialHead::PolyLog => {
                        return Err(NumericEvaluationError::UnsupportedFunction(format!(
                            "{name} of order other than 2"
                        )));
                    }
                    SpecialHead::ExpIntegralE => SpecialKernel::ExpIntegralE(
                        order.and_then(|n| n.to_u32()).ok_or_else(invalid)?,
                    ),
                    SpecialHead::ProductLog => match order {
                        Some(branch) if branch.is_zero() => SpecialKernel::ProductLog,
                        Some(_) => {
                            return Err(NumericEvaluationError::UnsupportedFunction(format!(
                                "{name} of branch other than 0"
                            )));
                        }
                        None => return Err(invalid()),
                    },
                    SpecialHead::Unary(_) => unreachable!("unary case matched above"),
                }
            }
        };
        let exact_domain: Option<fn(&BigRational) -> Option<bool>> = match function {
            SpecialKernel::Standard(
                SpecialFunction::EllipticK | SpecialFunction::EllipticE | SpecialFunction::Dilog,
            ) => Some(|value| Some(*value <= BigRational::one())),
            SpecialKernel::ExpIntegralE(_) => Some(|value| Some(!value.is_negative())),
            SpecialKernel::ProductLog => Some(product_log_domain),
            SpecialKernel::Standard(_) => None,
        };
        if let Some(check) = exact_domain
            && let Some(value) = self.exact_value(argument)?
        {
            let valid = check(&value.real).ok_or_else(|| {
                NumericEvaluationError::UndeterminedDomainPredicate(
                    REAL_PRODUCT_LOG_DOMAIN_PREDICATE.to_owned(),
                )
            })?;
            if !valid {
                return Err(special_error(SpecialEvalError::Domain));
            }
        }
        let argument = self.evaluate(argument, depth)?;
        let x = argument
            .real()
            .to_f64()
            .ok_or_else(|| special_error(SpecialEvalError::Domain))?;
        let value = match function {
            SpecialKernel::Standard(function) => function.evaluate(x),
            SpecialKernel::ExpIntegralE(order) => eval_exp_integral_e_f64(order, x),
            SpecialKernel::ProductLog => eval_product_log_f64(x),
        }
        .map_err(special_error)?;
        Ok(HighPrecisionComplex::from_real(
            HighPrecisionReal::from_f64(value, self.precision)?,
        ))
    }

    fn check_source_domain(&mut self, expression: &Expr) -> Result<(), NumericEvaluationError> {
        for condition in expression.domain_conditions() {
            match condition {
                DomainCondition::NonZero(argument) => {
                    let value = self.exact_value(argument)?.ok_or_else(|| {
                        NumericEvaluationError::UndeterminedDomainPredicate("nonzero".to_owned())
                    })?;
                    if value.is_zero() {
                        return Err(NumericEvaluationError::DomainViolation(
                            "nonzero condition".to_owned(),
                        ));
                    }
                }
                DomainCondition::Predicate { name, args } => {
                    self.check_predicate(name, args)?;
                }
            }
        }
        Ok(())
    }

    fn check_predicate(&mut self, name: &str, args: &[Expr]) -> Result<(), NumericEvaluationError> {
        let undetermined = || NumericEvaluationError::UndeterminedDomainPredicate(name.to_owned());
        let violation = || NumericEvaluationError::DomainViolation(name.to_owned());
        let arg = match (name, args) {
            (REAL_POLYGAMMA_DOMAIN_PREDICATE, [order, x]) => {
                let order = self.exact_real_predicate_arg(name, order)?;
                if !order.is_integer() || order.is_negative() {
                    return Err(violation());
                }
                x
            }
            (
                REAL_POSITIVE_DOMAIN_PREDICATE
                | REAL_ERF_DOMAIN_PREDICATE
                | REAL_GAMMA_DOMAIN_PREDICATE
                | REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE
                | REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE
                | REAL_PRODUCT_LOG_DOMAIN_PREDICATE
                | REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
                [x],
            ) => x,
            _ => return Err(undetermined()),
        };
        let value = self.exact_real_predicate_arg(name, arg)?;
        let valid = match name {
            REAL_POSITIVE_DOMAIN_PREDICATE | REAL_POLYGAMMA_DOMAIN_PREDICATE => value.is_positive(),
            REAL_ERF_DOMAIN_PREDICATE => true,
            REAL_GAMMA_DOMAIN_PREDICATE => value.is_positive() || !value.is_integer(),
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE => value.abs() < BigRational::one(),
            REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE => value.abs() > BigRational::one(),
            REAL_PRODUCT_LOG_DOMAIN_PREDICATE | REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE => {
                // An exact rational argument cannot equal the transcendental branch point.
                product_log_domain(&value).ok_or_else(undetermined)?
            }
            _ => unreachable!("predicate and arity validated above"),
        };
        if valid { Ok(()) } else { Err(violation()) }
    }

    fn exact_real_predicate_arg(
        &mut self,
        name: &str,
        argument: &Expr,
    ) -> Result<BigRational, NumericEvaluationError> {
        let value = self
            .exact_value(argument)?
            .ok_or_else(|| NumericEvaluationError::UndeterminedDomainPredicate(name.to_owned()))?;
        if !value.imaginary.is_zero() {
            return Err(NumericEvaluationError::NonRealDomainPredicate(
                name.to_owned(),
            ));
        }
        Ok(value.real)
    }

    fn exact_value(
        &mut self,
        expression: &Expr,
    ) -> Result<Option<ExactComplex>, NumericEvaluationError> {
        self.exact_evaluator.evaluate(expression)
    }

    fn is_real_expression(
        &mut self,
        expression: &Expr,
        depth: usize,
    ) -> Result<bool, NumericEvaluationError> {
        if depth > MAX_NUMERIC_EVALUATION_DEPTH {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "realness-check depth",
                limit: MAX_NUMERIC_EVALUATION_DEPTH,
            });
        }
        if let Some(value) = self.realness_memo.get(expression) {
            return Ok(*value);
        }
        self.realness_visited += 1;
        if self.realness_visited > MAX_NUMERIC_EVALUATION_NODES {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "realness-check nodes",
                limit: MAX_NUMERIC_EVALUATION_NODES,
            });
        }
        let result = match expression.view() {
            ExprView::Rational(_) => true,
            ExprView::Symbol(symbol) => self
                .bindings
                .get(symbol)
                .ok_or_else(|| NumericEvaluationError::UnboundSymbol(symbol.name().to_owned()))?
                .imaginary()
                .is_zero(),
            ExprView::Add(terms) | ExprView::Mul(terms) => {
                let mut real = true;
                for term in terms {
                    real &= self.is_real_expression(term, depth + 1)?;
                }
                real
            }
            ExprView::Pow { base, .. } => self.is_real_expression(base, depth + 1)?,
            ExprView::RationalPow { .. } => false,
            ExprView::Function { function, args } => {
                NumericFunction::parse(function.name(), args.len())?;
                let mut real = true;
                for argument in args {
                    real &= self.is_real_expression(argument, depth + 1)?;
                }
                real
            }
        };
        self.realness_memo.insert(expression.clone(), result);
        Ok(result)
    }
}

#[derive(Clone)]
struct ExactComplex {
    real: BigRational,
    imaginary: BigRational,
}

impl ExactComplex {
    fn zero() -> Self {
        Self {
            real: BigRational::zero(),
            imaginary: BigRational::zero(),
        }
    }

    fn one() -> Self {
        Self {
            real: BigRational::one(),
            imaginary: BigRational::zero(),
        }
    }

    fn from_numeric(value: &HighPrecisionComplex) -> Self {
        Self {
            real: value.real().to_rational(),
            imaginary: value.imaginary().to_rational(),
        }
    }

    fn is_zero(&self) -> bool {
        self.real.is_zero() && self.imaginary.is_zero()
    }

    fn checked_add(&self, other: &Self) -> Result<Self, NumericEvaluationError> {
        let value = Self {
            real: &self.real + &other.real,
            imaginary: &self.imaginary + &other.imaginary,
        };
        value.check_size()?;
        Ok(value)
    }

    fn checked_mul(&self, other: &Self) -> Result<Self, NumericEvaluationError> {
        let value = Self {
            real: &self.real * &other.real - &self.imaginary * &other.imaginary,
            imaginary: &self.real * &other.imaginary + &self.imaginary * &other.real,
        };
        value.check_size()?;
        Ok(value)
    }

    fn checked_div(&self, other: &Self) -> Result<Self, NumericEvaluationError> {
        let denominator = &other.real * &other.real + &other.imaginary * &other.imaginary;
        if denominator.is_zero() {
            return Err(HighPrecisionError::DivisionByZero.into());
        }
        let value = Self {
            real: (&self.real * &other.real + &self.imaginary * &other.imaginary) / &denominator,
            imaginary: (&self.imaginary * &other.real - &self.real * &other.imaginary)
                / denominator,
        };
        value.check_size()?;
        Ok(value)
    }

    fn checked_pow(&self, exponent: &BigInt) -> Result<Self, NumericEvaluationError> {
        if exponent.abs() > BigInt::from(MAX_NUMERIC_POWER_EXPONENT) {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "exact guard exponent",
                limit: MAX_NUMERIC_POWER_EXPONENT as usize,
            });
        }
        if exponent.is_zero() {
            return Ok(Self::one());
        }
        let mut count = exponent
            .abs()
            .to_u32()
            .ok_or(NumericEvaluationError::ResourceLimit {
                resource: "exact guard exponent",
                limit: MAX_NUMERIC_POWER_EXPONENT as usize,
            })?;
        let mut base = if exponent.is_negative() {
            Self::one().checked_div(self)?
        } else {
            self.clone()
        };
        let mut result = Self::one();
        while count != 0 {
            if count & 1 == 1 {
                result = result.checked_mul(&base)?;
            }
            count >>= 1;
            if count != 0 {
                base = base.checked_mul(&base)?;
            }
        }
        Ok(result)
    }

    fn check_size(&self) -> Result<(), NumericEvaluationError> {
        if self.real.numer().bits() > MAX_NUMERIC_RATIONAL_BITS
            || self.real.denom().bits() > MAX_NUMERIC_RATIONAL_BITS
            || self.imaginary.numer().bits() > MAX_NUMERIC_RATIONAL_BITS
            || self.imaginary.denom().bits() > MAX_NUMERIC_RATIONAL_BITS
        {
            return Err(HighPrecisionError::RationalTooLarge.into());
        }
        Ok(())
    }
}

struct ExactEvaluator<'a> {
    bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>,
    nodes: usize,
    memo: HashMap<Expr, Option<ExactComplex>>,
}

impl<'a> ExactEvaluator<'a> {
    fn new(bindings: &'a BTreeMap<Symbol, HighPrecisionComplex>) -> Self {
        Self {
            bindings,
            nodes: 0,
            memo: HashMap::new(),
        }
    }

    fn evaluate(
        &mut self,
        expression: &Expr,
    ) -> Result<Option<ExactComplex>, NumericEvaluationError> {
        self.evaluate_inner(expression, 0)
    }

    fn evaluate_inner(
        &mut self,
        expression: &Expr,
        depth: usize,
    ) -> Result<Option<ExactComplex>, NumericEvaluationError> {
        if depth > MAX_NUMERIC_EVALUATION_DEPTH {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "exact guard depth",
                limit: MAX_NUMERIC_EVALUATION_DEPTH,
            });
        }
        if let Some(value) = self.memo.get(expression) {
            return Ok(value.clone());
        }
        self.nodes += 1;
        if self.nodes > MAX_NUMERIC_EVALUATION_NODES {
            return Err(NumericEvaluationError::ResourceLimit {
                resource: "exact guard nodes",
                limit: MAX_NUMERIC_EVALUATION_NODES,
            });
        }
        let result = match expression.view() {
            ExprView::Rational(value) => Some(ExactComplex {
                real: value.clone(),
                imaginary: BigRational::zero(),
            }),
            ExprView::Symbol(symbol) => Some(ExactComplex::from_numeric(
                self.bindings.get(symbol).ok_or_else(|| {
                    NumericEvaluationError::UnboundSymbol(symbol.name().to_owned())
                })?,
            )),
            ExprView::Add(terms) => {
                let mut sum = ExactComplex::zero();
                for term in terms {
                    let Some(value) = self.evaluate_inner(term, depth + 1)? else {
                        self.memo.insert(expression.clone(), None);
                        return Ok(None);
                    };
                    sum = sum.checked_add(&value)?;
                }
                Some(sum)
            }
            ExprView::Mul(factors) => {
                let mut product = ExactComplex::one();
                for factor in factors {
                    let Some(value) = self.evaluate_inner(factor, depth + 1)? else {
                        self.memo.insert(expression.clone(), None);
                        return Ok(None);
                    };
                    product = product.checked_mul(&value)?;
                }
                Some(product)
            }
            ExprView::Pow { base, exponent } => {
                let Some(value) = self.evaluate_inner(base, depth + 1)? else {
                    self.memo.insert(expression.clone(), None);
                    return Ok(None);
                };
                Some(value.checked_pow(exponent)?)
            }
            ExprView::RationalPow { .. } => None,
            ExprView::Function { function, args }
                if PRODUCT_LOG_HEADS.contains(&function.name()) =>
            {
                let arg = match args {
                    [x] => Some(x),
                    [n, x] => self
                        .evaluate_inner(n, depth + 1)?
                        .filter(ExactComplex::is_zero)
                        .map(|_| x),
                    _ => None,
                };
                match arg {
                    Some(x) => self
                        .evaluate_inner(x, depth + 1)?
                        .filter(ExactComplex::is_zero),
                    None => None,
                }
            }
            ExprView::Function { .. } => None,
        };
        if let Some(value) = &result {
            value.check_size()?;
        }
        self.memo.insert(expression.clone(), result.clone());
        Ok(result)
    }
}

#[cfg(test)]
#[path = "eval_tests.rs"]
mod tests;
