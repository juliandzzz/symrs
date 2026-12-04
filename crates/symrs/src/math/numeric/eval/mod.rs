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
mod tests;
