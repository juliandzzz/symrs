//! Ordered and unary special functions shared by exact and adaptive evaluation.

use super::super::special_eval::{
    SpecialEvalError, SpecialFunction, eval_exp_integral_e_f64, eval_product_log_branch_f64,
    map_special_batch,
};
use super::{NumericEvaluationError, NumericFunction, SpecialHead};
use crate::Expr;
use crate::math::{BinaryPrecision, HighPrecisionError, HighPrecisionReal};

use num_rational::BigRational;
use num_traits::ToPrimitive;

/// A real special function with its order or branch resolved.
#[derive(Clone, Copy)]
pub enum SpecialKernel {
    Standard(SpecialFunction),
    ExpIntegralE(u32),
    ProductLog(i32),
}

impl SpecialKernel {
    pub(in crate::math::numeric) fn from_expression<'a>(
        name: &str,
        args: &'a [Expr],
    ) -> Option<Result<(Self, &'a Expr), String>> {
        Some(match name {
            "ProductLog" | "productlog" | "product_log" => match args {
                [z] => Ok((Self::ProductLog(0), z)),
                [branch, z] => match branch
                    .as_rational()
                    .filter(|b| b.is_integer())
                    .and_then(ToPrimitive::to_i32)
                {
                    Some(0) => Ok((Self::ProductLog(0), z)),
                    Some(-1) => Ok((Self::ProductLog(-1), z)),
                    _ => Err(
                        "ProductLog numerical evaluation supports only branches 0 and -1".into(),
                    ),
                },
                _ => Err("ProductLog expects one argument or a branch and argument".into()),
            },
            "ExpIntegralE" | "expintegrale" | "exp_integral_e" => match args {
                [n, z] => n
                    .as_rational()
                    .filter(|n| n.is_integer())
                    .and_then(ToPrimitive::to_u32)
                    .map(|n| (Self::ExpIntegralE(n), z))
                    .ok_or_else(|| EXP_INTEGRAL_E_ORDER_ERROR.into()),
                _ => Err("ExpIntegralE expects an order and argument".into()),
            },
            "LogIntegral" | "log_integral" | "logintegral" | "li" => match args {
                [z] => Ok((Self::Standard(SpecialFunction::LogIntegral), z)),
                _ => Err("LogIntegral expects one argument".into()),
            },
            _ => match (NumericFunction::parse(name, args.len()).ok()?, args) {
                (NumericFunction::Special(SpecialHead::Unary(function)), [z]) => {
                    Ok((Self::Standard(function), z))
                }
                (NumericFunction::Special(SpecialHead::LogGamma), [z]) => {
                    Ok((Self::Standard(SpecialFunction::LogAbsGamma), z))
                }
                (NumericFunction::Special(SpecialHead::PolyLog), [s, z])
                    if s.as_rational()
                        .is_some_and(|q| q.is_integer() && q.to_i32() == Some(2)) =>
                {
                    Ok((Self::Standard(SpecialFunction::Dilog), z))
                }
                (NumericFunction::Special(SpecialHead::Bessel(make)), [order, z]) => {
                    let n = order
                        .as_rational()
                        .filter(|n| n.is_integer())
                        .and_then(ToPrimitive::to_i32)?;
                    Ok((Self::Standard(make(n)), z))
                }
                _ => return None,
            },
        })
    }

    pub fn evaluate(self, x: f64) -> Result<f64, SpecialEvalError> {
        match self {
            Self::Standard(function) => function.evaluate(x),
            Self::ExpIntegralE(order) => eval_exp_integral_e_f64(order, x),
            Self::ProductLog(branch) => eval_product_log_branch_f64(branch, x),
        }
    }

    pub fn evaluate_batch(self, points: &[f64]) -> Vec<Result<f64, SpecialEvalError>> {
        map_special_batch(points, |x| self.evaluate(x))
    }

    pub(in crate::math::numeric) fn evaluate_precise(
        self,
        name: &str,
        x: &BigRational,
        precision: BinaryPrecision,
    ) -> Result<HighPrecisionReal, NumericEvaluationError> {
        use SpecialFunction::{Digamma, LogAbsGamma, PolyGamma};
        use SpecialKernel::Standard;

        let error = |source| NumericEvaluationError::SpecialFunction {
            function: name.to_owned(),
            source,
        };

        let work = BinaryPrecision::new(precision.bits() + 16).unwrap_or(precision);
        let point = || HighPrecisionReal::from_rational(x, work);
        let result = match self {
            Standard(LogAbsGamma) => point()?.ln_abs_gamma(),
            Standard(Digamma) => point()?.digamma(),
            Standard(PolyGamma(n)) => point()?.polygamma(n),
            _ => {
                return Err(NumericEvaluationError::SpecialFunctionPrecision {
                    function: name.to_owned(),
                    requested: precision.bits(),
                });
            }
        };
        match result {
            Err(HighPrecisionError::Domain(_)) => Err(error(SpecialEvalError::Pole)),
            result => Ok(result?.with_precision(precision)?),
        }
    }
}

pub const EXP_INTEGRAL_E_ORDER_ERROR: &str =
    "ExpIntegralE requires a nonnegative 32-bit integer order";
