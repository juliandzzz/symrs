//! Binary64 evaluation of the kernel's real special functions.

use num_traits::ToPrimitive;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use rayon::prelude::*;
use symrs::math::{eval_exp_integral_e_f64, eval_product_log_branch_f64};
use symrs::{Expr, SpecialEvalError, SpecialFunction, eval_special_batch_f64};

use crate::support::symrs_error;

/// Maximum requested decimal display precision for the binary64 special functions.
pub(crate) const MAX_SPECIAL_DECIMAL_DIGITS: usize = 16;

/// Registers the binary64 special-function evaluators.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(eval_special, module)?)?;
    module.add_function(wrap_pyfunction!(eval_special_batch, module)?)?;
    Ok(())
}

/// Evaluates one real special function at a finite binary64 point.
///
/// `name` selects the kernel function. `order` is required by `polygamma`,
/// `polylog`, and `exp_integral_e`, optional (default zero) for the Bessel
/// families, and selects branch 0 (default) or -1 for `product_log` / `lambertw`.
#[pyfunction]
#[pyo3(signature = (name, x, order = None))]
fn eval_special(name: &str, x: f64, order: Option<i64>) -> PyResult<f64> {
    resolve(name, order)?.evaluate(x).map_err(symrs_error)
}

/// Evaluates one real special function over a sequence of binary64 points.
///
/// The Rayon-parallel kernel runs without the GIL. Results stay aligned with
/// the input; the first failing point raises a `ValueError` naming its index.
#[pyfunction]
#[pyo3(signature = (name, points, order = None))]
fn eval_special_batch(
    py: Python<'_>,
    name: &str,
    points: Vec<f64>,
    order: Option<i64>,
) -> PyResult<Vec<f64>> {
    let function = resolve(name, order)?;
    let results = py.detach(|| function.evaluate_batch(&points));
    results
        .into_iter()
        .enumerate()
        .map(|(index, result)| {
            result.map_err(|error| {
                PyValueError::new_err(format!("{} at point {index} ({})", error, points[index]))
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) enum Binary64Special {
    Standard(SpecialFunction),
    ExpIntegralE(u32),
    ProductLog(i32),
}

impl Binary64Special {
    pub(crate) fn from_expression<'a>(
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
            _ => return None,
        })
    }

    pub(crate) fn evaluate(self, x: f64) -> Result<f64, SpecialEvalError> {
        match self {
            Self::Standard(function) => function.evaluate(x),
            Self::ExpIntegralE(order) => eval_exp_integral_e_f64(order, x),
            Self::ProductLog(branch) => eval_product_log_branch_f64(branch, x),
        }
    }

    fn evaluate_batch(self, points: &[f64]) -> Vec<Result<f64, SpecialEvalError>> {
        if let Self::Standard(function) = self {
            return eval_special_batch_f64(function, points);
        }
        const PARALLEL_THRESHOLD: usize = 256;
        let evaluate = |&x: &f64| self.evaluate(x);
        if points.len() < PARALLEL_THRESHOLD {
            points.iter().map(evaluate).collect()
        } else {
            points.par_iter().map(evaluate).collect()
        }
    }
}

const EXP_INTEGRAL_E_ORDER_ERROR: &str = "ExpIntegralE requires a nonnegative 32-bit integer order";

fn resolve(name: &str, order: Option<i64>) -> PyResult<Binary64Special> {
    let key = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    match key.as_str() {
        "productlog" | "product_log" | "lambertw" | "lambert_w" => {
            return match order {
                None | Some(0) => Ok(Binary64Special::ProductLog(0)),
                Some(-1) => Ok(Binary64Special::ProductLog(-1)),
                Some(_) => Err(PyValueError::new_err(
                    "product_log supports only branches 0 and -1",
                )),
            };
        }
        "expintegrale" | "exp_integral_e" | "expint_e" => {
            return order
                .and_then(|n| u32::try_from(n).ok())
                .map(Binary64Special::ExpIntegralE)
                .ok_or_else(|| PyValueError::new_err(EXP_INTEGRAL_E_ORDER_ERROR));
        }
        "gamma" => fixed(SpecialFunction::Gamma, order),
        "lgamma" | "loggamma" | "log_gamma" | "logabsgamma" | "log_abs_gamma" => {
            fixed(SpecialFunction::LogAbsGamma, order)
        }
        "digamma" | "psi" => fixed(SpecialFunction::Digamma, order),
        "polygamma" => polygamma_function(order),
        "trigamma" => fixed(SpecialFunction::PolyGamma(1), order),
        "tetragamma" => fixed(SpecialFunction::PolyGamma(2), order),
        "zeta" | "riemann_zeta" => fixed(SpecialFunction::Zeta, order),
        "erf" => fixed(SpecialFunction::Erf, order),
        "erfc" => fixed(SpecialFunction::Erfc, order),
        "erfi" => fixed(SpecialFunction::Erfi, order),
        "besselj" | "bessel_j" => bessel(SpecialFunction::BesselJ, order),
        "bessely" | "bessel_y" => bessel(SpecialFunction::BesselY, order),
        "besseli" | "bessel_i" => bessel(SpecialFunction::BesselI, order),
        "besselk" | "bessel_k" => bessel(SpecialFunction::BesselK, order),
        "elliptic_k" | "elliptick" => fixed(SpecialFunction::EllipticK, order),
        "elliptic_e" | "elliptice" => fixed(SpecialFunction::EllipticE, order),
        "exp_integral_ei" | "ei" | "expint_ei" => fixed(SpecialFunction::ExpIntegralEi, order),
        "log_integral" | "logintegral" | "li" => fixed(SpecialFunction::LogIntegral, order),
        "sin_integral" | "si" => fixed(SpecialFunction::SinIntegral, order),
        "cos_integral" | "ci" => fixed(SpecialFunction::CosIntegral, order),
        "fresnel_s" | "fresnels" => fixed(SpecialFunction::FresnelS, order),
        "fresnel_c" | "fresnelc" => fixed(SpecialFunction::FresnelC, order),
        "dilog" | "dilogarithm" | "li2" => fixed(SpecialFunction::Dilog, order),
        "polylog" => dilog_order(order),
        _ => Err(PyValueError::new_err(format!(
            "unknown special function {name:?}; expected one of gamma, lgamma, digamma, polygamma, trigamma, tetragamma, zeta, erf, erfc, erfi, besselj, bessely, besseli, besselk, elliptic_k, elliptic_e, product_log, exp_integral_e, exp_integral_ei, log_integral, sin_integral, cos_integral, fresnel_s, fresnel_c, dilog, polylog"
        ))),
    }
    .map(Binary64Special::Standard)
}

fn fixed(function: SpecialFunction, order: Option<i64>) -> PyResult<SpecialFunction> {
    if order.is_some() {
        return Err(PyValueError::new_err(
            "this special function does not take an order",
        ));
    }
    Ok(function)
}

fn bessel(family: fn(i32) -> SpecialFunction, order: Option<i64>) -> PyResult<SpecialFunction> {
    let order = order.unwrap_or(0);
    let order = i32::try_from(order).map_err(|_| {
        PyValueError::new_err("Bessel order exceeds the supported 32-bit integer range")
    })?;
    Ok(family(order))
}

fn polygamma_function(order: Option<i64>) -> PyResult<SpecialFunction> {
    let order =
        order.ok_or_else(|| PyValueError::new_err("polygamma requires an integer order"))?;
    let order = u32::try_from(order)
        .map_err(|_| PyValueError::new_err("PolyGamma order must be a nonnegative integer"))?;
    Ok(if order == 0 {
        SpecialFunction::Digamma
    } else {
        SpecialFunction::PolyGamma(order)
    })
}

fn dilog_order(order: Option<i64>) -> PyResult<SpecialFunction> {
    match order {
        Some(2) => Ok(SpecialFunction::Dilog),
        Some(_) => Err(PyValueError::new_err(
            "numerical polylog supports only order 2 (the dilogarithm)",
        )),
        None => Err(PyValueError::new_err("polylog requires order=2")),
    }
}
