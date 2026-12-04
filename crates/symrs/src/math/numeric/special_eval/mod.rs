//! Binary64 evaluation of real special functions.

mod bessel;
mod gamma;
mod integrals;
mod product_log;

use std::f64::consts::FRAC_PI_2;

use rayon::prelude::*;
use thiserror::Error;

pub use bessel::{eval_bessel_i_f64, eval_bessel_j_f64, eval_bessel_k_f64, eval_bessel_y_f64};
pub use gamma::{
    eval_digamma_f64, eval_gamma_f64, eval_lgamma_f64, eval_polygamma_f64, eval_zeta_f64,
};
pub use integrals::{
    eval_cos_integral_f64, eval_dilog_f64, eval_erf_f64, eval_erfc_f64, eval_erfi_f64,
    eval_exp_integral_e_f64, eval_exp_integral_ei_f64, eval_fresnel_c_f64, eval_fresnel_s_f64,
    eval_sin_integral_f64,
};
pub use product_log::eval_product_log_f64;
pub(super) use product_log::product_log_domain;

/// Real special-function evaluation failures. Underflow rounds to zero.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SpecialEvalError {
    /// A nonfinite input or an input outside the real domain.
    #[error("argument is outside the finite real domain")]
    Domain,
    /// An exact pole of the selected function.
    #[error("argument is a pole")]
    Pole,
    /// The finite mathematical value exceeds binary64 range.
    #[error("result exceeds binary64 range")]
    Overflow,
    /// The bounded evaluation method cannot resolve the requested point.
    #[error("numerical method did not converge within its resource bound")]
    NoConvergence,
}

/// A unary real special function, with its integer order fixed where applicable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpecialFunction {
    Gamma,
    LogAbsGamma,
    Digamma,
    PolyGamma(u32),
    Zeta,
    Erf,
    Erfc,
    Erfi,
    BesselJ(i32),
    BesselY(i32),
    BesselI(i32),
    BesselK(i32),
    EllipticK,
    EllipticE,
    ExpIntegralEi,
    SinIntegral,
    CosIntegral,
    FresnelS,
    FresnelC,
    Dilog,
}

impl SpecialFunction {
    /// Evaluates this function at one finite real point.
    pub fn evaluate(self, x: f64) -> Result<f64, SpecialEvalError> {
        match self {
            Self::Gamma => eval_gamma_f64(x),
            Self::LogAbsGamma => eval_lgamma_f64(x),
            Self::Digamma => eval_digamma_f64(x),
            Self::PolyGamma(n) => eval_polygamma_f64(n, x),
            Self::Zeta => eval_zeta_f64(x),
            Self::Erf => eval_erf_f64(x),
            Self::Erfc => eval_erfc_f64(x),
            Self::Erfi => eval_erfi_f64(x),
            Self::BesselJ(n) => eval_bessel_j_f64(n, x),
            Self::BesselY(n) => eval_bessel_y_f64(n, x),
            Self::BesselI(n) => eval_bessel_i_f64(n, x),
            Self::BesselK(n) => eval_bessel_k_f64(n, x),
            Self::EllipticK => eval_elliptic_k_f64(x),
            Self::EllipticE => eval_elliptic_e_f64(x),
            Self::ExpIntegralEi => eval_exp_integral_ei_f64(x),
            Self::SinIntegral => eval_sin_integral_f64(x),
            Self::CosIntegral => eval_cos_integral_f64(x),
            Self::FresnelS => eval_fresnel_s_f64(x),
            Self::FresnelC => eval_fresnel_c_f64(x),
            Self::Dilog => eval_dilog_f64(x),
        }
    }
}

/// Evaluates a function pointwise in input order, using Rayon for large batches.
///
/// Results (including failures) remain aligned with their input points,
/// independently of the Rayon pool size.
pub fn eval_special_batch_f64(
    function: SpecialFunction,
    points: &[f64],
) -> Vec<Result<f64, SpecialEvalError>> {
    const PARALLEL_THRESHOLD: usize = 256;
    let evaluate = |&x: &f64| function.evaluate(x);
    if points.len() < PARALLEL_THRESHOLD {
        points.iter().map(evaluate).collect()
    } else {
        points.par_iter().map(evaluate).collect()
    }
}

/// Complete elliptic integral of the first kind, with parameter `m = k²`.
/// Negative parameters are supported; `m = 1` is singular.
pub fn eval_elliptic_k_f64(m: f64) -> Result<f64, SpecialEvalError> {
    require_elliptic_parameter(m)?;
    if m == 1.0 {
        return Err(SpecialEvalError::Pole);
    }
    Ok(elliptic_agm(m).0)
}

/// Complete elliptic integral of the second kind, with parameter `m = k²`.
/// The real domain is `m <= 1` and the value at `m = 1` is 1.
pub fn eval_elliptic_e_f64(m: f64) -> Result<f64, SpecialEvalError> {
    require_elliptic_parameter(m)?;
    if m == 1.0 {
        return Ok(1.0);
    }
    Ok(elliptic_agm(m).1)
}

fn require_elliptic_parameter(m: f64) -> Result<(), SpecialEvalError> {
    require_finite(m)?;
    if m > 1.0 {
        Err(SpecialEvalError::Domain)
    } else {
        Ok(())
    }
}

fn elliptic_agm(m: f64) -> (f64, f64) {
    let mut a = 1.0;
    let mut b = (1.0 - m).sqrt();
    let mut e_factor = 1.0 - 0.5 * m;
    let mut weight = 1.0;
    while (a - b).abs() > f64::EPSILON * a.max(b) {
        let c = 0.5 * (a - b);
        e_factor = (-weight * c).mul_add(c, e_factor);
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
        weight *= 2.0;
    }
    let k = FRAC_PI_2 / a;
    (k, k * e_factor)
}

fn require_finite(x: f64) -> Result<(), SpecialEvalError> {
    if x.is_finite() {
        Ok(())
    } else {
        Err(SpecialEvalError::Domain)
    }
}

fn finite_result(x: f64) -> Result<f64, SpecialEvalError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(SpecialEvalError::Overflow)
    }
}

#[cfg(test)]
mod tests;
