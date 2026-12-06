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
    eval_log_integral_f64, eval_sin_integral_f64,
};
pub use product_log::{eval_product_log_branch_f64, eval_product_log_f64};
pub(super) use product_log::{product_log_domain, product_log_minus_one_domain};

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
    LogIntegral,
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
            Self::LogIntegral => eval_log_integral_f64(x),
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
mod tests {
    use super::{
        SpecialEvalError, SpecialFunction, eval_exp_integral_e_f64, eval_product_log_branch_f64,
        eval_product_log_f64,
    };

    #[test]
    fn logarithmic_integral_evaluates_both_sides_of_the_pole() {
        let li = SpecialFunction::LogIntegral;
        for (x, expected) in [(0.5, -0.378_671_043_061_088), (2.0, 1.045_163_780_117_493)] {
            assert!((li.evaluate(x).unwrap() - expected).abs() <= 4.0 * f64::EPSILON);
        }
        assert_eq!(li.evaluate(1.0), Err(SpecialEvalError::Pole));
        for x in [-1.0, -0.0, 0.0, f64::NAN, f64::INFINITY] {
            assert_eq!(li.evaluate(x), Err(SpecialEvalError::Domain));
        }
    }

    #[test]
    fn product_log_resolves_the_branch_point_and_avoids_overflow() {
        let below_branch = -0.367_879_441_171_442_33_f64;
        assert_eq!(
            eval_product_log_f64(below_branch),
            Err(SpecialEvalError::Domain)
        );
        assert_eq!(
            eval_product_log_f64(f64::INFINITY),
            Err(SpecialEvalError::Domain)
        );
        assert_eq!(
            eval_product_log_f64(-0.0).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            eval_product_log_f64(f64::from_bits(1)).unwrap().to_bits(),
            1
        );

        // Reference values use exact binary64 inputs and 90-digit mpmath evaluation.
        for (x, expected) in [
            (below_branch.next_up(), -0.999_999_984_695_745_9),
            (-0.36787, -0.992_852_729_821_527_7),
            (-0.25, -0.357_402_956_181_388_9),
            (1.0, 0.567_143_290_409_783_8),
            (1e100, 224.843_106_445_118_5),
            (f64::MAX, 703.227_033_104_770_2),
        ] {
            let value = eval_product_log_f64(x).unwrap();
            assert!(
                (value / expected - 1.0).abs() <= 4.0 * f64::EPSILON,
                "W({x})={value}"
            );
        }
    }

    #[test]
    fn product_log_stays_on_the_principal_branch_throughout_the_iteration_ranges() {
        let start = (-0.367_879_441_171_442_33_f64).next_up();
        for i in 0..=4096 {
            let x = start + (1.0 - start) * (f64::from(i) / 4096.0);
            let w = eval_product_log_f64(x).unwrap_or_else(|err| panic!("W({x}): {err}"));
            assert!(w >= -1.0, "W({x})={w}");
            assert!(
                (w * w.exp() / x - 1.0).abs() <= 8.0 * f64::EPSILON,
                "W({x})={w}"
            );
        }
    }

    #[test]
    fn product_log_minus_one_resolves_the_lower_real_branch() {
        let below_branch = -0.367_879_441_171_442_33_f64;
        assert_eq!(
            eval_product_log_branch_f64(-1, below_branch),
            Err(SpecialEvalError::Domain)
        );
        assert_eq!(
            eval_product_log_branch_f64(-1, 0.0),
            Err(SpecialEvalError::Pole)
        );
        assert_eq!(
            eval_product_log_branch_f64(-1, 0.25),
            Err(SpecialEvalError::Domain)
        );
        assert_eq!(
            eval_product_log_branch_f64(1, -0.25),
            Err(SpecialEvalError::Domain)
        );

        // Reference values use exact binary64 inputs and 50-digit mpmath evaluation.
        for (x, expected) in [
            (below_branch.next_up(), -1.000_000_015_304_254_3),
            (-0.36787, -1.007_181_488_951_078_4),
            (-0.25, -2.153_292_364_110_349_6),
            (-1e-10, -26.295_238_819_246_926),
            (-1e-100, -235.721_158_875_685_32),
        ] {
            let value = eval_product_log_branch_f64(-1, x).unwrap();
            assert!(value < -1.0, "W_-1({x})={value}");
            assert!(
                (value / expected - 1.0).abs() <= 4.0 * f64::EPSILON,
                "W_-1({x})={value} vs {expected}"
            );
        }

        let start = below_branch.next_up();
        for i in 0..=2048 {
            let x = start * (1.0 - f64::from(i) / 2049.0);
            let w =
                eval_product_log_branch_f64(-1, x).unwrap_or_else(|err| panic!("W_-1({x}): {err}"));
            assert!(w < -1.0, "W_-1({x})={w}");
            assert!(
                (w * w.exp() / x - 1.0).abs() <= 8.0 * f64::EPSILON,
                "W_-1({x})={w}"
            );
        }
    }

    #[test]
    fn exponential_integral_is_accurate_across_order_and_argument_regimes() {
        // 90-digit mpmath expint; at the maximum order, use quadrature after
        // substituting t = exp(s/(n-1)) in the defining integral.
        for (order, x, expected) in [
            (0, 3.0, 0.016_595_689_455_954_65),
            (1, 1e-300, 690.198_312_233_312_2),
            (1, 0.5, 0.559_773_594_776_160_8),
            (1, 1.0, 0.219_383_934_395_520_29),
            (1, 10.0, 4.156_968_929_685_325e-6),
            (2, 0.5, 0.326_643_862_324_553),
            (15, 0.999, 0.024_436_446_457_150_023),
            (16, 1e-30, 0.066_666_666_666_666_67),
            (16, 0.999, 0.022_922_366_306_864_67),
            (100, 0.125, 0.008_902_754_721_747_855),
            (u32::MAX, 0.5, 1.412_189_239_460_187_4e-10),
        ] {
            let value = eval_exp_integral_e_f64(order, x).unwrap();
            assert!(
                (value / expected - 1.0).abs() <= 8.0 * f64::EPSILON,
                "E_{order}({x})={value}"
            );
        }
        assert_eq!(eval_exp_integral_e_f64(1, 735.0).unwrap().to_bits(), 17);
        assert_eq!(eval_exp_integral_e_f64(1, f64::MAX).unwrap().to_bits(), 0);
    }

    #[test]
    fn exponential_integral_distinguishes_domain_pole_and_overflow() {
        assert_eq!(eval_exp_integral_e_f64(0, 0.0), Err(SpecialEvalError::Pole));
        assert_eq!(
            eval_exp_integral_e_f64(1, -0.0),
            Err(SpecialEvalError::Pole)
        );
        assert_eq!(eval_exp_integral_e_f64(3, 0.0), Ok(0.5));
        assert_eq!(
            eval_exp_integral_e_f64(1, f64::NAN),
            Err(SpecialEvalError::Domain)
        );
        assert_eq!(
            eval_exp_integral_e_f64(2, -1.0),
            Err(SpecialEvalError::Domain)
        );
        assert_eq!(
            eval_exp_integral_e_f64(0, f64::from_bits(1)),
            Err(SpecialEvalError::Overflow)
        );
    }
}
