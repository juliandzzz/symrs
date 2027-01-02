//! Binary64 gamma kernels and finite real special-function error contracts.

use std::f64::consts::{E, EULER_GAMMA, PI};

use thiserror::Error;

/// Real special-function evaluation failures. Underflow rounds to zero.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SpecialEvalError {
    /// Interrupted by a cancellation request or deadline.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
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

/// Rejects a nonfinite argument before invoking a real binary64 kernel.
pub fn require_finite(x: f64) -> Result<(), SpecialEvalError> {
    if x.is_finite() {
        Ok(())
    } else {
        Err(SpecialEvalError::Domain)
    }
}

/// Distinguishes overflow of a kernel result from a nonfinite input.
pub fn finite_result(x: f64) -> Result<f64, SpecialEvalError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(SpecialEvalError::Overflow)
    }
}

const LOG_SQRT_TWO_PI: f64 = 0.918_938_533_204_672_7;

// B_(2k)/(2k)! for the Riemann and Hurwitz zeta tails.
pub(crate) const BERNOULLI_OVER_FACTORIAL: [f64; 10] = [
    1.0 / 12.0,
    -1.0 / 720.0,
    1.0 / 30_240.0,
    -1.0 / 1_209_600.0,
    1.0 / 47_900_160.0,
    -691.0 / 1_307_674_368_000.0,
    1.0 / 74_724_249_600.0,
    -3617.0 / 10_670_622_842_880_000.0,
    43_867.0 / 5_109_094_217_170_944_000.0,
    -174_611.0 / 802_857_662_698_291_200_000.0,
];

/// Evaluates the real Gamma function, excluding nonpositive integer poles.
pub fn eval_gamma_f64(x: f64) -> Result<f64, SpecialEvalError> {
    let log_value = eval_lgamma_f64(x)?;
    let sign = if x < 0.0 { sin_cos_pi(x).0 } else { 1.0 };
    finite_result(log_value.exp().copysign(sign))
}

/// Evaluates `ln(|Γ(x)|)`, excluding nonpositive integer poles.
pub fn eval_lgamma_f64(x: f64) -> Result<f64, SpecialEvalError> {
    check_gamma_domain(x)?;
    if x > 0.0 {
        finite_result(log_gamma_positive(x))
    } else {
        finite_result(PI.ln() - sin_cos_pi(x).0.abs().ln() - log_gamma_positive(1.0 - x))
    }
}

/// Evaluates the real logarithmic derivative of Gamma.
pub fn eval_digamma_f64(x: f64) -> Result<f64, SpecialEvalError> {
    check_gamma_domain(x)?;
    if x > 0.0 {
        finite_result(digamma_positive(x))
    } else {
        let (sin, cos) = sin_cos_pi(x);
        finite_result(digamma_positive(1.0 - x) - (PI * cos) / sin)
    }
}

/// Evaluates the real `order`th derivative of Digamma,
/// excluding nonpositive integer poles. Order one is Trigamma.
pub fn eval_polygamma_f64(order: u32, x: f64) -> Result<f64, SpecialEvalError> {
    if order == 0 {
        return eval_digamma_f64(x);
    }
    check_gamma_domain(x)?;
    let p = f64::from(order) + 1.0;
    let even = order.is_multiple_of(2);
    if x > 0.0 {
        let value = log_positive_polygamma(p, x).exp();
        return finite_result(if even { -value } else { value });
    }
    let left = x - x.floor();
    let right = x.ceil() - x;
    if even && left == right {
        return finite_result(-log_positive_polygamma(p, 1.0 - x).exp());
    }
    // Move to the first positive argument and sum the crossed poles by
    // subtracting the discarded Hurwitz tail, without stepping through them.
    let z_left = log_hurwitz_zeta(p, left);
    let z_right = log_hurwitz_zeta(p, right);
    let tail = log_hurwitz_zeta(p, 1.0 - x);
    let (log_abs, sign) = if even && left < right {
        (
            log_add(z_left + log_one_minus_exp(z_right - z_left), tail),
            -1.0,
        )
    } else {
        let combined = if even {
            z_right + log_one_minus_exp(z_left - z_right)
        } else {
            log_add(z_left, z_right)
        };
        if combined >= tail {
            (combined + log_one_minus_exp(tail - combined), 1.0)
        } else {
            (tail + log_one_minus_exp(combined - tail), -1.0)
        }
    };
    finite_result((log_gamma_positive(p) + log_abs).exp().copysign(sign))
}

fn check_gamma_domain(x: f64) -> Result<(), SpecialEvalError> {
    require_finite(x)?;
    if x <= 0.0 && x.fract() == 0.0 {
        return Err(SpecialEvalError::Pole);
    }
    Ok(())
}

pub(crate) fn sin_cos_pi(x: f64) -> (f64, f64) {
    let reduced = x % 2.0;
    let integer = reduced.round();
    let half_turns = reduced - integer;
    let sign = if integer.abs() == 1.0 { -1.0 } else { 1.0 };
    let (sin, cos) = if half_turns.abs() == 0.5 {
        (half_turns.signum(), 0.0)
    } else {
        (PI * half_turns).sin_cos()
    };
    (sign * sin, sign * cos)
}

pub(crate) fn log_gamma_positive(mut x: f64) -> f64 {
    if x >= 8.0 {
        return (x - 0.5).mul_add(x.ln() - 1.0, LOG_SQRT_TWO_PI - 0.5 + stirling_correction(x));
    }
    if x < 0.5 {
        return log_gamma_near_one(x) - x.ln();
    }
    let mut factor = 0.0;
    while x > 1.5 {
        x -= 1.0;
        factor += x.ln();
    }
    factor + log_gamma_near_one(x - 1.0)
}

fn stirling_correction(x: f64) -> f64 {
    // Stirling series, with the next term below double precision at x >= 8.
    const TERMS: [f64; 9] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360_360.0,
        1.0 / 156.0,
        -3617.0 / 122_400.0,
        43_867.0 / 244_188.0,
    ];
    let inv = x.recip();
    let v = inv * inv;
    inv * TERMS
        .into_iter()
        .rev()
        .fold(0.0, |sum: f64, term| sum.mul_add(v, term))
}

fn log_gamma_near_one(u: f64) -> f64 {
    // ln Γ(1+u) = −γu + Σ ζ(k)(−u)^k/k, |u| ≤ 1/2.
    const COEFFICIENTS: [f64; 27] = [
        0.822_467_033_424_113_2,
        0.400_685_634_386_531_43,
        0.270_580_808_427_784_54,
        0.207_385_551_028_673_98,
        0.169_557_176_997_408_2,
        0.144_049_896_768_846_1,
        0.125_509_669_524_743_04,
        0.111_334_265_869_564_69,
        0.100_099_457_512_781_8,
        0.090_954_017_145_829_04,
        0.083_353_840_546_109,
        0.076_932_516_411_352_2,
        0.071_432_946_295_361_33,
        0.066_668_705_882_420_46,
        0.062_500_955_141_213_04,
        0.058_823_978_658_684_585,
        0.055_555_767_627_403_614,
        0.052_631_679_379_616_66,
        0.050_000_047_698_101_69,
        0.047_619_070_330_142_226,
        0.045_454_556_293_204_67,
        0.043_478_266_053_040_26,
        0.041_666_669_150_341_21,
        0.040_000_001_192_140_14,
        0.038_461_539_034_675_18,
        0.037_037_037_312_989_324,
        0.035_714_285_847_333_355,
    ];
    let mut series: f64 = 0.0;
    // Beyond k=28, replacing ζ(k) by 1 changes the sum by less than 2⁻⁵⁶.
    for k in (29..=55).rev() {
        series = series.mul_add(-u, f64::from(k).recip());
    }
    for coefficient in COEFFICIENTS.into_iter().rev() {
        series = series.mul_add(-u, coefficient);
    }
    u * series.mul_add(u, -EULER_GAMMA)
}

fn digamma_positive(mut x: f64) -> f64 {
    let mut recurrence = 0.0;
    while x < 12.0 {
        recurrence -= x.recip();
        x += 1.0;
    }
    let inv_squared = x.recip().powi(2);
    let correction = inv_squared
        * (-1.0 / 12.0
            + inv_squared
                * (1.0 / 120.0
                    + inv_squared
                        * (-1.0 / 252.0
                            + inv_squared
                                * (1.0 / 240.0
                                    + inv_squared
                                        * (-1.0 / 132.0
                                            + inv_squared
                                                * (691.0 / 32_760.0
                                                    + inv_squared
                                                        * (-1.0 / 12.0
                                                            + inv_squared
                                                                * (3617.0 / 8160.0))))))));
    recurrence + (x.ln() - 0.5 / x + correction)
}

fn hurwitz_euler_tail(p: f64, q: f64) -> f64 {
    let mut rising = p / q;
    let mut correction = 0.0;
    for (k, coefficient) in BERNOULLI_OVER_FACTORIAL.into_iter().enumerate() {
        correction += coefficient * rising;
        let i = (2 * k + 1) as f64;
        rising *= ((p + i) / q) * ((p + i + 1.0) / q);
    }
    q / (p - 1.0) + 0.5 + correction
}

fn log_positive_polygamma(p: f64, x: f64) -> f64 {
    if p >= 8.0 && (2.0..=4.0).contains(&(p / x)) {
        // Combine the dominant Stirling and Hurwitz terms before rounding.
        // When p ≈ e*x, subtracting p*ln(x) from ln Γ(p) loses many bits.
        const E_LO: f64 = 1.445_646_891_729_250_2e-16;
        let relative = (-E_LO).mul_add(x, (-E).mul_add(x, p)) / (E * x);
        return p.mul_add(
            relative.ln_1p(),
            LOG_SQRT_TWO_PI - 0.5 * p.ln() + stirling_correction(p) + hurwitz_sum(p, x).ln(),
        );
    }
    log_gamma_positive(p) + log_hurwitz_zeta(p, x)
}

fn log_hurwitz_zeta(p: f64, x: f64) -> f64 {
    (-p).mul_add(x.ln(), hurwitz_sum(p, x).ln())
}

fn hurwitz_sum(p: f64, x: f64) -> f64 {
    let mut sum = 0.0;
    let mut k = 0.0;
    loop {
        let q = x + k;
        let term = (-p * (k / x).ln_1p()).exp();
        if term * (1.0 + q / (p - 1.0)) <= f64::EPSILON * sum {
            return sum;
        }
        if q >= p.max(16.0) {
            return sum + term * hurwitz_euler_tail(p, q);
        }
        sum += term;
        k += 1.0;
    }
}

fn log_add(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

fn log_one_minus_exp(y: f64) -> f64 {
    if y < -std::f64::consts::LN_2 {
        (-y.exp()).ln_1p()
    } else {
        (-y.exp_m1()).ln()
    }
}
