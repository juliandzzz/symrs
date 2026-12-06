use std::f64::consts::{EULER_GAMMA, FRAC_2_SQRT_PI, FRAC_PI_2};

use super::{SpecialEvalError, finite_result, require_finite};

const RECIP_SQRT_PI: f64 = 0.5 * FRAC_2_SQRT_PI;
const ZETA_TWO: f64 = 1.644_934_066_848_226_4;

/// Evaluates the error function at a finite real argument.
pub fn eval_erf_f64(x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    let a = x.abs();
    if a <= 1.0 {
        Ok(erf_series(x))
    } else {
        Ok((1.0 - erfc_positive(a)).copysign(x))
    }
}

/// Evaluates the complementary error function at a finite real argument.
pub fn eval_erfc_f64(x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    let a = x.abs();
    if a <= 1.0 {
        return Ok(1.0 - erf_series(x));
    }
    let tail = erfc_positive(a);
    Ok(if x < 0.0 { 2.0 - tail } else { tail })
}

/// Evaluates the imaginary error function at a finite real argument.
pub fn eval_erfi_f64(x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    let a = x.abs();
    if a >= 27.0 {
        return Err(SpecialEvalError::Overflow);
    }
    let square = a * a;
    if a < 8.0 {
        let mut term = 1.0;
        let mut sum = term;
        for n in 1..=256 {
            let n = f64::from(n);
            term *= square / n;
            let addend = term / (2.0 * n + 1.0);
            sum += addend;
            if addend <= f64::EPSILON * sum {
                return Ok((FRAC_2_SQRT_PI * x) * sum);
            }
        }
        return Err(SpecialEvalError::NoConvergence);
    }
    let scale = RECIP_SQRT_PI / a * factorial_asymptotic(square.recip(), 0.5);
    let value = scaled_exp(square, a.mul_add(a, -square), scale);
    finite_result(value.copysign(x))
}

/// Evaluates the real principal value of Ei; zero is singular.
pub fn eval_exp_integral_ei_f64(x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    if x == 0.0 {
        return Err(SpecialEvalError::Pole);
    }
    if x <= -1.0 {
        return Ok(-scaled_exp(x, 0.0, gamma_tail_real(0.0, -x)));
    }
    if x >= 720.0 {
        return Err(SpecialEvalError::Overflow);
    }
    if x >= 40.0 {
        let inv = x.recip();
        let value = scaled_exp(x, 0.0, inv * factorial_asymptotic(inv, 1.0));
        return finite_result(value);
    }
    // The usual logarithm-plus-series expression cancels at Ei's positive root.
    const ROOT_HI: f64 = 0.372_507_410_781_366_6;
    const ROOT_LO: f64 = 1.314_018_341_438_602_8e-17;
    let offset = x - ROOT_HI;
    if offset.abs() <= 0.0625 {
        return Ok(ei_at_root(ROOT_HI, offset - ROOT_LO));
    }
    ei_series(x)
}

/// Evaluates the real logarithmic integral li(x) = Ei(ln(x)) for x > 0, x != 1.
pub fn eval_log_integral_f64(x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    if x <= 0.0 {
        return Err(SpecialEvalError::Domain);
    }
    if x == 1.0 {
        return Err(SpecialEvalError::Pole);
    }
    eval_exp_integral_ei_f64(x.ln())
}

/// Evaluates the real generalized exponential integral Eₙ for integer n ≥ 0.
/// The argument must be finite and nonnegative; at zero only orders n ≥ 2 are finite.
pub fn eval_exp_integral_e_f64(order: u32, x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    if x < 0.0 {
        return Err(SpecialEvalError::Domain);
    }
    if x == 0.0 {
        return match order {
            0 | 1 => Err(SpecialEvalError::Pole),
            _ => Ok(f64::from(order - 1).recip()),
        };
    }
    if order == 0 {
        return finite_result(scaled_exp(-x, 0.0, x.recip()));
    }
    // At n ≥ 16 the 128-level fraction already converges to binary64
    // accuracy even at x = 0 (relative truncation error ≤ 1/binomial(142, 14)).
    if x >= 1.0 || order >= 16 {
        return Ok(scaled_exp(
            -x,
            0.0,
            gamma_tail_real(1.0 - f64::from(order), x),
        ));
    }
    // E₁(x) = -Ei(-x). For x < 1 forward recurrence has no large cancellation.
    let mut value = -ei_series(-x)?;
    let exp_neg_x = (-x).exp();
    for n in 1..order {
        value = (-x).mul_add(value, exp_neg_x) / f64::from(n);
    }
    Ok(value)
}

/// Evaluates the sine integral Si at a finite real argument.
pub fn eval_sin_integral_f64(x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    let a = x.abs();
    if a < 4.0 {
        Ok(si_series(x))
    } else {
        let (sin, cos) = a.sin_cos();
        // Γ(0, -ix) = -Ci(x) + i(π/2 - Si(x)) for x > 0.
        let (_, im) = oscillating_gamma_tail(0.0, a, sin, cos);
        Ok((FRAC_PI_2 - im).copysign(x))
    }
}

/// Evaluates the cosine integral Ci on the positive real axis; zero is singular.
pub fn eval_cos_integral_f64(x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    if x < 0.0 {
        return Err(SpecialEvalError::Domain);
    }
    if x == 0.0 {
        return Err(SpecialEvalError::Pole);
    }
    if x < 4.0 {
        Ok(ci_series(x))
    } else {
        let (sin, cos) = x.sin_cos();
        let (re, _) = oscillating_gamma_tail(0.0, x, sin, cos);
        Ok(-re)
    }
}

/// Evaluates S(x), with integrand sin(πt²/2), at a finite real argument.
pub fn eval_fresnel_s_f64(x: f64) -> Result<f64, SpecialEvalError> {
    fresnel_pair(x).map(|(_, s)| s)
}

/// Evaluates C(x), with integrand cos(πt²/2), at a finite real argument.
pub fn eval_fresnel_c_f64(x: f64) -> Result<f64, SpecialEvalError> {
    fresnel_pair(x).map(|(c, _)| c)
}

/// Evaluates Li₂ on its real branch, x ≤ 1 and finite.
pub fn eval_dilog_f64(x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    if x > 1.0 {
        return Err(SpecialEvalError::Domain);
    }
    if x < -1.0 {
        // Inversion keeps the series argument small without forming 1 - x.
        Ok(-ZETA_TWO - 0.5 * (-x).ln().powi(2) - dilog_negative(x.recip()))
    } else if x < 0.0 {
        Ok(dilog_negative(x))
    } else if x <= 0.5 {
        Ok(dilog_series(x))
    } else if x < 1.0 {
        Ok(ZETA_TWO - x.ln() * (-x).ln_1p() - dilog_series(1.0 - x))
    } else {
        Ok(ZETA_TWO)
    }
}

fn erf_series(x: f64) -> f64 {
    let square = -x * x;
    let mut term = 1.0;
    let mut sum = term;
    for n in 1..=17 {
        let n = f64::from(n);
        term *= square / n;
        sum += term / (2.0 * n + 1.0);
    }
    (FRAC_2_SQRT_PI * x) * sum
}

fn erfc_positive(x: f64) -> f64 {
    if x >= 28.0 {
        return 0.0;
    }
    let square = x * x;
    let scale = RECIP_SQRT_PI * x * gamma_tail_real(0.5, square);
    scaled_exp(-square, -x.mul_add(x, -square), scale)
}

fn ei_series(x: f64) -> Result<f64, SpecialEvalError> {
    let mut term = x;
    let mut sum = term;
    for n in 2..=128 {
        let n = f64::from(n);
        term *= x / n;
        let addend = term / n;
        sum += addend;
        if addend.abs() <= f64::EPSILON * sum.abs() {
            return Ok((EULER_GAMMA + x.abs().ln()) + sum);
        }
    }
    Err(SpecialEvalError::NoConvergence)
}

fn ei_at_root(root: f64, offset: f64) -> f64 {
    // Integrate the local expansion of Ei' = exp(x)/x about the root.
    let ratio = -offset / root;
    let mut exp_term = 1.0;
    let mut derivative_term = 1.0;
    let mut sum = derivative_term;
    for n in 1..=24 {
        let n = f64::from(n);
        exp_term *= offset / n;
        derivative_term = ratio.mul_add(derivative_term, exp_term);
        sum += derivative_term / (n + 1.0);
    }
    (root.exp() / root * offset) * sum
}

fn factorial_asymptotic(inv: f64, shift: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = term;
    for n in 0.. {
        let ratio = (f64::from(n) + shift) * inv;
        if ratio >= 1.0 {
            break;
        }
        term *= ratio;
        sum += term;
        if term <= f64::EPSILON * sum {
            break;
        }
    }
    sum
}

fn scaled_exp(exponent: f64, correction: f64, scale: f64) -> f64 {
    // Scale before the second half-exponential to retain subnormal tails
    // and avoid overflowing while the final value is still representable.
    let half = (0.5 * exponent).exp();
    ((half * scale) * correction.exp()) * half
}

fn si_series(x: f64) -> f64 {
    let square = -x * x;
    let mut term = 1.0;
    let mut sum = term;
    for n in 1..=17 {
        let even = 2.0 * f64::from(n);
        term *= square / (even * (even + 1.0));
        sum += term / (even + 1.0);
    }
    x * sum
}

fn ci_series(x: f64) -> f64 {
    let square = -x * x;
    let mut term = 1.0;
    let mut sum = 0.0;
    for n in 1..=17 {
        let even = 2.0 * f64::from(n);
        term *= square / ((even - 1.0) * even);
        sum += term / even;
    }
    (EULER_GAMMA + x.ln()) + sum
}

// Backward continued fraction for Γ(a,z)/(zᵃ exp(-z)), DLMF §8.9.
fn gamma_tail_real(a: f64, z: f64) -> f64 {
    let mut tail = 0.0;
    for n in (0..gamma_depth(z)).rev() {
        let n = f64::from(n);
        let k = n + 1.0;
        tail = (z + (2.0 * n + 1.0 - a) - k * (k - a) * tail).recip();
    }
    tail
}

fn oscillating_gamma_tail(a: f64, phase: f64, sin: f64, cos: f64) -> (f64, f64) {
    let mut re = 0.0;
    let mut im = 0.0;
    for n in (0..gamma_depth(phase)).rev() {
        let n = f64::from(n);
        let k = n + 1.0;
        let coeff = k * (k - a);
        let dr = 2.0 * n + 1.0 - a - coeff * re;
        let di = -phase - coeff * im;
        // di is negative with |di| >= phase. Scale by it to avoid squaring
        // the potentially enormous imaginary argument of the fraction.
        let ratio = dr / di;
        im = -di.recip() / ratio.mul_add(ratio, 1.0);
        re = -ratio * im;
    }
    // Restore exp(i·phase); the caller supplies the range-reduced phase.
    (re.mul_add(cos, -im * sin), re.mul_add(sin, im * cos))
}

fn gamma_depth(magnitude: f64) -> i32 {
    // The continued fraction converges faster away from its branch point at zero.
    if magnitude < 8.0 {
        128
    } else if magnitude < 32.0 {
        64
    } else if magnitude < 128.0 {
        32
    } else {
        16
    }
}

fn fresnel_pair(x: f64) -> Result<(f64, f64), SpecialEvalError> {
    require_finite(x)?;
    let a = x.abs();
    if a < 1.5 {
        return Ok(fresnel_series(x));
    }
    // At 2^54 and beyond, both tails are less than half an ulp below 0.5.
    if a >= 18_014_398_509_481_984.0 {
        let limit = 0.5_f64.copysign(x);
        return Ok((limit, limit));
    }
    let square = a * a;
    let (sin, cos) = fresnel_phase(square, a.mul_add(a, -square));
    // The normalized complex tail equals (x/2) exp(i·phase) times the Γ fraction.
    let (re, im) = oscillating_gamma_tail(0.5, FRAC_PI_2 * square, sin, cos);
    let scale = -0.5 * a;
    Ok((
        scale.mul_add(re, 0.5).copysign(x),
        scale.mul_add(im, 0.5).copysign(x),
    ))
}

fn fresnel_series(x: f64) -> (f64, f64) {
    let phase = (FRAC_PI_2 * x) * x;
    let square = -phase * phase;
    let (mut tc, mut ts) = (1.0, 1.0);
    let (mut c, mut s) = (1.0, 1.0 / 3.0);
    for n in 1..=17 {
        let even = 2.0 * f64::from(n);
        tc *= square / ((even - 1.0) * even);
        ts *= square / (even * (even + 1.0));
        c += tc / (2.0 * even + 1.0);
        s += ts / (2.0 * even + 3.0);
    }
    (x * c, x * (phase * s))
}

fn fresnel_phase(square: f64, residual: f64) -> (f64, f64) {
    // Reduce x² modulo 4 before multiplying by π/2; retain the exact FMA
    // residual because rounding x² alone can erase all phase information.
    let high = square % 4.0;
    let low = residual % 4.0;
    let high_turn = high.round();
    let low_turn = low.round();
    let (sin, cos) = (FRAC_PI_2 * ((high - high_turn) + (low - low_turn))).sin_cos();
    match ((high_turn + low_turn) as i32).rem_euclid(4) {
        0 => (sin, cos),
        1 => (cos, -sin),
        2 => (-sin, -cos),
        _ => (-cos, sin),
    }
}

fn dilog_negative(x: f64) -> f64 {
    -dilog_series(x / (x - 1.0)) - 0.5 * (-x).ln_1p().powi(2)
}

fn dilog_series(x: f64) -> f64 {
    let mut power = 1.0;
    let mut sum = power;
    for n in 2..=50 {
        let n = f64::from(n);
        power *= x;
        let term = power / (n * n);
        sum += term;
        if term <= f64::EPSILON * sum {
            break;
        }
    }
    x * sum
}
