use std::f64::consts::E;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;

use super::{SpecialEvalError, require_finite};

// The nearest binary64 value to -1/e lies below the exact branch point.
const BRANCH_POINT_HI: f64 = -0.367_879_441_171_442_33;
const BRANCH_POINT_LO: f64 = 1.242_875_367_278_836_3e-17;

/// Evaluates the principal real Lambert W function at finite x > -1/e.
pub fn eval_product_log_f64(x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    if x <= BRANCH_POINT_HI {
        return Err(SpecialEvalError::Domain);
    }
    if x < -0.25 {
        return near_branch_point(x - BRANCH_POINT_HI - BRANCH_POINT_LO);
    }
    if x > 1.0 {
        return positive_large(x);
    }

    let mut w = x;
    for _ in 0..16 {
        // Compute w*exp(w) - x without first rounding exp(w) near one.
        let exp_w_minus_one = w.exp_m1();
        let wp1 = 1.0 + w;
        let residual = w.mul_add(exp_w_minus_one, w - x);
        let step = residual / (wp1 * (1.0 + exp_w_minus_one) - (w + 2.0) * residual / (2.0 * wp1));
        if step.abs() <= f64::EPSILON * w.abs() {
            return Ok(w - step);
        }
        w -= step;
    }
    Err(SpecialEvalError::NoConvergence)
}

/// Evaluates real Lambert W on branch `0` (`x > -1/e`) or branch `-1` (`-1/e < x < 0`).
pub fn eval_product_log_branch_f64(branch: i32, x: f64) -> Result<f64, SpecialEvalError> {
    match branch {
        0 => eval_product_log_f64(x),
        -1 => eval_product_log_minus_one_f64(x),
        _ => Err(SpecialEvalError::Domain),
    }
}

fn eval_product_log_minus_one_f64(x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    if x == 0.0 {
        return Err(SpecialEvalError::Pole);
    }
    if x <= BRANCH_POINT_HI || x > 0.0 {
        return Err(SpecialEvalError::Domain);
    }
    if x < -0.25 {
        return near_branch_point_minus_one(x - BRANCH_POINT_HI - BRANCH_POINT_LO);
    }
    // Solve u - ln(u) = -ln(-x) for u = -W_{-1}(x) > 1 without underflow for tiny |x|.
    let neg_log_abs_x = -(-x).ln();
    let mut u = neg_log_abs_x + neg_log_abs_x.ln();
    for _ in 0..20 {
        let step = ((u - neg_log_abs_x) - u.ln()) * (u / (u - 1.0));
        u -= step;
        if step.abs() <= f64::EPSILON * u {
            return Ok(-u);
        }
    }
    Err(SpecialEvalError::NoConvergence)
}

pub(in crate::math::numeric) fn product_log_minus_one_domain(value: &BigRational) -> Option<bool> {
    if !value.is_negative() {
        return Some(false);
    }
    product_log_domain(value)
}

pub(in crate::math::numeric) fn product_log_domain(value: &BigRational) -> Option<bool> {
    if !value.is_negative() {
        return Some(true);
    }
    // The series sum through 1/24! is N/D. The omitted tail is strictly
    // between zero and 1/(24*D), by comparison with a geometric series.
    const D: u128 = 620_448_401_733_239_439_360_000;
    const N: u128 = 1_686_553_615_927_922_354_187_745;
    let lower = BigRational::new(-BigInt::from(D), BigInt::from(N));
    let upper = BigRational::new(-BigInt::from(24 * D), BigInt::from(24 * N + 1));
    if value <= &lower {
        Some(false)
    } else if value >= &upper {
        Some(true)
    } else {
        None
    }
}

fn near_branch_point(offset: f64) -> Result<f64, SpecialEvalError> {
    // Solve q + log(1 - q) = log(1 - e*offset) for q = 1 + W(x),
    // avoiding the subtraction of order-one values near the branch point.
    let delta = E * offset;
    let target = (-delta).ln_1p();
    let p = (2.0 * delta).sqrt();
    let mut q = p * (1.0 - p / 3.0);
    for _ in 0..16 {
        let step = ((q + (-q).ln_1p()) - target) * (1.0 - q) / q;
        q += step;
        if step.abs() <= f64::EPSILON {
            return Ok(q - 1.0);
        }
    }
    Err(SpecialEvalError::NoConvergence)
}

fn near_branch_point_minus_one(offset: f64) -> Result<f64, SpecialEvalError> {
    // Solve ln(1 + q) - q = ln(1 - e*offset) for q = -1 - W_{-1}(x) > 0.
    let delta = E * offset;
    let target = (-delta).ln_1p();
    let p = (2.0 * delta).sqrt();
    let mut q = p * (1.0 + p / 3.0);
    for _ in 0..16 {
        let step = ((q.ln_1p() - q) - target) * (1.0 + q) / q;
        q += step;
        if step.abs() <= f64::EPSILON * (1.0 + q) {
            return Ok(-(1.0 + q));
        }
    }
    Err(SpecialEvalError::NoConvergence)
}

fn positive_large(x: f64) -> Result<f64, SpecialEvalError> {
    // The logarithmic equation avoids overflow even at f64::MAX.
    let log_x = x.ln();
    let mut w = x.ln_1p();
    for _ in 0..16 {
        let step = ((w - log_x) + w.ln()) * (w / (1.0 + w));
        w -= step;
        if step.abs() <= f64::EPSILON * w {
            return Ok(w);
        }
    }
    Err(SpecialEvalError::NoConvergence)
}
