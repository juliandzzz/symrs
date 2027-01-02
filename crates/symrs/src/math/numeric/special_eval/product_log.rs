//! Binary64 adapters and exact guards for the real Lambert W branches.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use symrs_algebra::ball::{Error, RealBall};
use symrs_algebra::high_precision::BinaryPrecision;

use super::{SpecialEvalError, require_finite};

/// Evaluates the principal real Lambert W function at finite x > -1/e.
pub fn eval_product_log_f64(x: f64) -> Result<f64, SpecialEvalError> {
    eval_product_log_branch_f64(0, x)
}

/// Evaluates real Lambert W on branch `0` (`x > -1/e`) or branch `-1` (`-1/e < x < 0`).
pub fn eval_product_log_branch_f64(branch: i32, x: f64) -> Result<f64, SpecialEvalError> {
    require_finite(x)?;
    if x == 0.0 {
        return match branch {
            0 => Ok(x),
            -1 => Err(SpecialEvalError::Pole),
            _ => Err(SpecialEvalError::Domain),
        };
    }
    // RealBall rounds fractional bits. Near zero W₀(x) ~ x, so preserve
    // the input exponent as well as a full binary64 significand.
    let input = BigRational::from_float(x).ok_or(SpecialEvalError::Domain)?;
    let extra = if branch == 0 {
        input.denom().bits().saturating_sub(input.numer().bits())
    } else {
        0
    };
    let bits = u32::try_from(extra)
        .ok()
        .and_then(|b| b.checked_add(f64::MANTISSA_DIGITS + 8))
        .ok_or(SpecialEvalError::NoConvergence)?;
    let p = BinaryPrecision::new(bits).map_err(|_| SpecialEvalError::NoConvergence)?;
    RealBall::from_rational(&input, p)
        .product_log(branch)
        .map_err(|error| match error {
            Error::Domain(_) => SpecialEvalError::Domain,
            Error::Cancelled(error) => SpecialEvalError::Cancelled(error),
            _ => SpecialEvalError::NoConvergence,
        })?
        .midpoint()
        .to_f64()
        .ok_or(SpecialEvalError::Overflow)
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

#[cfg(test)]
mod tests {
    use super::{SpecialEvalError, eval_product_log_branch_f64};

    #[test]
    fn product_log_binary64_propagates_cancellation() {
        let token = crate::CancellationToken::new();
        token.cancel();
        for branch in [0, -1] {
            let result =
                crate::with_cancellation(&token, || eval_product_log_branch_f64(branch, -0.25));
            assert_eq!(
                result,
                Err(SpecialEvalError::Cancelled(crate::Cancelled::requested()))
            );
        }
    }
}
