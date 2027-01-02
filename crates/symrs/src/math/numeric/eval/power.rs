use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::Signed;

use crate::math::HighPrecisionReal;

use super::NumericEvaluationError;

pub(in crate::math::numeric) fn rational_power_sign(
    base: Ordering,
    exponent: &BigRational,
) -> Option<bool> {
    match base {
        Ordering::Less if exponent.denom().bit(0) => Some(exponent.numer().bit(0)),
        Ordering::Less => None,
        Ordering::Equal if !exponent.is_positive() => None,
        Ordering::Equal | Ordering::Greater => Some(false),
    }
}

pub(in crate::math::numeric) fn rational_power(
    base: &HighPrecisionReal,
    exponent: &BigRational,
) -> Result<HighPrecisionReal, NumericEvaluationError> {
    let sign = if base.is_negative() {
        Ordering::Less
    } else if base.is_zero() {
        Ordering::Equal
    } else {
        Ordering::Greater
    };
    let negate = rational_power_sign(sign, exponent)
        .ok_or_else(|| NumericEvaluationError::DomainViolation("rational power base".to_owned()))?;
    if base.is_zero() {
        return Ok(base.clone());
    }
    let magnitude = base.abs();
    let half = BigRational::new(1.into(), 2.into());
    let value = if exponent.is_integer() {
        magnitude.checked_pow(exponent.numer())?
    } else if exponent == &half {
        magnitude.sqrt()?
    } else if exponent == &(-half) {
        HighPrecisionReal::one(base.precision()).checked_div(&magnitude.sqrt()?)?
    } else {
        let exponent = HighPrecisionReal::from_rational(exponent, base.precision())?;
        magnitude.ln()?.checked_mul(&exponent)?.exp()?
    };
    Ok(if negate { value.negated() } else { value })
}
