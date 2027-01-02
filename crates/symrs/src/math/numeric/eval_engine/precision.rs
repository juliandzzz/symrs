//! Decimal rounding and high-precision real arithmetic for evaluation.

use std::fmt;

use crate::ExprError;
use crate::math::{BinaryPrecision, HighPrecisionError, HighPrecisionReal};
use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

/// Failure while evaluating a symbolic expression numerically.
#[derive(Debug)]
pub struct NumericError(String);

impl NumericError {
    pub(super) fn new(message: String) -> Self {
        Self(message)
    }

    pub fn message(self) -> String {
        self.0
    }
}

impl fmt::Display for NumericError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl From<String> for NumericError {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<HighPrecisionError> for NumericError {
    fn from(error: HighPrecisionError) -> Self {
        Self(error.to_string())
    }
}

impl From<ExprError> for NumericError {
    fn from(error: ExprError) -> Self {
        Self(error.to_string())
    }
}

type Result<T> = std::result::Result<T, NumericError>;

pub(super) fn round_decimal(value: &BigRational, digits: usize) -> Result<BigRational> {
    if value.is_zero() {
        return Ok(BigRational::zero());
    }
    let scale =
        BigInt::from(10).pow(u32::try_from(digits).map_err(|e| NumericError::new(e.to_string()))?);
    Ok(round_scaled(value, &scale))
}

pub(super) fn round_scaled(value: &BigRational, scale: &BigInt) -> BigRational {
    BigRational::new(
        round_half_even(&(value.numer() * scale), value.denom()),
        scale.clone(),
    )
}

fn round_half_even(numerator: &BigInt, denominator: &BigInt) -> BigInt {
    let (quotient, remainder) = numerator.div_mod_floor(denominator);
    match (&remainder * BigInt::from(2)).cmp(denominator) {
        std::cmp::Ordering::Greater => quotient + BigInt::one(),
        std::cmp::Ordering::Equal => {
            if quotient.is_even() {
                quotient
            } else {
                quotient + BigInt::one()
            }
        }
        std::cmp::Ordering::Less => quotient,
    }
}

pub(super) fn real_at(
    value: &BigRational,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal> {
    Ok(HighPrecisionReal::from_rational(value, precision)?)
}

pub(super) fn halve(value: &HighPrecisionReal) -> Result<HighPrecisionReal> {
    let two = HighPrecisionReal::from_integer(&BigInt::from(2), value.precision())?;
    Ok(value.checked_div(&two)?)
}

pub(super) fn halve_rational(value: &BigRational) -> BigRational {
    value * BigRational::new(BigInt::from(1), BigInt::from(2))
}

fn exact_sqrt(value: &BigInt) -> Option<BigInt> {
    if value.is_negative() {
        return None;
    }
    let root = value.sqrt();
    if &root * &root == *value {
        Some(root)
    } else {
        None
    }
}

/// Exact rational square root when it exists, otherwise a rounded one.
pub(super) fn decimal_sqrt(value: &BigRational, precision: BinaryPrecision) -> Result<BigRational> {
    if !value.is_negative()
        && let (Some(numerator), Some(denominator)) =
            (exact_sqrt(value.numer()), exact_sqrt(value.denom()))
    {
        return Ok(BigRational::new(numerator, denominator));
    }
    Ok(real_at(value, precision)?.sqrt()?.to_rational())
}

pub(super) fn decimal_pi(precision: BinaryPrecision) -> Result<HighPrecisionReal> {
    Ok(HighPrecisionReal::pi(precision)?)
}

pub(super) fn decimal_ln(value: &BigRational, precision: BinaryPrecision) -> Result<BigRational> {
    Ok(real_at(value, precision)?.ln()?.to_rational())
}

pub(super) fn decimal_exp(value: &BigRational, precision: BinaryPrecision) -> Result<BigRational> {
    Ok(real_at(value, precision)?.exp()?.to_rational())
}

pub(super) fn decimal_sin(value: &BigRational, precision: BinaryPrecision) -> Result<BigRational> {
    Ok(real_at(value, precision)?.sin()?.to_rational())
}

pub(super) fn decimal_cos(value: &BigRational, precision: BinaryPrecision) -> Result<BigRational> {
    Ok(real_at(value, precision)?.cos()?.to_rational())
}

pub(super) fn decimal_sinh(value: &BigRational, precision: BinaryPrecision) -> Result<BigRational> {
    let real = real_at(value, precision)?;
    let positive = real.exp()?;
    let negative = real.negated().exp()?;
    Ok(halve(&positive.checked_sub(&negative)?)?.to_rational())
}

pub(super) fn decimal_cosh(value: &BigRational, precision: BinaryPrecision) -> Result<BigRational> {
    let real = real_at(value, precision)?;
    let positive = real.exp()?;
    let negative = real.negated().exp()?;
    Ok(halve(&positive.checked_add(&negative)?)?.to_rational())
}

/// Two-argument arctangent on exact rationals in (-pi, pi].
pub(super) fn arctan2(
    y: &BigRational,
    x: &BigRational,
    precision: BinaryPrecision,
) -> Result<BigRational> {
    if x.is_zero() {
        let half_pi = halve(&decimal_pi(precision)?)?.to_rational();
        return Ok(if y.is_negative() { -half_pi } else { half_pi });
    }
    let ratio = y / x;
    let angle = real_at(&ratio, precision)?.atan()?.to_rational();
    if x.is_negative() {
        let pi = decimal_pi(precision)?.to_rational();
        return Ok(if y.is_negative() {
            angle - pi
        } else {
            angle + pi
        });
    }
    Ok(angle)
}

/// Real inverse hyperbolic cotangent on `(-inf, -1) U (1, +inf)`.
pub(super) fn arccoth(
    value: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal> {
    let one = HighPrecisionReal::one(precision);
    if value.abs().compare(&one)? != std::cmp::Ordering::Greater {
        return Err(NumericError::new(
            "ArcCoth input must satisfy |x| > 1".to_owned(),
        ));
    }
    Ok(one.checked_div(value)?.atanh()?)
}
