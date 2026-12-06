//! Decimal rounding and high-precision real arithmetic for evaluation.

use std::fmt;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{BinaryPrecision, ExprError, HighPrecisionError, HighPrecisionReal};

/// Failure while evaluating a symbolic expression numerically.
#[derive(Debug)]
pub(crate) struct NumericError(String);

impl NumericError {
    pub(super) fn new(message: String) -> Self {
        Self(message)
    }

    pub(crate) fn message(self) -> String {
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

pub(crate) fn round_decimal(value: &BigRational, digits: usize) -> BigRational {
    if value.is_zero() {
        return BigRational::zero();
    }
    let scale = BigInt::from(10).pow(u32::try_from(digits).unwrap_or(0));
    let scaled = value * BigRational::from_integer(scale.clone());
    BigRational::new(round_half_even(scaled.numer(), scaled.denom()), scale)
}

fn round_half_even(numerator: &BigInt, denominator: &BigInt) -> BigInt {
    let (quotient, remainder) = numerator.div_rem(denominator);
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

fn scale_integer(value: &HighPrecisionReal, factor: i64) -> Result<HighPrecisionReal> {
    let factor = HighPrecisionReal::from_integer(&BigInt::from(factor), value.precision())?;
    Ok(value.checked_mul(&factor)?)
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
    let fifth = BigRational::new(BigInt::one(), BigInt::from(5));
    let tiny = BigRational::new(BigInt::one(), BigInt::from(239));
    let first = arctan_series(&fifth, precision)?;
    let second = arctan_series(&tiny, precision)?;
    Ok(scale_integer(&first, 16)?.checked_sub(&scale_integer(&second, 4)?)?)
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

/// Arctangent with argument reduction and a fast Taylor tail.
pub(crate) fn arctan(
    value: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal> {
    let one = HighPrecisionReal::one(precision);
    if value.abs().compare(&one)? == std::cmp::Ordering::Greater {
        let half_pi = halve(&decimal_pi(precision)?)?;
        let inverse = one.checked_div(value)?;
        let inner = arctan(&inverse, precision)?;
        return Ok(if value.is_negative() {
            half_pi.negated().checked_sub(&inner)?
        } else {
            half_pi.checked_sub(&inner)?
        });
    }
    let (series, doublings) = reduce_arctan(value, precision)?;
    if doublings == 0 {
        return Ok(series);
    }
    scale_integer(&series, 1i64 << doublings.min(40))
}

fn reduce_arctan(
    value: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<(HighPrecisionReal, u32)> {
    let one = HighPrecisionReal::one(precision);
    let threshold = HighPrecisionReal::from_rational(
        &BigRational::new(BigInt::one(), BigInt::from(16)),
        precision,
    )?;
    let mut current = value.clone();
    let mut doublings = 0;
    while current.abs().compare(&threshold)? == std::cmp::Ordering::Greater {
        let squared = current.checked_mul(&current)?;
        let root = one.checked_add(&squared)?.sqrt()?;
        let denominator = one.checked_add(&root)?;
        current = current.checked_div(&denominator)?;
        doublings += 1;
        if doublings > 64 {
            return Err(NumericError(
                "arctangent argument reduction did not converge".to_owned(),
            ));
        }
    }
    Ok((arctan_real_series(&current, precision)?, doublings))
}

fn arctan_real_series(
    value: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal> {
    let squared = value.checked_mul(value)?;
    let mut term = value.clone();
    let mut total = value.clone();
    let epsilon = BigRational::new(BigInt::one(), BigInt::one() << (precision.bits() + 16));
    let mut denominator = 3i64;
    loop {
        term = term.checked_mul(&squared)?.negated();
        let divisor = HighPrecisionReal::from_integer(&BigInt::from(denominator), precision)?;
        let scaled = term.checked_div(&divisor)?;
        total = total.checked_add(&scaled)?;
        if scaled.to_rational().abs() < epsilon {
            break;
        }
        denominator += 2;
    }
    Ok(total)
}

fn arctan_series(value: &BigRational, precision: BinaryPrecision) -> Result<HighPrecisionReal> {
    arctan_real_series(&real_at(value, precision)?, precision)
}

/// Two-argument arctangent on exact rationals in (-pi, pi].
pub(crate) fn arctan2(
    y: &BigRational,
    x: &BigRational,
    precision: BinaryPrecision,
) -> Result<BigRational> {
    if x.is_zero() {
        let half_pi = halve(&decimal_pi(precision)?)?.to_rational();
        return Ok(if y.is_negative() { -half_pi } else { half_pi });
    }
    let ratio = y / x;
    let angle = arctan(&real_at(&ratio, precision)?, precision)?.to_rational();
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

/// Inverse hyperbolic sine without cancellation for negative inputs.
pub(crate) fn arcsinh(
    value: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal> {
    let one = HighPrecisionReal::one(precision);
    let abs_value = value.abs();
    let root = abs_value
        .checked_mul(&abs_value)?
        .checked_add(&one)?
        .sqrt()?;
    let magnitude = abs_value.checked_add(&root)?.ln()?;
    Ok(if value.is_negative() {
        magnitude.negated()
    } else {
        magnitude
    })
}

/// Real inverse hyperbolic cosine on `[1, +inf)`.
pub(crate) fn arccosh(
    value: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal> {
    let one = HighPrecisionReal::one(precision);
    if value.compare(&one)? == std::cmp::Ordering::Less {
        return Err(NumericError::new(
            "ArcCosh input must satisfy x >= 1".to_owned(),
        ));
    }
    let root = value
        .checked_sub(&one)?
        .checked_mul(&value.checked_add(&one)?)?
        .sqrt()?;
    Ok(value.checked_add(&root)?.ln()?)
}

/// Real inverse hyperbolic tangent on `(-1, 1)`.
pub(crate) fn arctanh(
    value: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal> {
    let one = HighPrecisionReal::one(precision);
    let plus = one.checked_add(value)?;
    let minus = one.checked_sub(value)?;
    if !plus.is_positive() || !minus.is_positive() {
        return Err(NumericError::new(
            "ArcTanh input must lie in (-1, 1)".to_owned(),
        ));
    }
    halve(&plus.checked_div(&minus)?.ln()?)
}

/// Real inverse hyperbolic cotangent on `(-inf, -1) U (1, +inf)`.
pub(crate) fn arccoth(
    value: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal> {
    let one = HighPrecisionReal::one(precision);
    if value.abs().compare(&one)? != std::cmp::Ordering::Greater {
        return Err(NumericError::new(
            "ArcCoth input must satisfy |x| > 1".to_owned(),
        ));
    }
    arctanh(&one.checked_div(value)?, precision)
}
