//! Explicit-precision finite binary real and complex values.
//!
//! A value stores an integer significand at a fixed binary scale. The integer
//! is arbitrary precision, while the caller selects the number of fractional
//! bits. This implementation reuses the existing num-bigint dependency rather
//! than introducing a floating-point backend.

use std::fmt;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

/// Minimum supported fractional precision in binary bits.
pub const MIN_BINARY_PRECISION_BITS: u32 = 2;
/// Maximum supported fractional precision in binary bits.
pub const MAX_BINARY_PRECISION_BITS: u32 = 4_096;
/// Maximum integer-magnitude bits retained by a finite value.
pub const MAX_NUMERIC_MAGNITUDE_BITS: u64 = 16_384;
/// Maximum bit length of either exact rational component accepted for input.
pub const MAX_NUMERIC_RATIONAL_BITS: u64 = 16_384;
/// Maximum absolute integer exponent accepted by numeric powers.
pub const MAX_NUMERIC_POWER_EXPONENT: u32 = 1_000_000;

/// Maximum number of terms used by an elementary-function series.
pub const MAX_NUMERIC_SERIES_ITERATIONS: usize = 20_000;
/// Maximum absolute argument accepted by sine and cosine, in radians.
pub const MAX_NUMERIC_TRIG_ARGUMENT: u32 = 1_000_000;

/// Errors from constructing and operating on high-precision values.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum HighPrecisionError {
    /// Precision is outside the documented range.
    #[error("binary precision {bits} is outside supported range {min}..={max}")]
    InvalidPrecision { bits: u32, min: u32, max: u32 },
    /// Operands have different explicitly selected precisions.
    #[error("precision mismatch: left has {left} bits, right has {right} bits")]
    PrecisionMismatch { left: u32, right: u32 },
    /// A NaN or infinity was supplied through the IEEE-754 adapter.
    #[error("non-finite IEEE-754 input is not representable")]
    NonFiniteInput,
    /// A finite result would exceed the documented magnitude limit.
    #[error("numeric magnitude exceeds the supported limit")]
    MagnitudeOverflow,
    /// A rational input exceeds the documented numerator/denominator limit.
    #[error("exact rational input exceeds the supported bit-size limit")]
    RationalTooLarge,
    /// A division denominator is zero.
    #[error("division by zero")]
    DivisionByZero,
    /// A square root was requested for a negative real value.
    #[error("real square root requires a nonnegative argument")]
    NegativeSquareRoot,
    /// A logarithm was requested for a nonpositive real value.
    #[error("real logarithm requires a positive argument")]
    NonPositiveLogarithm,
    /// A supported iterative method hit its explicit resource bound.
    #[error("numeric resource limit reached: {resource} (limit {limit})")]
    ResourceLimit {
        resource: &'static str,
        limit: usize,
    },
}

/// Caller-selected fractional precision for binary values.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct BinaryPrecision {
    bits: u32,
}

impl BinaryPrecision {
    /// Creates a precision between 2 and 4096 fractional bits.
    pub fn new(bits: u32) -> Result<Self, HighPrecisionError> {
        if !(MIN_BINARY_PRECISION_BITS..=MAX_BINARY_PRECISION_BITS).contains(&bits) {
            return Err(HighPrecisionError::InvalidPrecision {
                bits,
                min: MIN_BINARY_PRECISION_BITS,
                max: MAX_BINARY_PRECISION_BITS,
            });
        }
        Ok(Self { bits })
    }

    /// Returns the number of fractional binary bits.
    pub const fn bits(self) -> u32 {
        self.bits
    }
}

/// A finite fixed-point binary real with explicitly selected fractional bits.
///
/// The represented mathematical value is exactly significand divided by
/// 2 raised to precision. Conversion from rationals and multiplication or
/// division round to nearest, ties to even. Addition and subtraction are exact
/// at the stored scale. No NaN or infinity is represented.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HighPrecisionReal {
    significand: BigInt,
    precision: u32,
}

impl HighPrecisionReal {
    /// Converts an exact rational to the requested binary precision.
    pub fn from_rational(
        value: &BigRational,
        precision: BinaryPrecision,
    ) -> Result<Self, HighPrecisionError> {
        if value.denom().is_zero() {
            return Err(HighPrecisionError::DivisionByZero);
        }
        if value.numer().bits() > MAX_NUMERIC_RATIONAL_BITS
            || value.denom().bits() > MAX_NUMERIC_RATIONAL_BITS
        {
            return Err(HighPrecisionError::RationalTooLarge);
        }
        let scaled = value.numer() << precision.bits;
        let significand = round_quotient(scaled, value.denom().clone());
        Self::from_raw(significand, precision.bits)
    }

    /// Converts an exact integer without a floating-point intermediate.
    pub fn from_integer(
        value: &BigInt,
        precision: BinaryPrecision,
    ) -> Result<Self, HighPrecisionError> {
        if value.bits() > MAX_NUMERIC_MAGNITUDE_BITS {
            return Err(HighPrecisionError::MagnitudeOverflow);
        }
        Self::from_raw(value << precision.bits, precision.bits)
    }

    /// Converts a finite IEEE-754 binary64 input by recovering its exact binary
    /// rational, then rounding once to the requested precision.
    pub fn from_f64(value: f64, precision: BinaryPrecision) -> Result<Self, HighPrecisionError> {
        if !value.is_finite() {
            return Err(HighPrecisionError::NonFiniteInput);
        }
        let bits = value.to_bits();
        let negative = bits >> 63 != 0;
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1_u64 << 52) - 1);
        if exponent == 0 && fraction == 0 {
            return Ok(Self::zero(precision));
        }
        let (significand, binary_exponent) = if exponent == 0 {
            (fraction, -1_074)
        } else {
            ((1_u64 << 52) | fraction, exponent - 1_023 - 52)
        };
        let mut numerator = BigInt::from(significand);
        let denominator = if binary_exponent >= 0 {
            numerator <<= binary_exponent as u32;
            BigInt::one()
        } else {
            BigInt::one() << (-binary_exponent) as u32
        };
        if negative {
            numerator = -numerator;
        }
        Self::from_rational(&BigRational::new(numerator, denominator), precision)
    }

    pub fn pi(precision: BinaryPrecision) -> Result<Self, HighPrecisionError> {
        pi_at(precision.bits + GUARD_BITS)?.at_bits(precision.bits)
    }

    /// Returns an exact zero at the given precision.
    pub fn zero(precision: BinaryPrecision) -> Self {
        Self {
            significand: BigInt::zero(),
            precision: precision.bits,
        }
    }

    /// Returns an exact one at the given precision.
    pub fn one(precision: BinaryPrecision) -> Self {
        Self {
            significand: BigInt::one() << precision.bits,
            precision: precision.bits,
        }
    }

    /// Returns the value's precision.
    pub const fn precision(&self) -> BinaryPrecision {
        BinaryPrecision {
            bits: self.precision,
        }
    }

    /// Returns the exact rational value represented by this finite binary value.
    pub fn to_rational(&self) -> BigRational {
        BigRational::new(self.significand.clone(), BigInt::one() << self.precision)
    }

    /// Returns an approximate binary64 conversion when it fits in f64.
    pub fn to_f64(&self) -> Option<f64> {
        self.to_rational().to_f64()
    }

    /// Returns whether the represented value is exactly zero.
    pub fn is_zero(&self) -> bool {
        self.significand.is_zero()
    }

    /// Returns whether the represented value is strictly positive.
    pub fn is_positive(&self) -> bool {
        self.significand.is_positive()
    }

    /// Returns whether the represented value is strictly negative.
    pub fn is_negative(&self) -> bool {
        self.significand.is_negative()
    }

    /// Returns the exact sign comparison with another equal-precision value.
    pub fn compare(&self, other: &Self) -> Result<std::cmp::Ordering, HighPrecisionError> {
        self.ensure_same_precision(other)?;
        Ok(self.significand.cmp(&other.significand))
    }

    /// Changes the stored precision, using nearest/ties-to-even when reducing it.
    pub fn with_precision(&self, precision: BinaryPrecision) -> Result<Self, HighPrecisionError> {
        self.at_bits(precision.bits)
    }

    /// Adds values exactly at their common fixed-point scale.
    pub fn checked_add(&self, other: &Self) -> Result<Self, HighPrecisionError> {
        self.ensure_same_precision(other)?;
        Self::from_raw(&self.significand + &other.significand, self.precision)
    }

    /// Subtracts values exactly at their common fixed-point scale.
    pub fn checked_sub(&self, other: &Self) -> Result<Self, HighPrecisionError> {
        self.ensure_same_precision(other)?;
        Self::from_raw(&self.significand - &other.significand, self.precision)
    }

    /// Multiplies and rounds once to the common fixed-point scale.
    pub fn checked_mul(&self, other: &Self) -> Result<Self, HighPrecisionError> {
        self.ensure_same_precision(other)?;
        let scale = BigInt::one() << self.precision;
        let product = &self.significand * &other.significand;
        Self::from_raw(round_quotient(product, scale), self.precision)
    }

    /// Divides and rounds once to the common fixed-point scale.
    pub fn checked_div(&self, other: &Self) -> Result<Self, HighPrecisionError> {
        self.ensure_same_precision(other)?;
        if other.is_zero() {
            return Err(HighPrecisionError::DivisionByZero);
        }
        let scale = BigInt::one() << self.precision;
        let numerator = &self.significand * scale;
        Self::from_raw(
            round_quotient(numerator, other.significand.clone()),
            self.precision,
        )
    }

    /// Returns the additive inverse without changing precision.
    pub fn negated(&self) -> Self {
        Self {
            significand: -&self.significand,
            precision: self.precision,
        }
    }

    /// Returns the absolute value.
    pub fn abs(&self) -> Self {
        Self {
            significand: self.significand.abs(),
            precision: self.precision,
        }
    }

    /// Raises to a signed exact integer exponent by repeated squaring.
    pub fn checked_pow(&self, exponent: &BigInt) -> Result<Self, HighPrecisionError> {
        let limit = BigInt::from(MAX_NUMERIC_POWER_EXPONENT);
        if exponent.abs() > limit {
            return Err(HighPrecisionError::ResourceLimit {
                resource: "integer exponent",
                limit: MAX_NUMERIC_POWER_EXPONENT as usize,
            });
        }
        if exponent.is_zero() {
            return Ok(Self::one(self.precision()));
        }
        let mut count = exponent
            .abs()
            .to_u32()
            .ok_or(HighPrecisionError::ResourceLimit {
                resource: "integer exponent",
                limit: MAX_NUMERIC_POWER_EXPONENT as usize,
            })?;
        let mut base = if exponent.is_negative() {
            Self::one(self.precision()).checked_div(self)?
        } else {
            self.clone()
        };
        let mut result = Self::one(self.precision());
        while count != 0 {
            if count & 1 == 1 {
                result = result.checked_mul(&base)?;
            }
            count >>= 1;
            if count != 0 {
                base = base.checked_mul(&base)?;
            }
        }
        Ok(result)
    }

    /// Computes the nonnegative real square root using integer square root and
    /// nearest/ties-to-even rounding at the stored precision.
    pub fn sqrt(&self) -> Result<Self, HighPrecisionError> {
        if self.is_negative() {
            return Err(HighPrecisionError::NegativeSquareRoot);
        }
        let radicand = self
            .significand
            .to_biguint()
            .expect("nonnegative significand converts to BigUint")
            << self.precision;
        let rounded = rounded_integer_sqrt(radicand);
        Self::from_raw(BigInt::from(rounded), self.precision)
    }

    fn ensure_same_precision(&self, other: &Self) -> Result<(), HighPrecisionError> {
        if self.precision != other.precision {
            return Err(HighPrecisionError::PrecisionMismatch {
                left: self.precision,
                right: other.precision,
            });
        }
        Ok(())
    }

    fn checked_mul_integer(&self, integer: &BigInt) -> Result<Self, HighPrecisionError> {
        Self::from_raw(&self.significand * integer, self.precision)
    }

    fn checked_div_integer(&self, integer: u32) -> Result<Self, HighPrecisionError> {
        Self::from_raw(
            round_quotient(self.significand.clone(), BigInt::from(integer)),
            self.precision,
        )
    }

    fn at_bits(&self, precision: u32) -> Result<Self, HighPrecisionError> {
        if precision >= self.precision {
            Self::from_raw(&self.significand << (precision - self.precision), precision)
        } else {
            let denominator = BigInt::one() << (self.precision - precision);
            Self::from_raw(
                round_quotient(self.significand.clone(), denominator),
                precision,
            )
        }
    }

    fn one_at(precision: u32) -> Self {
        Self {
            significand: BigInt::one() << precision,
            precision,
        }
    }

    fn from_raw(significand: BigInt, precision: u32) -> Result<Self, HighPrecisionError> {
        if significand.bits() > u64::from(precision) + MAX_NUMERIC_MAGNITUDE_BITS {
            return Err(HighPrecisionError::MagnitudeOverflow);
        }
        Ok(Self {
            significand,
            precision,
        })
    }
}

impl HighPrecisionReal {
    /// Computes the real exponential by ln(2) range reduction and a Taylor
    /// series, evaluating with 32 guard bits before final rounding.
    pub fn exp(&self) -> Result<Self, HighPrecisionError> {
        let working_bits = self.precision + GUARD_BITS;
        let x = self.at_bits(working_bits)?;
        let ln_two = ln_two_at(working_bits)?;
        let k = round_quotient(x.significand.clone(), ln_two.significand.clone());
        let max_exponent = BigInt::from(MAX_NUMERIC_MAGNITUDE_BITS);
        if k > max_exponent {
            return Err(HighPrecisionError::MagnitudeOverflow);
        }
        let underflow_cutoff = -BigInt::from(self.precision + 2);
        if k <= underflow_cutoff {
            return Ok(Self::zero(self.precision()));
        }
        let exponent = k.to_i64().ok_or(HighPrecisionError::MagnitudeOverflow)?;
        let remainder = x.checked_sub(&ln_two.checked_mul_integer(&k)?)?;
        let mut sum = Self::one_at(working_bits);
        let mut term = sum.clone();
        for index in 1..=MAX_NUMERIC_SERIES_ITERATIONS {
            term = term
                .checked_mul(&remainder)?
                .checked_div_integer(index as u32)?;
            sum = sum.checked_add(&term)?;
            if term.is_zero() {
                break;
            }
            if index == MAX_NUMERIC_SERIES_ITERATIONS {
                return Err(HighPrecisionError::ResourceLimit {
                    resource: "exponential series iterations",
                    limit: MAX_NUMERIC_SERIES_ITERATIONS,
                });
            }
        }
        let scaled = if exponent >= 0 {
            Self::from_raw(sum.significand << exponent as u32, working_bits)?
        } else {
            let denominator = BigInt::one() << (-exponent) as u32;
            Self::from_raw(round_quotient(sum.significand, denominator), working_bits)?
        };
        scaled.at_bits(self.precision)
    }

    /// Computes the natural logarithm for positive real inputs using binary
    /// exponent normalization and the atanh series, with 32 guard bits.
    pub fn ln(&self) -> Result<Self, HighPrecisionError> {
        if !self.is_positive() {
            return Err(HighPrecisionError::NonPositiveLogarithm);
        }
        let working_bits = self.precision + GUARD_BITS;
        let x = self.at_bits(working_bits)?;
        let exponent = i64::try_from(x.significand.bits())
            .map_err(|_| HighPrecisionError::MagnitudeOverflow)?
            - 1
            - i64::from(working_bits);
        let normalized_significand = if exponent >= 0 {
            round_quotient(x.significand.clone(), BigInt::one() << exponent as u32)
        } else {
            x.significand << (-exponent) as u32
        };
        let normalized = Self::from_raw(normalized_significand, working_bits)?;
        let one = Self::one_at(working_bits);
        let z = normalized
            .checked_sub(&one)?
            .checked_div(&normalized.checked_add(&one)?)?;
        let log_normalized = atanh_log_series(&z)?;
        let ln_two = ln_two_at(working_bits)?;
        let exponent_part = ln_two.checked_mul_integer(&BigInt::from(exponent))?;
        log_normalized
            .checked_add(&exponent_part)?
            .at_bits(self.precision)
    }

    /// Computes the real sine for arguments with absolute value at most one
    /// million radians. Range reduction uses a Machin-series pi approximation.
    pub fn sin(&self) -> Result<Self, HighPrecisionError> {
        self.sin_cos().map(|(sin, _)| sin)
    }

    /// Computes the real cosine for arguments with absolute value at most one
    /// million radians. Range reduction uses a Machin-series pi approximation.
    pub fn cos(&self) -> Result<Self, HighPrecisionError> {
        self.sin_cos().map(|(_, cos)| cos)
    }

    fn sin_cos(&self) -> Result<(Self, Self), HighPrecisionError> {
        let working_bits = self.precision + GUARD_BITS;
        let x = self.at_bits(working_bits)?;
        let max_argument = BigInt::from(MAX_NUMERIC_TRIG_ARGUMENT) << working_bits;
        if x.significand.abs() > max_argument {
            return Err(HighPrecisionError::ResourceLimit {
                resource: "trigonometric argument magnitude",
                limit: MAX_NUMERIC_TRIG_ARGUMENT as usize,
            });
        }
        let pi = pi_at(working_bits)?;
        let half_pi = pi.checked_div_integer(2)?;
        let quadrant = round_quotient(x.significand.clone(), half_pi.significand.clone());
        let reduced = x.checked_sub(&half_pi.checked_mul_integer(&quadrant)?)?;
        let (sin_reduced, cos_reduced) = sin_cos_series(&reduced)?;
        let quadrant_mod = ((&quadrant % BigInt::from(4)).to_i32().unwrap_or(0) + 4) % 4;
        let (sin, cos) = match quadrant_mod {
            0 => (sin_reduced, cos_reduced),
            1 => (cos_reduced, sin_reduced.negated()),
            2 => (sin_reduced.negated(), cos_reduced.negated()),
            _ => (cos_reduced.negated(), sin_reduced),
        };
        Ok((sin.at_bits(self.precision)?, cos.at_bits(self.precision)?))
    }
}

impl fmt::Display for HighPrecisionReal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.to_rational().fmt(formatter)
    }
}

/// A complex value whose real and imaginary components share a precision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HighPrecisionComplex {
    real: HighPrecisionReal,
    imaginary: HighPrecisionReal,
}

impl HighPrecisionComplex {
    /// Builds a complex value from equal-precision real components.
    pub fn new(
        real: HighPrecisionReal,
        imaginary: HighPrecisionReal,
    ) -> Result<Self, HighPrecisionError> {
        real.ensure_same_precision(&imaginary)?;
        Ok(Self { real, imaginary })
    }

    /// Builds a real-valued complex number with zero imaginary component.
    pub fn from_real(real: HighPrecisionReal) -> Self {
        let imaginary = HighPrecisionReal::zero(real.precision());
        Self { real, imaginary }
    }

    /// Returns complex zero at the given precision.
    pub fn zero(precision: BinaryPrecision) -> Self {
        Self::from_real(HighPrecisionReal::zero(precision))
    }

    /// Returns complex one at the given precision.
    pub fn one(precision: BinaryPrecision) -> Self {
        Self::from_real(HighPrecisionReal::one(precision))
    }

    /// Returns the real component.
    pub const fn real(&self) -> &HighPrecisionReal {
        &self.real
    }

    /// Returns the imaginary component.
    pub const fn imaginary(&self) -> &HighPrecisionReal {
        &self.imaginary
    }

    /// Returns this value's common precision.
    pub const fn precision(&self) -> BinaryPrecision {
        self.real.precision()
    }

    /// Returns whether both components are exactly zero.
    pub fn is_zero(&self) -> bool {
        self.real.is_zero() && self.imaginary.is_zero()
    }

    /// Adds equal-precision complex values componentwise.
    pub fn checked_add(&self, other: &Self) -> Result<Self, HighPrecisionError> {
        Self::new(
            self.real.checked_add(&other.real)?,
            self.imaginary.checked_add(&other.imaginary)?,
        )
    }

    /// Subtracts equal-precision complex values componentwise.
    pub fn checked_sub(&self, other: &Self) -> Result<Self, HighPrecisionError> {
        Self::new(
            self.real.checked_sub(&other.real)?,
            self.imaginary.checked_sub(&other.imaginary)?,
        )
    }

    /// Multiplies equal-precision complex values, rounding each real operation.
    pub fn checked_mul(&self, other: &Self) -> Result<Self, HighPrecisionError> {
        let real = self
            .real
            .checked_mul(&other.real)?
            .checked_sub(&self.imaginary.checked_mul(&other.imaginary)?)?;
        let imaginary = self
            .real
            .checked_mul(&other.imaginary)?
            .checked_add(&self.imaginary.checked_mul(&other.real)?)?;
        Self::new(real, imaginary)
    }

    /// Divides equal-precision complex values; a zero complex denominator is an error.
    pub fn checked_div(&self, other: &Self) -> Result<Self, HighPrecisionError> {
        let denominator = other
            .real
            .checked_mul(&other.real)?
            .checked_add(&other.imaginary.checked_mul(&other.imaginary)?)?;
        if denominator.is_zero() {
            return Err(HighPrecisionError::DivisionByZero);
        }
        let real = self
            .real
            .checked_mul(&other.real)?
            .checked_add(&self.imaginary.checked_mul(&other.imaginary)?)?
            .checked_div(&denominator)?;
        let imaginary = self
            .imaginary
            .checked_mul(&other.real)?
            .checked_sub(&self.real.checked_mul(&other.imaginary)?)?
            .checked_div(&denominator)?;
        Self::new(real, imaginary)
    }

    /// Raises to a signed exact integer exponent by repeated squaring.
    pub fn checked_pow(&self, exponent: &BigInt) -> Result<Self, HighPrecisionError> {
        let limit = BigInt::from(MAX_NUMERIC_POWER_EXPONENT);
        if exponent.abs() > limit {
            return Err(HighPrecisionError::ResourceLimit {
                resource: "integer exponent",
                limit: MAX_NUMERIC_POWER_EXPONENT as usize,
            });
        }
        if exponent.is_zero() {
            return Ok(Self::one(self.precision()));
        }
        let mut count = exponent
            .abs()
            .to_u32()
            .ok_or(HighPrecisionError::ResourceLimit {
                resource: "integer exponent",
                limit: MAX_NUMERIC_POWER_EXPONENT as usize,
            })?;
        let mut base = if exponent.is_negative() {
            Self::one(self.precision()).checked_div(self)?
        } else {
            self.clone()
        };
        let mut result = Self::one(self.precision());
        while count != 0 {
            if count & 1 == 1 {
                result = result.checked_mul(&base)?;
            }
            count >>= 1;
            if count != 0 {
                base = base.checked_mul(&base)?;
            }
        }
        Ok(result)
    }
}

impl fmt::Display for HighPrecisionComplex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} + {}i", self.real, self.imaginary)
    }
}

const GUARD_BITS: u32 = 32;

fn round_quotient(numerator: BigInt, denominator: BigInt) -> BigInt {
    debug_assert!(!denominator.is_zero());
    let negative = numerator.sign() != denominator.sign();
    let absolute_numerator = numerator.abs();
    let absolute_denominator = denominator.abs();
    let mut quotient = &absolute_numerator / &absolute_denominator;
    let remainder = &absolute_numerator % &absolute_denominator;
    let doubled_remainder = remainder << 1_usize;
    let halfway = doubled_remainder.cmp(&absolute_denominator);
    let quotient_is_odd = (&quotient & BigInt::one()) == BigInt::one();
    if halfway == std::cmp::Ordering::Greater
        || (halfway == std::cmp::Ordering::Equal && quotient_is_odd)
    {
        quotient += 1;
    }
    if negative { -quotient } else { quotient }
}

fn rounded_integer_sqrt(value: BigUint) -> BigUint {
    let mut floor = integer_sqrt(&value);
    let lower_error = &value - &floor * &floor;
    let next = &floor + BigUint::one();
    let upper_error = &next * &next - &value;
    if upper_error < lower_error
        || (upper_error == lower_error && (&floor & BigUint::one()) == BigUint::one())
    {
        floor = next;
    }
    floor
}

fn integer_sqrt(value: &BigUint) -> BigUint {
    if value.is_zero() {
        return BigUint::zero();
    }
    let shift = value.bits().div_ceil(2) as usize;
    let mut estimate = BigUint::one() << shift;
    loop {
        let next = (&estimate + value / &estimate) >> 1_usize;
        if next >= estimate {
            return estimate;
        }
        estimate = next;
    }
}

fn ln_two_at(precision: u32) -> Result<HighPrecisionReal, HighPrecisionError> {
    let one = HighPrecisionReal::one_at(precision);
    let three = HighPrecisionReal::from_raw(BigInt::from(3) << precision, precision)?;
    let z = one.checked_div(&three)?;
    atanh_log_series(&z)
}

fn atanh_log_series(z: &HighPrecisionReal) -> Result<HighPrecisionReal, HighPrecisionError> {
    let z_squared = z.checked_mul(z)?;
    let mut term = z.clone();
    let mut sum = HighPrecisionReal::zero(z.precision());
    for index in 0..MAX_NUMERIC_SERIES_ITERATIONS {
        let denominator = (index as u32)
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or(HighPrecisionError::ResourceLimit {
                resource: "logarithm series iterations",
                limit: MAX_NUMERIC_SERIES_ITERATIONS,
            })?;
        let addend = term.checked_div_integer(denominator)?;
        sum = sum.checked_add(&addend)?;
        term = term.checked_mul(&z_squared)?;
        if term.is_zero() {
            return sum.checked_mul_integer(&BigInt::from(2));
        }
    }
    Err(HighPrecisionError::ResourceLimit {
        resource: "logarithm series iterations",
        limit: MAX_NUMERIC_SERIES_ITERATIONS,
    })
}

fn atan_reciprocal(value: u32, precision: u32) -> Result<HighPrecisionReal, HighPrecisionError> {
    let one = HighPrecisionReal::one_at(precision);
    let divisor = HighPrecisionReal::from_raw(BigInt::from(value) << precision, precision)?;
    let reciprocal = one.checked_div(&divisor)?;
    let reciprocal_squared = reciprocal.checked_mul(&reciprocal)?;
    let mut term = reciprocal.clone();
    let mut sum = HighPrecisionReal::zero(one.precision());
    for index in 0..MAX_NUMERIC_SERIES_ITERATIONS {
        let denominator = (index as u32)
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or(HighPrecisionError::ResourceLimit {
                resource: "pi series iterations",
                limit: MAX_NUMERIC_SERIES_ITERATIONS,
            })?;
        let addend = term.checked_div_integer(denominator)?;
        sum = if index % 2 == 0 {
            sum.checked_add(&addend)?
        } else {
            sum.checked_sub(&addend)?
        };
        term = term.checked_mul(&reciprocal_squared)?;
        if term.is_zero() {
            return Ok(sum);
        }
    }
    Err(HighPrecisionError::ResourceLimit {
        resource: "pi series iterations",
        limit: MAX_NUMERIC_SERIES_ITERATIONS,
    })
}

fn pi_at(precision: u32) -> Result<HighPrecisionReal, HighPrecisionError> {
    let five = atan_reciprocal(5, precision)?.checked_mul_integer(&BigInt::from(16))?;
    let two_hundred_thirty_nine =
        atan_reciprocal(239, precision)?.checked_mul_integer(&BigInt::from(4))?;
    five.checked_sub(&two_hundred_thirty_nine)
}

fn sin_cos_series(
    argument: &HighPrecisionReal,
) -> Result<(HighPrecisionReal, HighPrecisionReal), HighPrecisionError> {
    let square = argument.checked_mul(argument)?;
    let mut sine_sum = argument.clone();
    let mut sine_term = argument.clone();
    let mut cosine_sum = HighPrecisionReal::one(argument.precision());
    let mut cosine_term = cosine_sum.clone();
    for index in 1..=MAX_NUMERIC_SERIES_ITERATIONS {
        let n = index as u32;
        let sin_denominator = BigInt::from(2 * n) * BigInt::from(2 * n + 1);
        sine_term = sine_term
            .checked_mul(&square)?
            .checked_div(&HighPrecisionReal::from_raw(
                sin_denominator << argument.precision,
                argument.precision,
            )?)?
            .negated();
        sine_sum = sine_sum.checked_add(&sine_term)?;
        let cos_denominator = BigInt::from(2 * n - 1) * BigInt::from(2 * n);
        cosine_term = cosine_term
            .checked_mul(&square)?
            .checked_div(&HighPrecisionReal::from_raw(
                cos_denominator << argument.precision,
                argument.precision,
            )?)?
            .negated();
        cosine_sum = cosine_sum.checked_add(&cosine_term)?;
        if sine_term.is_zero() && cosine_term.is_zero() {
            return Ok((sine_sum, cosine_sum));
        }
        if index == MAX_NUMERIC_SERIES_ITERATIONS {
            return Err(HighPrecisionError::ResourceLimit {
                resource: "trigonometric series iterations",
                limit: MAX_NUMERIC_SERIES_ITERATIONS,
            });
        }
    }
    unreachable!("bounded trigonometric series loop returns or errors")
}

#[cfg(test)]
mod tests {
    use super::{
        BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
        MAX_BINARY_PRECISION_BITS, MAX_NUMERIC_MAGNITUDE_BITS,
    };
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Signed};

    fn precision(bits: u32) -> BinaryPrecision {
        BinaryPrecision::new(bits).unwrap()
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn decimal_rational(decimal: &str) -> BigRational {
        let (whole, fraction) = decimal.split_once('.').unwrap();
        let denominator = BigInt::from(10).pow(fraction.len() as u32);
        let numerator = BigInt::parse_bytes(format!("{whole}{fraction}").as_bytes(), 10).unwrap();
        BigRational::new(numerator, denominator)
    }

    #[test]
    fn rational_conversion_and_arithmetic_preserve_binary_scale() {
        let p = precision(128);
        let third = HighPrecisionReal::from_rational(&rational(1, 3), p).unwrap();
        let half_ulp = BigRational::new(BigInt::one(), BigInt::one() << 129);
        assert!((third.to_rational() - rational(1, 3)).abs() <= half_ulp);
        assert_eq!(third.precision().bits(), 128);
        let sum = third.checked_add(&third).unwrap();
        assert_eq!(sum.to_rational(), third.to_rational() * BigInt::from(2));
        let three = HighPrecisionReal::from_integer(&BigInt::from(3), p).unwrap();
        let product_error =
            (third.checked_mul(&three).unwrap().to_rational() - BigRational::one()).abs();
        assert!(product_error < BigRational::new(BigInt::from(2), BigInt::one() << 128));
    }

    #[test]
    fn rational_conversion_uses_nearest_ties_even_and_underflows_to_zero() {
        let p = precision(2);
        let denominator = BigInt::from(8);
        for (numerator, expected) in [(1, 0), (3, 2), (5, 2), (7, 4)] {
            let value = HighPrecisionReal::from_rational(
                &BigRational::new(BigInt::from(numerator), denominator.clone()),
                p,
            )
            .unwrap();
            assert_eq!(value.significand, BigInt::from(expected));
        }
        let tiny = BigRational::new(BigInt::one(), BigInt::one() << 100);
        assert!(
            HighPrecisionReal::from_rational(&tiny, precision(32))
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn rejects_nonfinite_inputs_precision_mismatch_and_magnitude_overflow() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                HighPrecisionReal::from_f64(value, precision(64)),
                Err(HighPrecisionError::NonFiniteInput)
            );
        }
        assert_eq!(
            HighPrecisionReal::one(precision(32))
                .checked_add(&HighPrecisionReal::one(precision(64))),
            Err(HighPrecisionError::PrecisionMismatch {
                left: 32,
                right: 64
            })
        );
        let too_large = BigInt::one() << MAX_NUMERIC_MAGNITUDE_BITS as usize;
        assert_eq!(
            HighPrecisionReal::from_integer(&too_large, precision(32)),
            Err(HighPrecisionError::MagnitudeOverflow)
        );
        assert!(BinaryPrecision::new(MAX_BINARY_PRECISION_BITS + 1).is_err());
    }

    #[test]
    fn square_root_is_nonnegative_and_matches_exact_squares() {
        let p = precision(128);
        let four = HighPrecisionReal::from_integer(&BigInt::from(4), p).unwrap();
        assert_eq!(
            four.sqrt().unwrap(),
            HighPrecisionReal::from_integer(&BigInt::from(2), p).unwrap()
        );
        let minus_one = HighPrecisionReal::from_integer(&BigInt::from(-1), p).unwrap();
        assert_eq!(
            minus_one.sqrt(),
            Err(HighPrecisionError::NegativeSquareRoot)
        );
        assert_eq!(
            HighPrecisionReal::zero(p).ln(),
            Err(HighPrecisionError::NonPositiveLogarithm)
        );
    }

    #[test]
    fn exp_reports_overflow_and_finite_underflow() {
        let p = precision(64);
        let positive = HighPrecisionReal::from_integer(&BigInt::from(20_000), p).unwrap();
        assert_eq!(positive.exp(), Err(HighPrecisionError::MagnitudeOverflow));
        let negative = positive.negated();
        assert!(negative.exp().unwrap().is_zero());
    }

    #[test]
    fn elementary_functions_match_high_precision_reference_values() {
        let p = precision(192);
        let one = HighPrecisionReal::one(p);
        let sqrt_two = HighPrecisionReal::from_integer(&BigInt::from(2), p)
            .unwrap()
            .sqrt()
            .unwrap();
        let exp_one = one.exp().unwrap();
        let ln_two = HighPrecisionReal::from_integer(&BigInt::from(2), p)
            .unwrap()
            .ln()
            .unwrap();
        let sin_one = one.sin().unwrap();
        let references = [
            (
                &sqrt_two,
                "1.41421356237309504880168872420969807856967187537694",
            ),
            (
                &exp_one,
                "2.71828182845904523536028747135266249775724709369995",
            ),
            (
                &ln_two,
                "0.69314718055994530941723212145817656807550013436026",
            ),
            (
                &sin_one,
                "0.84147098480789650665250232163029899962256306079837",
            ),
        ];
        for (value, decimal) in references {
            let error = (value.to_rational() - decimal_rational(decimal)).abs();
            assert!(
                error < BigRational::new(BigInt::one(), BigInt::from(10).pow(45)),
                "{value} differs from {decimal} by {error}"
            );
        }
        let sin_squared = one.sin().unwrap().checked_mul(&one.sin().unwrap()).unwrap();
        let cos_squared = one.cos().unwrap().checked_mul(&one.cos().unwrap()).unwrap();
        let identity_error = (sin_squared.checked_add(&cos_squared).unwrap().to_rational()
            - BigRational::one())
        .abs();
        assert!(identity_error < BigRational::new(BigInt::one(), BigInt::one() << 180));
    }

    #[test]
    fn increasing_precision_improves_sqrt_two_error() {
        let reference = decimal_rational("1.41421356237309504880168872420969807856967187537694");
        let errors = [32, 64, 128].map(|bits| {
            let value = HighPrecisionReal::from_integer(&BigInt::from(2), precision(bits))
                .unwrap()
                .sqrt()
                .unwrap()
                .to_rational();
            (value - &reference).abs()
        });
        assert!(errors[1] < errors[0]);
        assert!(errors[2] < errors[1]);
    }

    #[test]
    fn complex_arithmetic_has_exact_integer_cases_and_rounded_rationals() {
        let p = precision(128);
        let integer = |value| HighPrecisionReal::from_integer(&BigInt::from(value), p).unwrap();
        let left = HighPrecisionComplex::new(integer(1), integer(2)).unwrap();
        let right = HighPrecisionComplex::new(integer(3), integer(-1)).unwrap();
        let product = left.checked_mul(&right).unwrap();
        assert_eq!(product.real(), &integer(5));
        assert_eq!(product.imaginary(), &integer(5));
        let quotient = left.checked_div(&right).unwrap();
        let half_ulp = BigRational::new(BigInt::one(), BigInt::one() << 129);
        assert!((quotient.real().to_rational() - rational(1, 10)).abs() <= half_ulp);
        let imaginary_error = (quotient.imaginary().to_rational() - rational(7, 10)).abs();
        assert!(imaginary_error <= half_ulp);
        assert_eq!(
            left.checked_div(&HighPrecisionComplex::zero(p)),
            Err(HighPrecisionError::DivisionByZero)
        );
    }
}
