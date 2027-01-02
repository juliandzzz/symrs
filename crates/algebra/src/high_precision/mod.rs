//! Explicit-precision finite binary real and complex values.
//!
//! A value stores an integer significand at a fixed binary scale. The integer
//! is arbitrary precision, while the caller selects the number of fractional
//! bits. This implementation reuses the existing num-bigint dependency rather
//! than introducing a floating-point backend.

pub(crate) mod bernoulli;
pub mod binary64;
mod gamma;
mod inverse;

pub(crate) use bernoulli::scaled_bernoulli;

use std::fmt;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

/// Minimum supported fractional precision in binary bits.
pub const MIN_BINARY_PRECISION_BITS: u32 = 2;
/// Allocation guard: at most 2 MiB of fractional limbs per significand.
pub const MAX_BINARY_PRECISION_BITS: u32 = 1 << 24;
/// Default stopping point for automatic refinement, not a limit on explicit requests.
pub const DEFAULT_ADAPTIVE_PRECISION_BITS: u32 = 4_096;
/// Maximum integer-magnitude bits retained by a finite value.
pub const MAX_NUMERIC_MAGNITUDE_BITS: u64 = 16_384;
/// Bit budget per exact rational component before allowing for the working grid.
pub const MAX_NUMERIC_RATIONAL_BITS: u64 = 16_384;
/// Maximum absolute integer exponent accepted by numeric powers.
pub const MAX_NUMERIC_POWER_EXPONENT: u32 = 1_000_000;

/// Default series budget. Fixed-point recurrences extend it with the requested precision.
pub const MAX_NUMERIC_SERIES_ITERATIONS: usize = 20_000;
/// Maximum absolute argument accepted by sine and cosine, in radians.
pub const MAX_NUMERIC_TRIG_ARGUMENT: u32 = 1_000_000;

/// Errors from constructing and operating on high-precision values.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum HighPrecisionError {
    /// Evaluation was interrupted by a cancellation request or deadline.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// An argument falls outside the real domain of a function.
    #[error("{0}")]
    Domain(&'static str),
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
    /// Creates a precision in `MIN_BINARY_PRECISION_BITS..=MAX_BINARY_PRECISION_BITS`.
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

    /// Double the precision for an automatic retry, stopping at the default budget.
    /// An explicit precision already at or above the budget is never reduced.
    #[must_use]
    pub fn next_adaptive(self) -> Option<Self> {
        (self.bits < DEFAULT_ADAPTIVE_PRECISION_BITS).then(|| Self {
            bits: (2 * self.bits).min(DEFAULT_ADAPTIVE_PRECISION_BITS),
        })
    }

    pub(crate) fn supports_rational(self, value: &BigRational) -> bool {
        let n = value.numer().bits();
        let d = value.denom().bits();
        // A midpoint between adjacent grid points can have denominator 2^(p+1).
        // Charge fractional bits to the grid, not to the integer magnitude budget.
        n.max(d) <= MAX_NUMERIC_RATIONAL_BITS
            || (d <= u64::from(self.bits) + 2 && n < MAX_NUMERIC_MAGNITUDE_BITS + d)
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
    /// Restores `significand / 2^precision` exactly, checking the integer magnitude.
    pub fn from_significand(
        significand: BigInt,
        precision: BinaryPrecision,
    ) -> Result<Self, HighPrecisionError> {
        Self::from_raw(significand, precision.bits)
    }

    /// The signed integer scaled by `2^precision`, for lossless fixed-point storage.
    pub fn significand(&self) -> &BigInt {
        &self.significand
    }

    /// Converts an exact rational to the requested binary precision.
    pub fn from_rational(
        value: &BigRational,
        precision: BinaryPrecision,
    ) -> Result<Self, HighPrecisionError> {
        if value.denom().is_zero() {
            return Err(HighPrecisionError::DivisionByZero);
        }
        if !precision.supports_rational(value) {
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
        let magnitude = BigInt::from(significand);
        let signed = if negative { -magnitude } else { magnitude };
        let shift = i64::from(binary_exponent) + i64::from(precision.bits);
        Self::from_significand(scale_pow_two(&signed, shift), precision)
    }

    pub fn pi(precision: BinaryPrecision) -> Result<Self, HighPrecisionError> {
        Self::pi_at(precision.bits + GUARD_BITS)?.at_bits(precision.bits)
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
        let product = &self.significand * &other.significand;
        Self::from_raw(
            round_shift(&product, u64::from(self.precision)),
            self.precision,
        )
    }

    /// Divides and rounds once to the common fixed-point scale.
    pub fn checked_div(&self, other: &Self) -> Result<Self, HighPrecisionError> {
        self.ensure_same_precision(other)?;
        if other.is_zero() {
            return Err(HighPrecisionError::DivisionByZero);
        }
        let numerator = &self.significand << self.precision;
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
        let count = exponent
            .abs()
            .to_u64()
            .ok_or(HighPrecisionError::MagnitudeOverflow)?;
        let base = if exponent.is_negative() {
            Self::one(self.precision()).checked_div(self)?
        } else {
            self.clone()
        };
        base.pow_unsigned(count)
    }

    fn pow_unsigned(mut self, mut count: u64) -> Result<Self, HighPrecisionError> {
        let mut result = Self::one(self.precision());
        while count != 0 {
            symrs_core::check_cancelled()?;
            if count & 1 == 1 {
                result = result.checked_mul(&self)?;
            }
            count >>= 1;
            if count != 0 {
                self = self.checked_mul(&self)?;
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
        let rounded = rounded_integer_sqrt(radicand)?;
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

    fn checked_div_integer(&self, integer: impl Into<BigInt>) -> Result<Self, HighPrecisionError> {
        Self::from_raw(
            round_quotient(self.significand.clone(), integer.into()),
            self.precision,
        )
    }

    fn at_bits(&self, precision: u32) -> Result<Self, HighPrecisionError> {
        let shift = i64::from(precision) - i64::from(self.precision);
        Self::from_raw(scale_pow_two(&self.significand, shift), precision)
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
        let Some((reduced, exponent)) = self.reduce_exponential()? else {
            return Ok(Self::zero(self.precision()));
        };
        reduced
            .exp_series()?
            .scale_binary(exponent)?
            .at_bits(self.precision)
    }

    /// Computes the natural logarithm for positive real inputs using binary
    /// exponent normalization and the atanh series, with 32 guard bits.
    pub fn ln(&self) -> Result<Self, HighPrecisionError> {
        if !self.is_positive() {
            return Err(HighPrecisionError::NonPositiveLogarithm);
        }
        let x = self.at_bits(self.precision + GUARD_BITS)?;
        let (mantissa, exponent) = x.normalize_binary()?;
        mantissa
            .ln_normalized()?
            .add_log_scale(&exponent.into())?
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
        let (reduced, quadrant) = self.reduce_quadrant()?;
        let (sine, cosine) = reduced.sin_cos_series()?;
        let (sine, cosine) = match quadrant {
            0 => (sine, cosine),
            1 => (cosine, sine.negated()),
            2 => (sine.negated(), cosine.negated()),
            _ => (cosine.negated(), sine),
        };
        Ok((
            sine.at_bits(self.precision)?,
            cosine.at_bits(self.precision)?,
        ))
    }

    fn reduce_exponential(&self) -> Result<Option<(Self, i64)>, HighPrecisionError> {
        let x = self.at_bits(self.precision + GUARD_BITS)?;
        let ln_two = Self::ln_two_at(x.precision)?;
        let k = round_quotient(x.significand.clone(), ln_two.significand.clone());
        if k > BigInt::from(MAX_NUMERIC_MAGNITUDE_BITS) {
            return Err(HighPrecisionError::MagnitudeOverflow);
        }
        if k <= -BigInt::from(self.precision + 2) {
            return Ok(None);
        }
        let exponent = k.to_i64().ok_or(HighPrecisionError::MagnitudeOverflow)?;
        let remainder = x.checked_sub(&ln_two.checked_mul_integer(&k)?)?;
        Ok(Some((remainder, exponent)))
    }

    // After range reduction |x| < 1. Once k >= 2, each factorial term
    // loses at least one bit per step until it vanishes on the working grid.
    fn series_limit(&self) -> usize {
        MAX_NUMERIC_SERIES_ITERATIONS.max(self.precision as usize + 2)
    }

    fn exp_series(&self) -> Result<Self, HighPrecisionError> {
        let mut sum = Self::one_at(self.precision);
        let mut term = sum.clone();
        let limit = self.series_limit();
        for index in 1..=limit {
            symrs_core::check_cancelled()?;
            let index = u32::try_from(index).map_err(|_| HighPrecisionError::MagnitudeOverflow)?;
            term = term.checked_mul(self)?.checked_div_integer(index)?;
            if term.is_zero() {
                return Ok(sum);
            }
            sum = sum.checked_add(&term)?;
        }
        Err(HighPrecisionError::ResourceLimit {
            resource: "exponential series iterations",
            limit,
        })
    }

    fn scale_binary(self, exponent: i64) -> Result<Self, HighPrecisionError> {
        Self::from_raw(scale_pow_two(&self.significand, exponent), self.precision)
    }

    // Separate the exponent before logarithms and rising-factorial products.
    fn normalize_binary(self) -> Result<(Self, i64), HighPrecisionError> {
        let exponent = i64::try_from(self.significand.bits())
            .map_err(|_| HighPrecisionError::MagnitudeOverflow)?
            - 1
            - i64::from(self.precision);
        Ok((self.scale_binary(-exponent)?, exponent))
    }

    fn ln_normalized(&self) -> Result<Self, HighPrecisionError> {
        let one = Self::one_at(self.precision);
        self.checked_sub(&one)?
            .checked_div(&self.checked_add(&one)?)?
            .atanh_log_series()
    }

    fn add_log_scale(&self, exponent: &BigInt) -> Result<Self, HighPrecisionError> {
        if exponent.is_zero() {
            return Ok(self.clone());
        }
        self.checked_add(&Self::ln_two_at(self.precision)?.checked_mul_integer(exponent)?)
    }

    fn ln_two_at(precision: u32) -> Result<Self, HighPrecisionError> {
        Self::one_at(precision)
            .checked_div_integer(3)?
            .atanh_log_series()
    }

    fn atanh_log_series(&self) -> Result<Self, HighPrecisionError> {
        self.odd_series(&self.checked_mul(self)?)?
            .checked_mul_integer(&BigInt::from(2))
    }

    // For log and atan, |step| ≤ (√2 - 1)² < 1/2, so every nonzero
    // term shrinks on the working grid until it rounds to zero.
    fn odd_series(&self, step: &Self) -> Result<Self, HighPrecisionError> {
        let mut term = self.clone();
        let mut sum = Self::zero(self.precision());
        let mut denominator = 1u32;
        while !term.is_zero() {
            symrs_core::check_cancelled()?;
            sum = sum.checked_add(&term.checked_div_integer(denominator)?)?;
            term = term.checked_mul(step)?;
            denominator = denominator
                .checked_add(2)
                .ok_or(HighPrecisionError::MagnitudeOverflow)?;
        }
        Ok(sum)
    }

    fn atan_reciprocal(value: u32, precision: u32) -> Result<Self, HighPrecisionError> {
        let reciprocal = Self::one_at(precision).checked_div_integer(value)?;
        reciprocal.odd_series(&reciprocal.checked_mul(&reciprocal)?.negated())
    }

    fn pi_at(precision: u32) -> Result<Self, HighPrecisionError> {
        let five = Self::atan_reciprocal(5, precision)?.checked_mul_integer(&BigInt::from(16))?;
        let two_hundred_thirty_nine =
            Self::atan_reciprocal(239, precision)?.checked_mul_integer(&BigInt::from(4))?;
        five.checked_sub(&two_hundred_thirty_nine)
    }

    fn reduce_quadrant(&self) -> Result<(Self, i32), HighPrecisionError> {
        let working_bits = self.precision + GUARD_BITS;
        let x = self.at_bits(working_bits)?;
        let max_argument = BigInt::from(MAX_NUMERIC_TRIG_ARGUMENT) << working_bits;
        if x.significand.abs() > max_argument {
            return Err(HighPrecisionError::ResourceLimit {
                resource: "trigonometric argument magnitude",
                limit: MAX_NUMERIC_TRIG_ARGUMENT as usize,
            });
        }
        let pi = Self::pi_at(working_bits)?;
        let half_pi = pi.checked_div_integer(2)?;
        let quadrant = round_quotient(x.significand.clone(), half_pi.significand.clone());
        let reduced = x.checked_sub(&half_pi.checked_mul_integer(&quadrant)?)?;
        let rotation = (&quadrant % BigInt::from(4))
            .to_i32()
            .expect("a remainder modulo four fits i32");
        Ok((reduced, rotation.rem_euclid(4)))
    }

    fn sin_cos_series(&self) -> Result<(Self, Self), HighPrecisionError> {
        let square = self.checked_mul(self)?;
        let mut sine_sum = self.clone();
        let mut sine_term = self.clone();
        let mut cosine_sum = Self::one_at(self.precision);
        let mut cosine_term = cosine_sum.clone();
        let limit = self.series_limit();
        for index in 1..=limit {
            symrs_core::check_cancelled()?;
            let degree = u32::try_from(index)
                .ok()
                .and_then(|i| i.checked_mul(2))
                .ok_or(HighPrecisionError::MagnitudeOverflow)?;
            sine_term = sine_term.next_trig_term(&square, degree + 1)?;
            cosine_term = cosine_term.next_trig_term(&square, degree)?;
            if sine_term.is_zero() && cosine_term.is_zero() {
                return Ok((sine_sum, cosine_sum));
            }
            sine_sum = sine_sum.checked_add(&sine_term)?;
            cosine_sum = cosine_sum.checked_add(&cosine_term)?;
        }
        Err(HighPrecisionError::ResourceLimit {
            resource: "trigonometric series iterations",
            limit,
        })
    }

    fn next_trig_term(&self, square: &Self, degree: u32) -> Result<Self, HighPrecisionError> {
        let divisor = u64::from(degree) * u64::from(degree - 1);
        Ok(self
            .checked_mul(square)?
            .checked_div_integer(divisor)?
            .negated())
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

    /// Divides equal-precision values, rounding each quotient component once to nearest,
    /// ties to even. Only the exact complex zero is a zero denominator.
    pub fn checked_div(&self, other: &Self) -> Result<Self, HighPrecisionError> {
        self.real.ensure_same_precision(&other.real)?;
        if other.is_zero() {
            return Err(HighPrecisionError::DivisionByZero);
        }
        // The common 2^(-2p) factor cancels. Rounding the norm to p bits first
        // would turn a nonzero denominator as small as one grid step into zero.
        let (a, b) = (&self.real.significand, &self.imaginary.significand);
        let (c, d) = (&other.real.significand, &other.imaginary.significand);
        let norm = c * c + d * d;
        let bits = self.real.precision;
        let real = round_quotient((a * c + b * d) << bits, norm.clone());
        let imaginary = round_quotient((b * c - a * d) << bits, norm);
        Self::new(
            HighPrecisionReal::from_raw(real, bits)?,
            HighPrecisionReal::from_raw(imaginary, bits)?,
        )
    }

    /// Evaluates a polynomial and its derivative together at this point by
    /// Horner recurrence. Coefficients are in ascending order, starting at
    /// the constant term; an empty slice represents the zero polynomial.
    ///
    /// # Errors
    /// Propagates precision mismatch, arithmetic overflow and cancellation.
    pub fn polynomial_value_derivative(
        &self,
        coefficients: &[Self],
    ) -> Result<(Self, Self), HighPrecisionError> {
        let mut derivative = Self::zero(self.precision());
        let Some((leading, rest)) = coefficients.split_last() else {
            return Ok((Self::zero(self.precision()), derivative));
        };
        self.real.ensure_same_precision(&leading.real)?;
        let mut value = leading.clone();
        for a in rest.iter().rev() {
            symrs_core::check_cancelled()?;
            derivative = derivative.checked_mul(self)?.checked_add(&value)?;
            value = value.checked_mul(self)?.checked_add(a)?;
        }
        Ok((value, derivative))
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
            symrs_core::check_cancelled()?;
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

fn scale_pow_two(value: &BigInt, shift: i64) -> BigInt {
    if shift < 0 {
        round_shift(value, shift.unsigned_abs())
    } else {
        value << shift.unsigned_abs()
    }
}

// Avoid constructing and dividing by a full-width power of two for every
// fixed-point product. The highest discarded bit decides unless exactly tied.
fn round_shift(value: &BigInt, shift: u64) -> BigInt {
    debug_assert!(shift > 0);
    let magnitude = value.magnitude();
    let mut rounded = magnitude >> shift;
    if magnitude.bit(shift - 1) && (rounded.bit(0) || magnitude.trailing_zeros() != Some(shift - 1))
    {
        rounded += 1u32;
    }
    BigInt::from_biguint(value.sign(), rounded)
}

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

fn rounded_integer_sqrt(value: BigUint) -> Result<BigUint, HighPrecisionError> {
    let mut floor = integer_sqrt(&value)?;
    let lower_error = &value - &floor * &floor;
    let next = &floor + BigUint::one();
    let upper_error = &next * &next - &value;
    if upper_error < lower_error
        || (upper_error == lower_error && (&floor & BigUint::one()) == BigUint::one())
    {
        floor = next;
    }
    Ok(floor)
}

fn integer_sqrt(value: &BigUint) -> Result<BigUint, HighPrecisionError> {
    if value.is_zero() {
        return Ok(BigUint::zero());
    }
    let shift = value.bits().div_ceil(2) as usize;
    let mut estimate = BigUint::one() << shift;
    loop {
        symrs_core::check_cancelled()?;
        let next = (&estimate + value / &estimate) >> 1_usize;
        if next >= estimate {
            return Ok(estimate);
        }
        estimate = next;
    }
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
    fn inverse_functions_resolve_endpoints_and_quadrants_at_160_bits() {
        let p = precision(160);
        let one = HighPrecisionReal::one(p);
        let zero = HighPrecisionReal::zero(p);
        let pi = HighPrecisionReal::pi(p).unwrap();
        let half = HighPrecisionReal::from_rational(&rational(1, 2), p).unwrap();
        let small = BigRational::new(BigInt::one(), BigInt::one() << 160);
        let near_one = HighPrecisionReal::from_rational(&(BigRational::one() - &small), p).unwrap();
        let angle = near_one.acos().unwrap();
        assert_eq!(angle.cos().unwrap(), near_one);
        // The next term in acos(1-δ) = sqrt(2δ) + O(δ^(3/2)) lies below one ulp.
        let leading = HighPrecisionReal::from_rational(&(&small + &small), p)
            .unwrap()
            .sqrt()
            .unwrap();
        assert!((angle.to_rational() - leading.to_rational()).abs() <= small);
        for (x, y, turns) in [
            (1, 1, 1),
            (-1, 1, 3),
            (-1, -1, -3),
            (1, -1, -1),
            (0, -1, -2),
            (-1, 0, 4),
        ] {
            let coord = |n| HighPrecisionReal::from_rational(&rational(n, 1), p).unwrap();
            let answer = coord(y).atan2(&coord(x)).unwrap();
            assert!((answer.to_rational() - pi.to_rational() * rational(turns, 4)).abs() <= small);
        }
        let huge = HighPrecisionReal::from_integer(&(BigInt::one() << 16_383), p).unwrap();
        let tiny = HighPrecisionReal::from_rational(&small, p).unwrap();
        assert_eq!(huge.atan2(&tiny).unwrap(), one.asin().unwrap());
        assert!(zero.atan2(&zero).is_err());
        assert!(one.atan2(&HighPrecisionReal::one(precision(80))).is_err());
        assert!(huge.asin().is_err());
        assert!(huge.acos().is_err());
        assert!(half.acosh().is_err());
        assert!(one.atanh().is_err());
        assert_eq!(huge.asinh().unwrap(), huge.acosh().unwrap());
        assert_eq!(huge.tanh().unwrap(), one);
        assert_eq!(half.atanh().unwrap().tanh().unwrap(), half);
        assert_eq!(
            half.asinh().unwrap().negated(),
            half.negated().asinh().unwrap()
        );
        assert_eq!(half.asin().unwrap().sin().unwrap(), half);
        assert_eq!(half.atan().unwrap(), half.atan2(&one).unwrap());
    }

    #[test]
    fn gamma_and_derivatives_resolve_beyond_binary64_and_avoid_poles() {
        let p = precision(144);
        let value = |a, b| HighPrecisionReal::from_rational(&rational(a, b), p).unwrap();
        let tolerance = BigRational::new(BigInt::one(), BigInt::one() << 138);
        let half = value(1, 2);
        let one = value(1, 1);
        let pi = HighPrecisionReal::pi(p).unwrap();
        for (result, expected) in [
            (half.gamma().unwrap(), pi.sqrt().unwrap().to_rational()),
            (
                half.negated().gamma().unwrap(),
                pi.sqrt().unwrap().to_rational() * rational(-2, 1),
            ),
            (
                half.ln_abs_gamma().unwrap(),
                pi.ln().unwrap().to_rational() * rational(1, 2),
            ),
            (
                one.digamma().unwrap(),
                -decimal_rational("0.57721566490153286060651209008240243104215933593992"),
            ),
            (
                one.polygamma(1).unwrap(),
                pi.to_rational().pow(2) * rational(1, 6),
            ),
            (
                one.polygamma(2).unwrap(),
                -decimal_rational("2.40411380631918857079947632302289998152997258468100"),
            ),
            (
                value(-1, 2).polygamma(2).unwrap(),
                value(3, 2).polygamma(2).unwrap().to_rational(),
            ),
        ] {
            let error = (result.to_rational() - expected).abs();
            assert!(error <= tolerance, "error: {error}");
        }
        assert_eq!(value(6, 1).gamma().unwrap(), value(120, 1));
        for n in [-2, 0] {
            assert!(value(n, 1).gamma().is_err());
            assert!(value(n, 1).ln_abs_gamma().is_err());
            assert!(value(n, 1).polygamma(2).is_err());
        }
    }

    #[test]
    fn large_polygamma_order_scales_without_factorials_or_order_sized_sums() {
        let p = precision(112);
        let x = HighPrecisionReal::from_integer(&1_580_030_169u32.into(), p).unwrap();
        let observed = x.polygamma(u32::MAX).unwrap().to_f64().unwrap();
        assert!((observed - 0.000_018_221_204_181_776_29).abs() < 1e-20);
        let timeout = symrs_core::with_timeout(std::time::Duration::ZERO, || x.digamma());
        assert!(matches!(timeout, Err(HighPrecisionError::Cancelled(_))));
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
    fn rescaling_and_multiplication_round_signed_half_steps_to_even() {
        let fine = precision(16_384);
        let coarse = precision(8_192);
        let gap = fine.bits() - coarse.bits();
        let factor = HighPrecisionReal::from_significand(BigInt::one() << gap, fine).unwrap();
        for sign in [-1, 1] {
            for (above_half, expected) in [(-1, 2), (0, 2), (1, 3)] {
                let n = ((BigInt::from(5) << (gap - 1)) + above_half) * sign;
                let x = HighPrecisionReal::from_significand(n, fine).unwrap();
                let expected = BigInt::from(expected * sign);
                assert_eq!(x.with_precision(coarse).unwrap().significand(), &expected);
                assert_eq!(x.checked_mul(&factor).unwrap().significand(), &expected);
            }
        }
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
        assert_eq!(
            precision(MAX_BINARY_PRECISION_BITS).bits(),
            MAX_BINARY_PRECISION_BITS
        );
        assert!(BinaryPrecision::new(MAX_BINARY_PRECISION_BITS + 1).is_err());
        assert!(BinaryPrecision::new(u32::MAX).is_err());
    }

    #[test]
    fn retries_stop_at_the_default_budget_without_reducing_explicit_precision() {
        assert_eq!(precision(3_000).next_adaptive(), Some(precision(4_096)));
        assert_eq!(precision(4_096).next_adaptive(), None);
        assert_eq!(precision(8_192).next_adaptive(), None);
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
    fn complex_division_preserves_nonzero_grid_steps_and_their_reciprocals() {
        for bits in [2, 128, 8_192] {
            let p = precision(bits);
            let scale = BigInt::one() << bits;
            let step = HighPrecisionReal::from_rational(
                &BigRational::new(BigInt::one(), scale.clone()),
                p,
            )
            .unwrap();
            let real = HighPrecisionComplex::from_real(step.clone());
            let imaginary =
                HighPrecisionComplex::new(HighPrecisionReal::zero(p), step.clone()).unwrap();
            let diagonal = HighPrecisionComplex::new(step.clone(), step.negated()).unwrap();
            for z in [&real, &imaginary, &diagonal] {
                assert_eq!(z.checked_div(z), Ok(HighPrecisionComplex::one(p)));
            }
            assert_eq!(
                real.checked_div(&imaginary),
                HighPrecisionComplex::new(
                    HighPrecisionReal::zero(p),
                    HighPrecisionReal::one(p).negated()
                ),
            );
            let inverse = HighPrecisionReal::from_integer(&scale, p).unwrap();
            assert_eq!(
                real.checked_pow(&BigInt::from(-1)),
                Ok(HighPrecisionComplex::from_real(inverse)),
            );
        }
    }

    #[test]
    fn complex_division_rounds_signed_halfway_results_to_even() {
        let p = precision(2);
        let point = |a, b| {
            HighPrecisionComplex::new(
                HighPrecisionReal::from_rational(&rational(a, 4), p).unwrap(),
                HighPrecisionReal::from_rational(&rational(b, 4), p).unwrap(),
            )
            .unwrap()
        };
        // (1 - 2i)/(4 + 4i) = (-1 - 3i)/8, halfway on both axes.
        assert_eq!(point(1, -2).checked_div(&point(4, 4)), Ok(point(0, -2)));
        assert_eq!(point(-1, 2).checked_div(&point(4, 4)), Ok(point(0, 2)));
        // Rounding the cross-products before division loses the real component.
        assert_eq!(point(1, -2).checked_div(&point(2, 2)), Ok(point(-1, -3)));
    }

    #[test]
    fn complex_division_checks_precision_and_only_bounds_the_final_magnitude() {
        let p = precision(8);
        let large = BigInt::one() << (MAX_NUMERIC_MAGNITUDE_BITS - 1);
        let large = HighPrecisionReal::from_integer(&large, p).unwrap();
        let z = HighPrecisionComplex::new(large.clone(), large).unwrap();
        assert_eq!(z.checked_div(&z), Ok(HighPrecisionComplex::one(p)));
        let half = HighPrecisionReal::from_rational(&rational(1, 2), p).unwrap();
        assert_eq!(
            z.checked_div(&HighPrecisionComplex::from_real(half)),
            Err(HighPrecisionError::MagnitudeOverflow),
        );
        assert_eq!(
            z.checked_div(&HighPrecisionComplex::one(precision(9))),
            Err(HighPrecisionError::PrecisionMismatch { left: 8, right: 9 }),
        );
    }

    #[test]
    fn horner_evaluates_complex_coefficients_and_derivative_together() {
        let p = precision(160);
        let real = |x: i32| HighPrecisionReal::from_integer(&x.into(), p).unwrap();
        let z = |x, y| HighPrecisionComplex::new(real(x), real(y)).unwrap();
        let i = z(0, 1);
        let coefficients = [z(1, 1), z(1, -1), z(2, 0)];
        assert_eq!(
            i.polynomial_value_derivative(&coefficients).unwrap(),
            (z(0, 2), z(1, 3))
        );
        assert_eq!(
            i.polynomial_value_derivative(&[]).unwrap(),
            (z(0, 0), z(0, 0))
        );
        let constant = HighPrecisionComplex::one(precision(80));
        assert!(matches!(
            i.polynomial_value_derivative(&[constant]),
            Err(HighPrecisionError::PrecisionMismatch { .. })
        ));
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
