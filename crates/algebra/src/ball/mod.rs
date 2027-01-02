//! Certified closed intervals with exact rational endpoints and directed binary rounding.
//!
//! A `HighPrecisionReal` adapter encloses the *stored dyadic value*, not an
//! unknown real number from which it may previously have been rounded.

mod complex;
pub(crate) mod dyadic;
mod elementary;
mod evaluator;
mod lambert;
pub mod linear;
mod real_special;
mod roots;
mod series;
mod special;
pub mod subdivision;
mod zeta;

pub use complex::{ComplexBall, ComplexGrid, ComplexGridBall};
pub use dyadic::div_ceil;
pub use evaluator::{
    BallEvalLimits, BallSpecial, enclose_expr, evaluate_complex_expr,
    evaluate_complex_expr_with_limits, evaluate_expr, evaluate_polynomial,
};
pub use real_special::RealBallSpecialFunctions;
pub use roots::{
    KrawczykBox, certify_polynomial_roots, certify_unique_root_1d, certify_unique_root_nd,
    interval_newton_step,
};

use std::cmp::{Ordering, max_by, min_by};

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::Symbol;
use crate::high_precision::{BinaryPrecision, HighPrecisionReal, MAX_NUMERIC_POWER_EXPONENT};

/// An unsuccessful enclosure or proof.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum Error {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("interval lower endpoint exceeds its upper endpoint")]
    InvalidBounds,
    #[error("ball radius is negative")]
    InvalidRadius,
    #[error("not defined on the entire input: {0}")]
    Domain(&'static str),
    #[error("ball arithmetic limit reached: {0}")]
    Limit(&'static str),
    #[error("incompatible vector or matrix dimensions")]
    DimensionMismatch,
    #[error("the sufficient root conditions were not met")]
    NoCertificate,
    #[error("unsupported expression: {0}")]
    UnsupportedExpression(String),
    #[error("unbound symbol: {0}")]
    UnboundSymbol(Symbol),
}

pub type Result<T> = std::result::Result<T, Error>;

/// A closed interval `[midpoint - radius, midpoint + radius]`, with exact
/// rational midpoint and nonnegative radius. `precision` is the number of
/// fractional bits used for outward arithmetic, not a bound on the width.
/// Binary arithmetic uses the finer operand grid. Even for two inexact
/// operands, the endpoints are exact rationals: rounding on a nested finer
/// grid retains all input uncertainty and can only reduce rounding error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RealBall {
    midpoint: BigRational,
    radius: BigRational,
    precision: BinaryPrecision,
}

impl RealBall {
    /// Embeds an integer exactly, without rounding.
    #[must_use]
    pub fn from_integer(value: impl Into<BigInt>, precision: BinaryPrecision) -> Self {
        Self {
            midpoint: BigRational::from_integer(value.into()),
            radius: BigRational::zero(),
            precision,
        }
    }

    #[must_use]
    pub fn is_exact_zero(&self) -> bool {
        self.midpoint.is_zero() && self.radius.is_zero()
    }

    fn exact_integer(&self) -> Option<&BigInt> {
        (self.radius.is_zero() && self.midpoint.is_integer()).then(|| self.midpoint.numer())
    }

    /// Scales both the center and the uncertainty exactly.
    #[must_use]
    pub fn mul_int(&self, value: impl Into<BigInt>) -> Self {
        let n = value.into();
        Self {
            midpoint: &self.midpoint * &n,
            radius: &self.radius * n.abs(),
            precision: self.precision,
        }
    }

    /// Divides by a nonzero signed integer, rounding outward on the current grid.
    pub fn div_int(&self, value: impl Into<BigInt>) -> Result<Self> {
        let n = value.into();
        if n.is_zero() {
            return Err(Error::Domain("division by zero"));
        }
        let (lo, hi) = if n.is_negative() {
            (self.upper(), self.lower())
        } else {
            (self.lower(), self.upper())
        };
        Ok(Self::outround(lo / &n, hi / n, self.precision))
    }

    /// Range of the pointwise maximum of two independent intervals.
    #[must_use]
    pub fn max(&self, rhs: &Self) -> Self {
        Self::ordered_bounds(
            max_by(self.lower(), rhs.lower(), cmp_rational),
            max_by(self.upper(), rhs.upper(), cmp_rational),
            self.common_precision(rhs),
        )
    }

    /// Includes every perturbation of magnitude at most `sup |error|`.
    #[must_use]
    pub fn widen(&self, error: &Self) -> Self {
        Self {
            midpoint: self.midpoint.clone(),
            radius: &self.radius + error.midpoint.abs() + &error.radius,
            precision: self.common_precision(error),
        }
    }

    pub fn from_midpoint_radius(
        midpoint: BigRational,
        radius: BigRational,
        precision: BinaryPrecision,
    ) -> Result<Self> {
        if radius.is_negative() {
            return Err(Error::InvalidRadius);
        }
        Ok(Self {
            midpoint,
            radius,
            precision,
        })
    }

    /// Constructs the exact interval without rounding either endpoint.
    pub fn from_bounds(
        lower: BigRational,
        upper: BigRational,
        precision: BinaryPrecision,
    ) -> Result<Self> {
        if cmp_rational(&lower, &upper).is_gt() {
            return Err(Error::InvalidBounds);
        }
        Ok(Self::ordered_bounds(lower, upper, precision))
    }

    /// Embeds an exact rational as a singleton, even if it is not dyadic.
    #[must_use]
    pub fn from_rational(value: &BigRational, precision: BinaryPrecision) -> Self {
        Self {
            midpoint: value.clone(),
            radius: BigRational::zero(),
            precision,
        }
    }

    #[must_use]
    pub fn from_high_precision(value: &HighPrecisionReal) -> Self {
        Self::from_rational(&value.to_rational(), value.precision())
    }

    #[must_use]
    pub fn zero(precision: BinaryPrecision) -> Self {
        Self::from_rational(&BigRational::zero(), precision)
    }

    #[must_use]
    pub fn one(precision: BinaryPrecision) -> Self {
        Self::from_rational(&BigRational::one(), precision)
    }

    pub fn midpoint(&self) -> &BigRational {
        &self.midpoint
    }

    pub fn radius(&self) -> &BigRational {
        &self.radius
    }

    pub const fn precision(&self) -> BinaryPrecision {
        self.precision
    }

    pub fn lower(&self) -> BigRational {
        &self.midpoint - &self.radius
    }

    pub fn upper(&self) -> BigRational {
        &self.midpoint + &self.radius
    }

    pub fn width(&self) -> BigRational {
        &self.radius + &self.radius
    }

    pub fn diameter(&self) -> BigRational {
        self.width()
    }

    // Exact re-embedding preserves sub-grid offsets from singularities.
    fn lift(&self, precision: BinaryPrecision) -> Self {
        Self {
            precision,
            ..self.clone()
        }
    }

    /// Rounds the lower endpoint down and the upper endpoint up to the
    /// selected grid. The new midpoint may lie halfway between grid points.
    #[must_use]
    pub fn rounded(&self, precision: BinaryPrecision) -> Self {
        Self::outround(self.lower(), self.upper(), precision)
    }

    #[must_use]
    pub fn add(&self, rhs: &Self) -> Self {
        Self::outround(
            self.lower() + rhs.lower(),
            self.upper() + rhs.upper(),
            self.common_precision(rhs),
        )
    }

    #[must_use]
    pub fn sub(&self, rhs: &Self) -> Self {
        Self::outround(
            self.lower() - rhs.upper(),
            self.upper() - rhs.lower(),
            self.common_precision(rhs),
        )
    }

    #[must_use]
    pub fn mul(&self, rhs: &Self) -> Self {
        let (lo, hi) = product_bounds(self.lower(), self.upper(), rhs.lower(), rhs.upper());
        Self::outround(lo, hi, self.common_precision(rhs))
    }

    /// Rejects any denominator interval that contains zero.
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        let (lo, hi) = rhs.reciprocal_bounds()?;
        let (lo, hi) = product_bounds(self.lower(), self.upper(), lo, hi);
        Ok(Self::outround(lo, hi, self.common_precision(rhs)))
    }

    pub fn recip(&self) -> Result<Self> {
        let (lo, hi) = self.reciprocal_bounds()?;
        Ok(Self::outround(lo, hi, self.precision))
    }

    #[must_use]
    pub fn neg(&self) -> Self {
        Self {
            midpoint: -&self.midpoint,
            radius: self.radius.clone(),
            precision: self.precision,
        }
    }

    #[must_use]
    pub fn abs(&self) -> Self {
        if self.contains_zero() {
            Self::ordered_bounds(
                BigRational::zero(),
                max_by(self.upper(), -self.lower(), cmp_rational),
                self.precision,
            )
        } else if self.is_strictly_negative() {
            self.neg()
        } else {
            self.clone()
        }
    }

    /// Encloses an unsigned integer power. The zeroth power is one.
    ///
    /// # Panics
    /// Panics on resource limits. Use [`Self::checked_pow_u32`] for untrusted inputs.
    #[track_caller]
    #[must_use]
    pub fn pow_u32(&self, exponent: u32) -> Self {
        self.checked_pow_u32(exponent)
            .expect("ball power exceeds resource limits")
    }

    /// Encloses an unsigned power, treating the zeroth power as one.
    ///
    /// # Errors
    /// Returns [`Error::Limit`] for oversized rational components (allowing for
    /// fractional grid bits) or exponents above [`MAX_NUMERIC_POWER_EXPONENT`].
    /// Exact zero and ±1 support every exponent.
    pub fn checked_pow_u32(&self, exponent: u32) -> Result<Self> {
        if exponent == 0 {
            return Ok(Self::one(self.precision));
        }
        self.check_power_size()?;
        check_power_exponent(exponent, &[self])?;
        let base = if exponent.is_multiple_of(2) {
            self.abs()
        } else {
            self.clone()
        };
        base.power_bounds(exponent)
    }

    /// Encloses a signed power with the limits of [`Self::checked_pow_u32`].
    /// Negative powers require an interval excluding zero.
    pub fn pow_i32(&self, exponent: i32) -> Result<Self> {
        if exponent >= 0 {
            return self.checked_pow_u32(exponent.unsigned_abs());
        }
        self.check_power_size()?;
        let (lo, hi) = self.reciprocal_bounds()?;
        Self::ordered_bounds(lo, hi, self.precision).checked_pow_u32(exponent.unsigned_abs())
    }

    /// Encloses the nonnegative square root. Negative input is an error,
    /// including an interval only partly in the square-root domain.
    pub fn sqrt(&self) -> Result<Self> {
        symrs_core::check_cancelled()?;
        if self.radius.is_zero() && !self.midpoint.is_negative() {
            return Ok(Self::nonnegative_root(
                &self.midpoint,
                &self.midpoint,
                self.precision,
            ));
        }
        let lo = self.lower();
        if lo.is_negative() {
            return Err(Error::Domain("square root requires a nonnegative interval"));
        }
        Ok(Self::nonnegative_root(&lo, &self.upper(), self.precision))
    }

    /// Accumulates exact endpoint sums before rounding once at `precision`.
    pub fn sum(terms: impl IntoIterator<Item = Self>, precision: BinaryPrecision) -> Self {
        let (lo, hi) = terms.into_iter().fold(
            (BigRational::zero(), BigRational::zero()),
            |(lo, hi), term| (lo + term.lower(), hi + term.upper()),
        );
        Self::outround(lo, hi, precision)
    }

    fn to_dyadic(&self, scale: &dyadic::Scale) -> dyadic::Dyadic {
        dyadic::Dyadic {
            lo: scale.enclose_rational(&self.lower()).lo,
            hi: scale.enclose_rational(&self.upper()).hi,
        }
    }

    /// Low `len` Taylor coefficients of `Σ weight · exp(rate · t)` at zero.
    /// Each (weight, rate) pair is enclosed once on a guarded binary grid;
    /// the factorial recurrence and summation stay on that grid.
    ///
    /// # Errors
    /// Returns an error on cancellation or if the series cannot be allocated.
    pub fn exponential_sum_series(
        terms: impl IntoIterator<Item = (Self, Self)>,
        len: usize,
        precision: BinaryPrecision,
    ) -> Result<Vec<Self>> {
        use dyadic::{Dyadic, GUARD_BITS, Scale, div_floor};
        symrs_core::check_cancelled()?;
        let scale = Scale::new(precision.bits() + GUARD_BITS);
        let mut sums = Vec::new();
        sums.try_reserve_exact(len)
            .map_err(|_| Error::Limit("exponential series length"))?;
        sums.resize_with(len, || Dyadic::point(BigInt::zero()));
        for (weight, rate) in terms {
            symrs_core::check_cancelled()?;
            if weight.is_exact_zero() {
                continue;
            }
            let mut term = weight.to_dyadic(&scale);
            let factor = rate.to_dyadic(&scale);
            for (j, sum) in sums.iter_mut().enumerate() {
                if j != 0 {
                    symrs_core::check_cancelled()?;
                    let product = scale.mul(&term, &factor);
                    let divisor = BigInt::from(j);
                    term = Dyadic {
                        lo: div_floor(&product.lo, &divisor),
                        hi: div_ceil(&product.hi, &divisor),
                    };
                }
                sum.lo += &term.lo;
                sum.hi += &term.hi;
            }
        }
        sums.into_iter()
            .map(|value| Self::from_dyadic(&scale, value, precision))
            .collect()
    }

    /// Low `len` coefficients of a product, including trailing zeros. Both
    /// operands are enclosed once on a common guarded grid before convolution.
    ///
    /// # Errors
    /// Returns an error on cancellation or if the result cannot be allocated.
    pub fn convolve_truncated(
        lhs: &[Self],
        rhs: &[Self],
        len: usize,
        precision: BinaryPrecision,
    ) -> Result<Vec<Self>> {
        use dyadic::{Dyadic, GUARD_BITS, Scale};
        symrs_core::check_cancelled()?;
        let scale = Scale::new(precision.bits() + GUARD_BITS);
        let coefficients = |terms: &[Self]| -> Result<Vec<Dyadic>> {
            terms
                .iter()
                .take(len)
                .map(|x| {
                    symrs_core::check_cancelled()?;
                    Ok(x.to_dyadic(&scale))
                })
                .collect()
        };
        let mut product = Vec::new();
        product
            .try_reserve_exact(len)
            .map_err(|_| Error::Limit("convolution length"))?;
        let a = coefficients(lhs)?;
        let b = coefficients(rhs)?;
        for k in 0..len {
            symrs_core::check_cancelled()?;
            let mut sum = Dyadic::point(BigInt::zero());
            for i in (k + 1).saturating_sub(b.len())..a.len().min(k + 1) {
                sum = sum.add(scale.mul(&a[i], &b[k - i]));
            }
            product.push(Self::from_dyadic(&scale, sum, precision)?);
        }
        Ok(product)
    }

    /// Accumulates exact endpoint product bounds before a single outward rounding.
    pub fn dot(lhs: &[Self], rhs: &[Self], precision: BinaryPrecision) -> Result<Self> {
        if lhs.len() != rhs.len() {
            return Err(Error::DimensionMismatch);
        }
        Ok(Self::sum(
            lhs.iter().zip(rhs).map(|(a, b)| {
                let (lo, hi) = product_bounds(a.lower(), a.upper(), b.lower(), b.upper());
                Self::ordered_bounds(lo, hi, a.common_precision(b))
            }),
            precision,
        ))
    }

    pub fn contains(&self, value: &BigRational) -> bool {
        cmp_rational(&(value - &self.midpoint).abs(), &self.radius).is_le()
    }

    pub fn contains_zero(&self) -> bool {
        cmp_rational(&self.midpoint.abs(), &self.radius).is_le()
    }

    pub fn is_strictly_positive(&self) -> bool {
        cmp_rational(&self.midpoint, &self.radius).is_gt()
    }

    pub fn is_strictly_negative(&self) -> bool {
        cmp_rational(&-&self.midpoint, &self.radius).is_gt()
    }

    pub fn disjoint(&self, other: &Self) -> bool {
        let distance = (&self.midpoint - &other.midpoint).abs();
        cmp_rational(&distance, &(&self.radius + &other.radius)).is_gt()
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        !self.disjoint(other)
    }

    pub fn encloses(&self, other: &Self) -> bool {
        let extent = (&self.midpoint - &other.midpoint).abs() + &other.radius;
        cmp_rational(&extent, &self.radius).is_le()
    }

    pub fn strictly_encloses(&self, other: &Self) -> bool {
        let extent = (&self.midpoint - &other.midpoint).abs() + &other.radius;
        cmp_rational(&extent, &self.radius).is_lt()
    }

    #[must_use]
    pub fn hull(&self, other: &Self) -> Self {
        Self::ordered_bounds(
            min_by(self.lower(), other.lower(), cmp_rational),
            max_by(self.upper(), other.upper(), cmp_rational),
            self.common_precision(other),
        )
    }

    #[must_use]
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        let lo = max_by(self.lower(), other.lower(), cmp_rational);
        let hi = min_by(self.upper(), other.upper(), cmp_rational);
        (!cmp_rational(&lo, &hi).is_gt())
            .then(|| Self::ordered_bounds(lo, hi, self.common_precision(other)))
    }

    fn ordered_bounds(lower: BigRational, upper: BigRational, precision: BinaryPrecision) -> Self {
        debug_assert!(!cmp_rational(&lower, &upper).is_gt());
        let two = BigInt::from(2);
        Self {
            midpoint: (&upper + &lower) / &two,
            radius: (upper - lower) / two,
            precision,
        }
    }

    fn outround(lower: BigRational, upper: BigRational, precision: BinaryPrecision) -> Self {
        let scale = BigInt::one() << precision.bits();
        Self::ordered_bounds(
            round_bound(lower, &scale, false),
            round_bound(upper, &scale, true),
            precision,
        )
    }

    fn common_precision(&self, other: &Self) -> BinaryPrecision {
        max_precision(self.precision, other.precision)
    }

    fn reciprocal_bounds(&self) -> Result<(BigRational, BigRational)> {
        if self.contains_zero() {
            return Err(Error::Domain("denominator interval contains zero"));
        }
        Ok((self.upper().recip(), self.lower().recip()))
    }

    fn check_power_size(&self) -> Result<()> {
        check_power_bits(&self.midpoint, self.precision)?;
        check_power_bits(&self.radius, self.precision)
    }

    fn power_bounds(&self, exponent: u32) -> Result<Self> {
        let scale = BigInt::one() << self.precision.bits();
        let result = Self::ordered_bounds(
            power_bound(self.lower(), exponent, &scale, self.precision, false)?,
            power_bound(self.upper(), exponent, &scale, self.precision, true)?,
            self.precision,
        );
        result.check_power_size()?;
        Ok(result)
    }
}

macro_rules! impl_large_powers {
    ($ball:ty) => {
        impl $ball {
            /// Encloses a nonnegative integer power without a machine-word degree cap.
            /// Intermediate magnitudes are checked after each square and multiply.
            ///
            /// # Errors
            /// Propagates cancellation and the same size limits as [`Self::checked_pow_usize`].
            pub fn checked_pow_biguint(&self, exponent: &BigUint) -> Result<Self> {
                if let Some(n) = exponent.to_usize() {
                    return self.checked_pow_usize(n);
                }
                let mut power = self.clone();
                for bit in (0..exponent.bits() - 1).rev() {
                    symrs_core::check_cancelled()?;
                    power = power.checked_pow_u32(2)?;
                    if exponent.bit(bit) {
                        power = power.mul(self);
                        power.check_power_size()?;
                    }
                }
                Ok(power)
            }

            /// Encloses a machine-sized power, checking actual intermediate magnitudes
            /// instead of imposing an exponent budget on bounded sequences.
            pub fn checked_pow_usize(&self, exponent: usize) -> Result<Self> {
                symrs_core::check_cancelled()?;
                if let Ok(n) = u32::try_from(exponent)
                    && n <= MAX_NUMERIC_POWER_EXPONENT
                {
                    return self.checked_pow_u32(n);
                }
                let power = self.checked_pow_u32(2)?.checked_pow_usize(exponent / 2)?;
                if exponent.is_multiple_of(2) {
                    return Ok(power);
                }
                let product = power.mul(self);
                product.check_power_size()?;
                Ok(product)
            }
        }
    };
}

impl_large_powers!(RealBall);
impl_large_powers!(ComplexBall);

impl From<&HighPrecisionReal> for RealBall {
    fn from(value: &HighPrecisionReal) -> Self {
        Self::from_high_precision(value)
    }
}

fn max_precision(a: BinaryPrecision, b: BinaryPrecision) -> BinaryPrecision {
    if a.bits() >= b.bits() { a } else { b }
}

fn min_precision(a: BinaryPrecision, b: BinaryPrecision) -> BinaryPrecision {
    if a.bits() <= b.bits() { a } else { b }
}

// Ratio::cmp recursively compares continued fractions. Adjacent grid points can
// share thousands of quotients; BigInt cross products have no overflow risk.
fn cmp_rational(a: &BigRational, b: &BigRational) -> Ordering {
    if a.denom() == b.denom() {
        return a.cmp(b);
    }
    let order = (a.numer() * b.denom()).cmp(&(b.numer() * a.denom()));
    if a.denom().is_negative() != b.denom().is_negative() {
        order.reverse()
    } else {
        order
    }
}

fn product_bounds(
    a: BigRational,
    b: BigRational,
    c: BigRational,
    d: BigRational,
) -> (BigRational, BigRational) {
    let products = [&a * &c, a * &d, &b * c, b * d];
    (
        products
            .iter()
            .min_by(|x, y| cmp_rational(x, y))
            .expect("four endpoint products")
            .clone(),
        products
            .into_iter()
            .max_by(cmp_rational)
            .expect("four endpoint products"),
    )
}

fn round_bound(value: BigRational, scale: &BigInt, up: bool) -> BigRational {
    let scaled = value * scale;
    let integral = if up { scaled.ceil() } else { scaled.floor() };
    integral / scale
}

fn check_power_exponent(exponent: u32, components: &[&RealBall]) -> Result<()> {
    if exponent <= MAX_NUMERIC_POWER_EXPONENT {
        return Ok(());
    }
    // Exact zero and Gaussian units stay on the grid under every squaring.
    if components
        .iter()
        .all(|x| x.radius.is_zero() && x.midpoint.is_integer())
        && components
            .iter()
            .map(|x| x.midpoint.abs())
            .sum::<BigRational>()
            <= BigRational::one()
    {
        return Ok(());
    }
    Err(Error::Limit("power exponent"))
}

fn check_power_bits(value: &BigRational, precision: BinaryPrecision) -> Result<()> {
    if !precision.supports_rational(value) {
        return Err(Error::Limit("power magnitude"));
    }
    Ok(())
}

fn power_bound(
    base: BigRational,
    mut exponent: u32,
    scale: &BigInt,
    precision: BinaryPrecision,
    up: bool,
) -> Result<BigRational> {
    // The caller supplies a nonnegative endpoint for even powers.
    let negative = base.is_negative();
    let round = |value| -> Result<BigRational> {
        let rounded = round_bound(value, scale, up ^ negative);
        check_power_bits(&rounded, precision)?;
        Ok(rounded)
    };
    let mut factor = round(base.abs())?;
    let mut power = BigRational::one();
    while exponent != 0 {
        symrs_core::check_cancelled()?;
        if exponent & 1 == 1 {
            power = round(power * &factor)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            factor = round(&factor * &factor)?;
        }
    }
    Ok(if negative { -power } else { power })
}

#[cfg(test)]
mod tests;
