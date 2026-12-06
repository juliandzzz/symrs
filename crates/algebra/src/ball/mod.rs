//! Certified closed intervals with exact rational endpoints and directed binary rounding.
//!
//! A `HighPrecisionReal` adapter encloses the *stored dyadic value*, not an
//! unknown real number from which it may previously have been rounded.

mod complex;
mod elementary;
mod evaluator;
mod roots;

pub use complex::ComplexBall;
pub use evaluator::{BallEvalLimits, enclose_expr, evaluate_expr};
pub use roots::{
    KrawczykBox, certify_unique_root_1d, certify_unique_root_nd, interval_newton_step,
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::Symbol;
use crate::high_precision::{BinaryPrecision, HighPrecisionReal};

/// An unsuccessful enclosure or proof.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum Error {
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
/// Binary arithmetic uses the lesser operand precision. Like interval
/// arithmetic generally, it does not assume any dependency between operands.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RealBall {
    midpoint: BigRational,
    radius: BigRational,
    precision: BinaryPrecision,
}

impl RealBall {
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
        if lower > upper {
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
                self.upper().max(-self.lower()),
                self.precision,
            )
        } else if self.is_strictly_negative() {
            self.neg()
        } else {
            self.clone()
        }
    }

    /// Encloses the unsigned power, treating the zeroth power as the constant one.
    #[must_use]
    pub fn pow_u32(&self, exponent: u32) -> Self {
        if exponent == 0 {
            return Self::one(self.precision);
        }
        let base = if exponent.is_multiple_of(2) {
            self.abs()
        } else {
            self.clone()
        };
        base.power_bounds(exponent)
    }

    pub fn pow_i32(&self, exponent: i32) -> Result<Self> {
        if exponent >= 0 {
            return Ok(self.pow_u32(exponent.unsigned_abs()));
        }
        let (lo, hi) = self.reciprocal_bounds()?;
        Ok(Self::ordered_bounds(lo, hi, self.precision).pow_u32(exponent.unsigned_abs()))
    }

    /// Encloses the nonnegative square root. Negative input is an error,
    /// including an interval only partly in the square-root domain.
    pub fn sqrt(&self) -> Result<Self> {
        let lo = self.lower();
        if lo.is_negative() {
            return Err(Error::Domain("square root requires a nonnegative interval"));
        }
        Ok(Self::ordered_bounds(
            sqrt_bound(&lo, self.precision, false),
            sqrt_bound(&self.upper(), self.precision, true),
            self.precision,
        ))
    }

    /// Accumulates exact endpoint sums before a single outward rounding.
    pub fn sum(terms: impl IntoIterator<Item = Self>, precision: BinaryPrecision) -> Self {
        let (lo, hi, precision) = terms.into_iter().fold(
            (BigRational::zero(), BigRational::zero(), precision),
            |(lo, hi, p), term| {
                (
                    lo + term.lower(),
                    hi + term.upper(),
                    min_precision(p, term.precision),
                )
            },
        );
        Self::outround(lo, hi, precision)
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
        (value - &self.midpoint).abs() <= self.radius
    }

    pub fn contains_zero(&self) -> bool {
        self.midpoint.abs() <= self.radius
    }

    pub fn is_strictly_positive(&self) -> bool {
        self.midpoint > self.radius
    }

    pub fn is_strictly_negative(&self) -> bool {
        -&self.midpoint > self.radius
    }

    pub fn disjoint(&self, other: &Self) -> bool {
        (&self.midpoint - &other.midpoint).abs() > &self.radius + &other.radius
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        !self.disjoint(other)
    }

    pub fn encloses(&self, other: &Self) -> bool {
        (&self.midpoint - &other.midpoint).abs() + &other.radius <= self.radius
    }

    pub fn strictly_encloses(&self, other: &Self) -> bool {
        (&self.midpoint - &other.midpoint).abs() + &other.radius < self.radius
    }

    #[must_use]
    pub fn hull(&self, other: &Self) -> Self {
        Self::ordered_bounds(
            self.lower().min(other.lower()),
            self.upper().max(other.upper()),
            self.common_precision(other),
        )
    }

    #[must_use]
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        let lo = self.lower().max(other.lower());
        let hi = self.upper().min(other.upper());
        (lo <= hi).then(|| Self::ordered_bounds(lo, hi, self.common_precision(other)))
    }

    fn ordered_bounds(lower: BigRational, upper: BigRational, precision: BinaryPrecision) -> Self {
        debug_assert!(lower <= upper);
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
        min_precision(self.precision, other.precision)
    }

    fn reciprocal_bounds(&self) -> Result<(BigRational, BigRational)> {
        if self.contains_zero() {
            return Err(Error::Domain("denominator interval contains zero"));
        }
        Ok((self.upper().recip(), self.lower().recip()))
    }

    fn power_bounds(&self, exponent: u32) -> Self {
        let scale = BigInt::one() << self.precision.bits();
        Self::ordered_bounds(
            power_bound(self.lower(), exponent, &scale, false),
            power_bound(self.upper(), exponent, &scale, true),
            self.precision,
        )
    }
}

impl From<&HighPrecisionReal> for RealBall {
    fn from(value: &HighPrecisionReal) -> Self {
        Self::from_high_precision(value)
    }
}

fn min_precision(a: BinaryPrecision, b: BinaryPrecision) -> BinaryPrecision {
    if a.bits() <= b.bits() { a } else { b }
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
            .min()
            .expect("four endpoint products")
            .clone(),
        products.into_iter().max().expect("four endpoint products"),
    )
}

fn round_bound(value: BigRational, scale: &BigInt, up: bool) -> BigRational {
    let scaled = value * scale;
    let integral = if up { scaled.ceil() } else { scaled.floor() };
    integral / scale
}

fn power_bound(base: BigRational, mut exponent: u32, scale: &BigInt, up: bool) -> BigRational {
    // The caller supplies a nonnegative endpoint for even powers.
    let negative = base.is_negative();
    let up_magnitude = up ^ negative;
    let mut factor = round_bound(base.abs(), scale, up_magnitude);
    let mut power = BigRational::one();
    while exponent != 0 {
        if exponent & 1 == 1 {
            power = round_bound(power * &factor, scale, up_magnitude);
        }
        exponent >>= 1;
        if exponent != 0 {
            factor = round_bound(&factor * &factor, scale, up_magnitude);
        }
    }
    if negative { -power } else { power }
}

fn sqrt_bound(value: &BigRational, precision: BinaryPrecision, up: bool) -> BigRational {
    let scaled = value.numer() << (2 * precision.bits());
    let mut root = (&scaled / value.denom()).sqrt();
    if up && &root * &root * value.denom() < scaled {
        root += 1;
    }
    BigRational::new(root, BigInt::one() << precision.bits())
}

#[cfg(test)]
mod tests;
