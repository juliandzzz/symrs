//! Complex balls in integer units of a common binary grid.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::ComplexBall;
use crate::ball::dyadic::{Scale, div_ceil};
use crate::ball::{RealBall, Result};
use crate::high_precision::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
};

/// A common scale for accumulating complex products exactly before rounding.
/// Each unit represents `2^-bits`, including any guard bits chosen by the caller.
pub struct ComplexGrid {
    scale: Scale,
}

/// Integer coefficients of a complex center and an L1 error bound.
///
/// Keep operands on the same [`ComplexGrid`]. An accumulator of unrounded
/// products instead uses the squared scale until [`ComplexGrid::finish_product`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[must_use]
pub struct ComplexGridBall {
    re: BigInt,
    im: BigInt,
    radius: BigInt,
}

impl ComplexGrid {
    /// Constructs a grid with `bits` fractional bits.
    #[must_use]
    pub fn new(bits: u32) -> Self {
        Self {
            scale: Scale::new(bits),
        }
    }

    /// Number of grid units in a nonnegative integer.
    #[must_use]
    pub fn integer_units(&self, n: usize) -> BigInt {
        BigInt::from(n) << self.scale.bits
    }

    /// Multiplicative identity on this grid.
    pub fn identity(&self) -> ComplexGridBall {
        ComplexGridBall::identity(self.scale.bits)
    }

    /// Upper bound in integer units, including any fractional unit.
    #[must_use]
    pub fn units_up(&self, value: &BigRational) -> BigInt {
        div_ceil(&(value.numer() << self.scale.bits), value.denom())
    }

    /// Encloses a rational point without first rounding to a rectangle.
    pub fn point(&self, real: &BigRational, imaginary: &BigRational) -> ComplexGridBall {
        ComplexGridBall::at_point(&self.scale, real, imaginary)
    }

    /// Includes both midpoint rounding and the full L1 radius of a rectangle.
    pub fn enclose(&self, value: &ComplexBall) -> ComplexGridBall {
        ComplexGridBall::on_grid(&self.scale, value.real(), value.imaginary())
    }

    /// Projects the L1 ball onto both axes, rounding each endpoint outward.
    pub fn rectangle(
        &self,
        value: &ComplexGridBall,
        precision: BinaryPrecision,
    ) -> Result<ComplexBall> {
        let (re, im) = value.projections(self.scale.bits, precision)?;
        Ok(ComplexBall::new(re, im))
    }

    /// Rounds the midpoint to nearest and the L1 bound up, accounting for
    /// the rounding error of both components in addition to the input radius.
    pub fn rounded(
        &self,
        value: &ComplexGridBall,
        precision: BinaryPrecision,
    ) -> std::result::Result<(HighPrecisionComplex, HighPrecisionReal), HighPrecisionError> {
        let round = |v: &BigInt| {
            HighPrecisionReal::from_rational(
                &BigRational::new_raw(v.clone(), self.integer_units(1)),
                precision,
            )
        };
        let mid = HighPrecisionComplex::new(round(&value.re)?, round(&value.im)?)?;
        // The rounded midpoint is still representable on the original grid.
        let error = &value.radius
            + (&value.re - self.units_up(&mid.real().to_rational())).abs()
            + (&value.im - self.units_up(&mid.imaginary().to_rational())).abs();
        let ulp = BigInt::one() << self.scale.bits.saturating_sub(precision.bits());
        let radius = round(&(div_ceil(&error, &ulp) * ulp))?;
        Ok((mid, radius))
    }

    /// Rounds the product of two integer coefficients toward positive infinity.
    #[must_use]
    pub fn product_up(&self, a: &BigInt, b: &BigInt) -> BigInt {
        self.reduce_up(a * b)
    }

    /// Rounds a sum of unscaled real products up to the original grid.
    #[must_use]
    pub fn reduce_up(&self, sum: BigInt) -> BigInt {
        self.scale.round_product_up(sum)
    }

    /// Encloses a single product on this grid.
    pub fn product(&self, a: &ComplexGridBall, b: &ComplexGridBall) -> ComplexGridBall {
        let mut product = ComplexGridBall::default();
        product.add_product(a, b);
        self.finish_product(product)
    }

    /// Returns an accumulated dot product to the original grid, charging
    /// discarded bits of both components to the L1 radius.
    pub fn finish_product(&self, product: ComplexGridBall) -> ComplexGridBall {
        product.finish(&self.scale)
    }

    /// Encloses a quotient, or returns `None` if the denominator cannot be
    /// separated from zero. For an approximate quotient `q` and a positive
    /// lower bound on `|b|₂`, `|(a-bq)/b|₁ <= 2 |a-bq|₁ / lower`.
    pub fn quotient(&self, a: &ComplexGridBall, b: &ComplexGridBall) -> Option<ComplexGridBall> {
        ComplexGridBall::quotient(a, b, self.scale.bits)
    }
}

impl ComplexGridBall {
    /// Extends the enclosure by an external L1 error bound in grid units.
    ///
    /// # Panics
    /// Panics if the supplied error bound is negative.
    pub fn widen(&mut self, amount: &BigInt) {
        assert!(!amount.is_negative(), "negative grid error bound");
        self.radius += amount;
    }

    /// Whether this enclosure has a strictly smaller L1 radius on the same grid.
    #[must_use]
    pub fn is_narrower_than(&self, other: &Self) -> bool {
        self.radius < other.radius
    }

    /// Signed lower bound for the Euclidean norm in grid units.
    #[must_use]
    pub fn lower(&self) -> BigInt {
        self.re.abs().max(self.im.abs()) - &self.radius
    }

    /// The exact center, without uncertainty.
    pub fn midpoint(&self) -> Self {
        Self {
            re: self.re.clone(),
            im: self.im.clone(),
            radius: BigInt::zero(),
        }
    }

    /// Upper bound for the L1 norm in grid units.
    #[must_use]
    pub fn norm(&self) -> BigInt {
        self.re.abs() + self.im.abs() + &self.radius
    }

    /// Whether this enclosure consists only of zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero() && self.radius.is_zero()
    }

    /// Reflects the enclosure through the origin.
    pub fn negate(&mut self) {
        self.re = -std::mem::take(&mut self.re);
        self.im = -std::mem::take(&mut self.im);
    }

    /// Reflects the enclosure through the real axis.
    pub fn conjugate(&self) -> Self {
        Self {
            re: self.re.clone(),
            im: -&self.im,
            radius: self.radius.clone(),
        }
    }

    /// Adds another enclosure at the same scale.
    pub fn add(&mut self, rhs: &Self) {
        self.radius += &rhs.radius;
        self.re += &rhs.re;
        self.im += &rhs.im;
    }

    /// Accumulates a product at twice the fractional bit count. Start with
    /// `Self::default()` and call [`ComplexGrid::finish_product`] on the sum.
    pub fn add_product(&mut self, a: &Self, b: &Self) {
        if a.is_zero() || b.is_zero() {
            return;
        }
        self.re += &a.re * &b.re - &a.im * &b.im;
        self.im += &a.re * &b.im + &a.im * &b.re;
        // (a + da)(b + db) - ab = da (b + db) + a db.
        if !a.radius.is_zero() {
            self.radius += &a.radius * b.norm();
        }
        if !b.radius.is_zero() {
            self.radius += &b.radius * (a.re.abs() + a.im.abs());
        }
    }

    /// Scales by an exact nonnegative integer.
    pub fn scaled(&self, multiplier: usize) -> Self {
        Self {
            re: &self.re * multiplier,
            im: &self.im * multiplier,
            radius: &self.radius * multiplier,
        }
    }

    /// Divides by a positive integer, charging both remainders to the radius.
    /// For a dot product use the grid denominator, optionally multiplied by
    /// an additional integer divisor to avoid a second rounding.
    pub fn rescale(self, divisor: &BigInt) -> Self {
        assert!(divisor.is_positive(), "expected a positive divisor");
        if self.is_zero() {
            return self;
        }
        let re = &self.re / divisor;
        let im = &self.im / divisor;
        let lost = (self.re - &re * divisor).abs() + (self.im - &im * divisor).abs();
        Self {
            re,
            im,
            radius: div_ceil(&(self.radius + lost), divisor),
        }
    }

    // The integer kernel takes a scale and coordinates, never a ComplexBall.
    // This lets special-function series stay on the grid until final projection.
    pub(in crate::ball) fn on_grid(scale: &Scale, re: &RealBall, im: &RealBall) -> Self {
        let mut value = Self::at_point(scale, re.midpoint(), im.midpoint());
        for radius in [re.radius(), im.radius()] {
            value.radius += div_ceil(&(radius.numer() << scale.bits), radius.denom());
        }
        value
    }

    fn at_point(scale: &Scale, real: &BigRational, imaginary: &BigRational) -> Self {
        let (re, lost_re) = scale.truncate(real);
        let (im, lost_im) = scale.truncate(imaginary);
        ComplexGridBall {
            re,
            im,
            radius: BigInt::from(u8::from(lost_re) + u8::from(lost_im)),
        }
    }

    pub(in crate::ball) fn projections(
        &self,
        bits: u32,
        precision: BinaryPrecision,
    ) -> Result<(RealBall, RealBall)> {
        let component = |center: &BigInt| {
            RealBall::from_midpoint_radius(
                BigRational::new(center.clone(), BigInt::one() << bits),
                BigRational::new(self.radius.clone(), BigInt::one() << bits),
                precision,
            )
            .map(|ball| ball.rounded(precision))
        };
        Ok((component(&self.re)?, component(&self.im)?))
    }

    pub(in crate::ball) fn identity(bits: u32) -> Self {
        Self {
            re: BigInt::one() << bits,
            ..Self::default()
        }
    }

    pub(in crate::ball) fn finish(self, scale: &Scale) -> Self {
        if self.is_zero() {
            return self;
        }
        let (re, lost_re) = scale.split_product(&self.re);
        let (im, lost_im) = scale.split_product(&self.im);
        ComplexGridBall {
            re,
            im,
            radius: scale.round_product_up(self.radius + lost_re + lost_im),
        }
    }

    pub(in crate::ball) fn quotient(a: &Self, b: &Self, bits: u32) -> Option<Self> {
        let lower = b.lower();
        if !lower.is_positive() {
            return None;
        }
        let norm = &b.re * &b.re + &b.im * &b.im;
        let mut q = ComplexGridBall {
            re: ((&a.re * &b.re + &a.im * &b.im) << bits) / &norm,
            im: ((&a.im * &b.re - &a.re * &b.im) << bits) / norm,
            radius: BigInt::zero(),
        };
        let mut residual = ComplexGridBall::default();
        residual.add_product(b, &q);
        residual.re -= &a.re << bits;
        residual.im -= &a.im << bits;
        residual.radius += &a.radius << bits;
        q.radius = div_ceil(&(residual.norm() * 2), &lower);
        Some(q)
    }
}
