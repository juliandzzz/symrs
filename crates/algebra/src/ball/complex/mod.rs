//! Certified arithmetic on closed Cartesian rectangles in the complex plane.

use super::dyadic::Dyadic;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

use super::{Error, RealBall, Result, check_power_exponent, product_bounds};
use crate::high_precision::{BinaryPrecision, HighPrecisionComplex};

mod elementary;
mod grid;

pub use grid::{ComplexGrid, ComplexGridBall};

/// A complex enclosure represented by independent real and imaginary intervals.
///
/// Each arithmetic result contains every pointwise result for its inputs.
/// Rectangular enclosures can lose correlations between components.
#[derive(Clone, Debug, Eq, PartialEq)]
#[must_use]
pub struct ComplexBall {
    real: RealBall,
    imaginary: RealBall,
}

impl ComplexBall {
    /// Forms a rectangle, preserving both sets of bounds at the higher input precision.
    pub fn new(mut real: RealBall, mut imaginary: RealBall) -> Self {
        let precision = real.common_precision(&imaginary);
        real.precision = precision;
        imaginary.precision = precision;
        Self { real, imaginary }
    }

    /// Embeds a real interval along the real axis.
    pub fn from_real(real: RealBall) -> Self {
        let imaginary = RealBall::zero(real.precision());
        Self { real, imaginary }
    }

    /// Constructs an exact singleton from its rational coordinates.
    pub fn from_rationals(
        real: &BigRational,
        imaginary: &BigRational,
        precision: BinaryPrecision,
    ) -> Self {
        Self::new(
            RealBall::from_rational(real, precision),
            RealBall::from_rational(imaginary, precision),
        )
    }

    /// Encloses exactly the stored binary value, not any value rounded to obtain it.
    pub fn from_high_precision(value: &HighPrecisionComplex) -> Self {
        Self::new(
            RealBall::from_high_precision(value.real()),
            RealBall::from_high_precision(value.imaginary()),
        )
    }

    /// Returns the singleton containing complex zero.
    pub fn zero(precision: BinaryPrecision) -> Self {
        Self::from_real(RealBall::zero(precision))
    }

    /// Returns the singleton containing complex one.
    pub fn one(precision: BinaryPrecision) -> Self {
        Self::from_real(RealBall::one(precision))
    }

    /// Returns the real projection.
    pub const fn real(&self) -> &RealBall {
        &self.real
    }

    /// Returns the imaginary projection.
    pub const fn imaginary(&self) -> &RealBall {
        &self.imaginary
    }

    /// Returns the common fractional precision used for directed rounding.
    pub fn precision(&self) -> BinaryPrecision {
        self.real.precision()
    }

    /// Rounds both projections outward at the specified fractional precision.
    pub fn rounded(&self, precision: BinaryPrecision) -> Self {
        Self::new(
            self.real.rounded(precision),
            self.imaginary.rounded(precision),
        )
    }

    /// Returns the rectangle center as a pair of rational coordinates.
    pub fn midpoint(&self) -> (&BigRational, &BigRational) {
        (self.real.midpoint(), self.imaginary.midpoint())
    }

    /// Returns the exact range of squared moduli, without rounding away positive lower bounds.
    pub fn norm_squared(&self) -> RealBall {
        let (x_lo, x_hi) = squared_bounds(&self.real);
        let (y_lo, y_hi) = squared_bounds(&self.imaginary);
        RealBall::ordered_bounds(x_lo + y_lo, x_hi + y_hi, self.precision())
    }

    /// Encloses the range of moduli.
    pub fn abs(&self) -> RealBall {
        let squared = self.norm_squared();
        RealBall::nonnegative_root(&squared.lower(), &squared.upper(), self.precision())
    }

    /// Encloses the Euclidean diameter (the length of the rectangle diagonal).
    pub fn diameter(&self) -> RealBall {
        let real_width = self.real.width();
        let imaginary_width = self.imaginary.width();
        let squared = &real_width * &real_width + &imaginary_width * &imaginary_width;
        RealBall::nonnegative_root(&squared, &squared, self.precision())
    }

    /// Returns whether the rectangle contains the given point.
    pub fn contains(&self, real: &BigRational, imaginary: &BigRational) -> bool {
        self.real.contains(real) && self.imaginary.contains(imaginary)
    }

    /// Returns whether the rectangle contains the origin.
    pub fn contains_zero(&self) -> bool {
        self.real.contains_zero() && self.imaginary.contains_zero()
    }

    /// Returns whether the rectangle is a singleton.
    pub fn is_exact(&self) -> bool {
        self.real.radius().is_zero() && self.imaginary.radius().is_zero()
    }

    /// Returns whether the only enclosed point is zero.
    pub fn is_zero(&self) -> bool {
        self.is_exact() && self.contains_zero()
    }

    /// Returns whether all enclosed points are real.
    pub fn is_real(&self) -> bool {
        self.imaginary.radius().is_zero() && self.imaginary.midpoint().is_zero()
    }

    pub(super) fn into_real(self) -> Result<RealBall> {
        if !self.is_real() {
            return Err(Error::NoCertificate);
        }
        Ok(self.real)
    }

    /// Returns whether this rectangle contains the entire other rectangle.
    pub fn encloses(&self, other: &Self) -> bool {
        self.real.encloses(&other.real) && self.imaginary.encloses(&other.imaginary)
    }

    /// Returns whether the other rectangle lies strictly in this rectangle's interior.
    pub fn strictly_encloses(&self, other: &Self) -> bool {
        self.real.strictly_encloses(&other.real)
            && self.imaginary.strictly_encloses(&other.imaginary)
    }

    /// Returns whether the rectangles have no point in common.
    pub fn disjoint(&self, other: &Self) -> bool {
        self.real.disjoint(&other.real) || self.imaginary.disjoint(&other.imaginary)
    }

    /// Returns whether the rectangles share a point, including on their boundaries.
    pub fn overlaps(&self, other: &Self) -> bool {
        !self.disjoint(other)
    }

    /// Returns the smallest rectangle enclosing both inputs.
    pub fn hull(&self, other: &Self) -> Self {
        Self::new(
            self.real.hull(&other.real),
            self.imaginary.hull(&other.imaginary),
        )
    }

    /// Returns the exact intersection, or `None` if the rectangles are disjoint.
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        Some(Self::new(
            self.real.intersect(&other.real)?,
            self.imaginary.intersect(&other.imaginary)?,
        ))
    }

    /// Reflects the rectangle through the origin.
    pub fn neg(&self) -> Self {
        Self::new(self.real.neg(), self.imaginary.neg())
    }

    /// Reflects the rectangle through the real axis.
    pub fn conjugate(&self) -> Self {
        Self::new(self.real.clone(), self.imaginary.neg())
    }

    /// Encloses the sum at the higher input precision.
    pub fn add(&self, other: &Self) -> Self {
        Self::new(
            self.real.add(&other.real),
            self.imaginary.add(&other.imaginary),
        )
    }

    /// Encloses the difference at the higher input precision.
    pub fn sub(&self, other: &Self) -> Self {
        Self::new(
            self.real.sub(&other.real),
            self.imaginary.sub(&other.imaginary),
        )
    }

    /// Encloses the product at the higher input precision.
    pub fn mul(&self, other: &Self) -> Self {
        let exact = self.exact_mul(other);
        exact.rounded(exact.precision())
    }

    /// Encloses the quotient; a denominator containing the origin is a domain error.
    pub fn div(&self, other: &Self) -> Result<Self> {
        let denominator = other.nonzero_norm_squared()?;
        let numerator = self.exact_mul(&other.conjugate());
        Ok(Self::new(
            numerator.real.div(&denominator)?,
            numerator.imaginary.div(&denominator)?,
        ))
    }

    /// Encloses the reciprocal; a rectangle containing the origin is a domain error.
    pub fn recip(&self) -> Result<Self> {
        let denominator = self.nonzero_norm_squared()?;
        Ok(Self::new(
            self.real.div(&denominator)?,
            self.imaginary.neg().div(&denominator)?,
        ))
    }

    /// Encloses the square, using each component's correlated real square.
    pub fn square(&self) -> Self {
        let precision = self.precision();
        let (x_lo, x_hi) = squared_bounds(&self.real);
        let (y_lo, y_hi) = squared_bounds(&self.imaginary);
        let (xy_lo, xy_hi) = multiplied_bounds(&self.real, &self.imaginary);
        let two = BigInt::from(2);
        Self {
            real: RealBall::outround(x_lo - y_hi, x_hi - y_lo, precision),
            imaginary: RealBall::outround(xy_lo * &two, xy_hi * two, precision),
        }
    }

    /// Encloses an unsigned integer power. The zeroth power is one.
    ///
    /// # Panics
    /// Panics on resource limits. Use [`Self::checked_pow_u32`] for untrusted inputs.
    #[track_caller]
    pub fn pow_u32(&self, exponent: u32) -> Self {
        self.checked_pow_u32(exponent)
            .expect("ball power exceeds resource limits")
    }

    /// Encloses an unsigned power, treating the zeroth power as one.
    ///
    /// # Errors
    /// Returns [`Error::Limit`] for oversized rational components or exponents,
    /// using the same limits as [`RealBall::checked_pow_u32`]. Exact zero and
    /// the Gaussian units support every exponent.
    pub fn checked_pow_u32(&self, mut exponent: u32) -> Result<Self> {
        if exponent == 0 {
            return Ok(Self::one(self.precision()));
        }
        self.check_power_size()?;
        check_power_exponent(exponent, &[&self.real, &self.imaginary])?;
        let mut base = self.clone();
        while exponent & 1 == 0 {
            base = base.square();
            base.check_power_size()?;
            exponent >>= 1;
        }
        let mut result = base.clone();
        while exponent > 1 {
            exponent >>= 1;
            base = base.square();
            base.check_power_size()?;
            if exponent & 1 != 0 {
                result = result.mul(&base);
                result.check_power_size()?;
            }
        }
        Ok(result)
    }

    /// Encloses a signed power with the limits of [`Self::checked_pow_u32`].
    /// Negative powers require the origin to be excluded.
    pub fn pow_i32(&self, exponent: i32) -> Result<Self> {
        let magnitude = exponent.unsigned_abs();
        if exponent.is_negative() {
            self.check_power_size()?;
            self.recip()?.checked_pow_u32(magnitude)
        } else {
            self.checked_pow_u32(magnitude)
        }
    }

    /// Encloses the pointwise principal square root of the entire rectangle.
    ///
    /// On the negative real axis the root has positive imaginary part. If the
    /// rectangle meets this cut from below, the enclosure includes both the
    /// values on the cut and those approaching it from below.
    pub fn sqrt(&self) -> Self {
        let precision = self.precision();
        let (x_lo, x_hi) = (self.real.lower(), self.real.upper());
        let (y_lo, y_hi) = (self.imaginary.lower(), self.imaginary.upper());
        let abs_y = self.imaginary.abs();
        let real = RealBall::ordered_bounds(
            sqrt_component_bound(&x_lo, &abs_y.lower(), precision, false),
            sqrt_component_bound(&x_hi, &abs_y.upper(), precision, true),
            precision,
        );
        let reflected_lo = -x_hi;
        let reflected_hi = -x_lo;
        let (imag_lo, imag_hi) = if y_lo.is_negative() {
            let lo = -sqrt_component_bound(&reflected_hi, &y_lo, precision, true);
            let hi = if y_hi.is_negative() {
                -sqrt_component_bound(&reflected_lo, &y_hi, precision, false)
            } else {
                sqrt_component_bound(&reflected_hi, &y_hi, precision, true)
            };
            (lo, hi)
        } else {
            (
                sqrt_component_bound(&reflected_lo, &y_lo, precision, false),
                sqrt_component_bound(&reflected_hi, &y_hi, precision, true),
            )
        };
        Self {
            real,
            imaginary: RealBall::ordered_bounds(imag_lo, imag_hi, precision),
        }
    }

    // Re-embedding, not rounding: a tiny gap from a pole or cut must survive.
    pub(super) fn lifted(&self, p: BinaryPrecision) -> Self {
        Self::new(self.real().lift(p), self.imaginary().lift(p))
    }

    pub(super) fn translated(&self, offset: impl Into<BigInt>) -> Self {
        let k = offset.into();
        let real = RealBall::ordered_bounds(
            self.real().lower() + &k,
            self.real().upper() + k,
            self.precision(),
        );
        Self::new(real, self.imaginary().clone())
    }

    pub(super) fn divided_by(&self, n: impl Into<BigInt>) -> Result<Self> {
        let n = n.into();
        Ok(Self::new(
            self.real().div_int(n.clone())?,
            self.imaginary().div_int(n)?,
        ))
    }

    // An absolute tail bound applies separately to the two projections.
    pub(super) fn with_tail(&self, bound: &BigRational, real: bool) -> Self {
        let error = RealBall::from_rational(bound, self.precision());
        let re = self.real().widen(&error);
        if real {
            Self::from_real(re)
        } else {
            Self::new(re, self.imaginary().widen(&error))
        }
    }

    pub(super) fn check_power_size(&self) -> Result<()> {
        self.real.check_power_size()?;
        self.imaginary.check_power_size()
    }

    fn exact_mul(&self, other: &Self) -> Self {
        let precision = self.real.common_precision(&other.real);
        let (ac_lo, ac_hi) = multiplied_bounds(&self.real, &other.real);
        let (bd_lo, bd_hi) = multiplied_bounds(&self.imaginary, &other.imaginary);
        let (ad_lo, ad_hi) = multiplied_bounds(&self.real, &other.imaginary);
        let (bc_lo, bc_hi) = multiplied_bounds(&self.imaginary, &other.real);
        Self {
            real: RealBall::ordered_bounds(ac_lo - bd_hi, ac_hi - bd_lo, precision),
            imaginary: RealBall::ordered_bounds(ad_lo + bc_lo, ad_hi + bc_hi, precision),
        }
    }

    fn nonzero_norm_squared(&self) -> Result<RealBall> {
        if self.contains_zero() {
            return Err(Error::Domain("complex denominator contains zero"));
        }
        Ok(self.norm_squared())
    }
}

impl From<RealBall> for ComplexBall {
    fn from(value: RealBall) -> Self {
        Self::from_real(value)
    }
}

impl From<&HighPrecisionComplex> for ComplexBall {
    fn from(value: &HighPrecisionComplex) -> Self {
        Self::from_high_precision(value)
    }
}

fn multiplied_bounds(left: &RealBall, right: &RealBall) -> (BigRational, BigRational) {
    product_bounds(left.lower(), left.upper(), right.lower(), right.upper())
}

fn squared_bounds(value: &RealBall) -> (BigRational, BigRational) {
    let abs = value.abs();
    let (lo, hi) = (abs.lower(), abs.upper());
    (&lo * &lo, &hi * &hi)
}

// The positive component sqrt((hypot(x, y) + x)/2) increases with x and |y|.
// Use 2p fractional bits for the inner radical to retain p bits even near cancellation.
fn sqrt_component_bound(
    x: &BigRational,
    y: &BigRational,
    precision: BinaryPrecision,
    up: bool,
) -> BigRational {
    let bits = u64::from(precision.bits());
    let zero = BigRational::zero();
    if y.is_zero() {
        return Dyadic::sqrt_bound(x.max(&zero), bits, up);
    }
    let modulus = Dyadic::sqrt_bound(&(x * x + y * y), 2 * bits, up);
    let radicand = ((modulus + x) / BigInt::from(2)).max(zero);
    Dyadic::sqrt_bound(&radicand, bits, up)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::high_precision::HighPrecisionReal;
    use num_traits::One;

    fn rational(numerator: i32, denominator: i32) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn integer(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn precision(bits: u32) -> BinaryPrecision {
        BinaryPrecision::new(bits).unwrap()
    }

    fn rect(re: (i32, i32), im: (i32, i32), p: BinaryPrecision) -> ComplexBall {
        ComplexBall::new(
            RealBall::from_bounds(integer(re.0), integer(re.1), p).unwrap(),
            RealBall::from_bounds(integer(im.0), integer(im.1), p).unwrap(),
        )
    }

    #[test]
    fn conversions_preserve_exact_represented_values() {
        let re = rational(1, 3);
        let im = rational(-2, 5);
        let p = precision(4);
        let ball = ComplexBall::new(
            RealBall::from_rational(&re, precision(16)),
            RealBall::from_rational(&im, p),
        );
        assert!(ball.is_exact());
        assert_eq!(ball.midpoint(), (&re, &im));
        assert_eq!(ball.real().precision(), precision(16));
        assert_eq!(ball.imaginary().precision(), precision(16));
        assert!(!ball.rounded(p).is_exact());
        assert!(ball.rounded(p).encloses(&ball));

        let value = HighPrecisionComplex::new(
            HighPrecisionReal::from_rational(&re, p).unwrap(),
            HighPrecisionReal::from_rational(&im, p).unwrap(),
        )
        .unwrap();
        let represented = ComplexBall::from(&value);
        assert!(represented.is_exact());
        assert_eq!(
            represented.midpoint(),
            (
                &value.real().to_rational(),
                &value.imaginary().to_rational()
            )
        );
        assert_ne!(represented.midpoint(), (&re, &im));
    }

    #[test]
    fn rectangular_set_operations_include_touching_edges() {
        let p = precision(8);
        let left = rect((0, 3), (0, 4), p);
        let right = rect((3, 5), (1, 3), p);
        let above = rect((0, 3), (5, 6), p);
        let interior = rect((1, 2), (1, 2), p);
        assert!(left.overlaps(&right));
        assert!(left.disjoint(&above));
        assert_eq!(left.intersect(&right), Some(rect((3, 3), (1, 3), p)));
        assert!(left.intersect(&above).is_none());
        assert_eq!(left.hull(&right), rect((0, 5), (0, 4), p));
        assert!(left.strictly_encloses(&interior));
        assert!(!left.strictly_encloses(&left.intersect(&right).unwrap()));
        assert!(left.contains_zero());
        assert!(!left.is_zero());
        assert!(ComplexBall::zero(p).is_zero());
        assert!(ComplexBall::one(p).is_real());

        assert_eq!(left.diameter(), RealBall::from_rational(&integer(5), p));
        assert_eq!(
            left.norm_squared(),
            RealBall::from_bounds(integer(0), integer(25), p).unwrap()
        );
        assert_eq!(
            left.abs(),
            RealBall::from_bounds(integer(0), integer(5), p).unwrap()
        );
    }

    #[test]
    fn arithmetic_contains_exact_pointwise_samples() {
        let lhs = rect((-2, 1), (-1, 1), precision(8));
        let rhs = rect((-1, 1), (1, 2), precision(5));
        let add = lhs.add(&rhs);
        let sub = lhs.sub(&rhs);
        let mul = lhs.mul(&rhs);
        let div = lhs.div(&rhs).unwrap();
        let square = lhs.square();
        let conjugate = lhs.conjugate();
        let neg = lhs.neg();
        for result in [&add, &sub, &mul, &div] {
            assert_eq!(result.precision(), lhs.precision());
        }
        for a in [-4, -1, 2].map(|n| rational(n, 2)) {
            for b in [-2, 0, 2].map(|n| rational(n, 2)) {
                assert!(square.contains(&(&a * &a - &b * &b), &(integer(2) * &a * &b)));
                assert!(conjugate.contains(&a, &(-&b)));
                assert!(neg.contains(&(-&a), &(-&b)));
                for c in [-2, 1, 2].map(|n| rational(n, 2)) {
                    for d in [2, 3, 4].map(|n| rational(n, 2)) {
                        let norm_sq = &c * &c + &d * &d;
                        assert!(add.contains(&(&a + &c), &(&b + &d)));
                        assert!(sub.contains(&(&a - &c), &(&b - &d)));
                        assert!(mul.contains(&(&a * &c - &b * &d), &(&a * &d + &b * &c)));
                        assert!(div.contains(
                            &((&a * &c + &b * &d) / &norm_sq),
                            &((&b * &c - &a * &d) / &norm_sq),
                        ));
                    }
                }
            }
        }
        assert!(matches!(lhs.recip(), Err(Error::Domain(_))));
        assert!(matches!(rhs.div(&lhs), Err(Error::Domain(_))));
        assert!(matches!(lhs.pow_i32(-1), Err(Error::Domain(_))));
    }

    #[test]
    fn division_does_not_round_a_nonzero_denominator_or_its_numerator_to_the_grid() {
        let p = precision(4);
        let tiny = rational(1, 1 << 20);
        let point = ComplexBall::from_rationals(&tiny, &tiny, p);
        assert!(point.norm_squared().is_strictly_positive());
        assert_eq!(point.div(&point).unwrap(), ComplexBall::one(p));
        assert_eq!(
            point.recip().unwrap(),
            ComplexBall::from_rationals(&integer(1 << 19), &integer(-(1 << 19)), p),
        );

        let wide = ComplexBall::new(
            rect((-1, 1), (0, 0), p).real().clone(),
            RealBall::from_rational(&tiny, p),
        );
        assert!(wide.real().contains_zero());
        assert!(!wide.contains_zero());
        assert!(
            wide.recip()
                .unwrap()
                .contains(&integer(0), &integer(-(1 << 20)))
        );
    }

    #[test]
    fn integer_powers_cover_all_exponent_bits() {
        let p = precision(8);
        let i = rect((0, 0), (1, 1), p);
        let z = rect((1, 1), (1, 1), p);
        assert_eq!(ComplexBall::zero(p).pow_u32(0), ComplexBall::one(p));
        assert_eq!(i.pow_i32(i32::MIN).unwrap(), ComplexBall::one(p));
        assert_eq!(i.pow_u32(7), i.neg());
        assert_eq!(z.pow_u32(6), rect((0, 0), (-8, -8), p));
        assert_eq!(
            z.pow_i32(-2).unwrap(),
            ComplexBall::from_rationals(&integer(0), &rational(-1, 2), p)
        );
    }

    #[test]
    fn principal_sqrt_includes_the_upper_cut_and_lower_approach() {
        let p = precision(14);
        assert_eq!(rect((3, 3), (4, 4), p).sqrt(), rect((2, 2), (1, 1), p));
        assert_eq!(rect((0, 0), (0, 0), p).sqrt(), ComplexBall::zero(p));
        let cut = rect((-9, -4), (0, 0), p);
        assert_eq!(cut.sqrt(), rect((0, 0), (2, 3), p));
        let touches = rect((-9, -4), (-1, 0), p).sqrt();
        assert!(touches.contains(&integer(0), &integer(3)));
        assert!(touches.contains(&rational(1, 10), &rational(-5, 2)));
        let crosses = rect((-9, -4), (-1, 1), p).sqrt();
        assert!(crosses.encloses(&touches));
        assert!(crosses.contains(&rational(1, 10), &rational(5, 2)));
        let below = rect((-9, -4), (-2, -1), p).sqrt();
        assert!(below.imaginary().is_strictly_negative());
        assert!(below.real().is_strictly_positive());
    }

    #[test]
    fn principal_sqrt_keeps_precision_at_cancellation() {
        let p = precision(12);
        let point = ComplexBall::from_rationals(&integer(-4), &rational(1, 1 << 20), p);
        let root = point.sqrt();
        assert_eq!(root.real().lower(), integer(0));
        assert_eq!(root.real().upper(), rational(1, 1 << p.bits()));
        assert!(root.square().encloses(&point));
    }

    #[test]
    fn grid_accumulates_subunit_products_before_rounding() {
        let grid = ComplexGrid::new(4);
        let x = grid.point(&rational(1, 16), &rational(-1, 16));
        let y = x.conjugate();
        assert_eq!(grid.product(&x, &y).norm(), BigInt::one());
        let mut dot = ComplexGridBall::default();
        for _ in 0..8 {
            dot.add_product(&x, &y);
        }
        assert_eq!(
            grid.finish_product(dot),
            grid.point(&rational(1, 16), &integer(0))
        );
    }

    #[test]
    fn grid_binary_rescaling_matches_integer_division_across_limb_boundaries() {
        for bits in [4, 63, 64, 65, 4096] {
            let grid = ComplexGrid::new(bits);
            let x = grid.point(&rational(-2, 3), &rational(7, 5));
            let y = grid.point(&rational(11, 13), &rational(5, 7));
            let mut product = ComplexGridBall::default();
            product.add_product(&x, &y);
            assert_eq!(
                grid.finish_product(product.clone()),
                product.rescale(&grid.integer_units(1))
            );
        }
    }

    #[test]
    fn grid_rounding_includes_both_components_and_input_uncertainty() {
        let grid = ComplexGrid::new(8);
        let p = precision(4);
        let input = ComplexBall::new(
            RealBall::from_midpoint_radius(rational(-1, 32), rational(1, 512), p).unwrap(),
            RealBall::from_midpoint_radius(rational(3, 32), rational(1, 512), p).unwrap(),
        );
        let ball = grid.enclose(&input);
        assert!(grid.rectangle(&ball, p).unwrap().encloses(&input));
        let (mid, radius) = grid.rounded(&ball, p).unwrap();
        assert_eq!(mid.real().to_rational(), integer(0));
        assert_eq!(mid.imaginary().to_rational(), rational(1, 8));
        assert_eq!(radius.to_rational(), rational(1, 8));
        let (_, finer_radius) = grid.rounded(&ball, precision(16)).unwrap();
        assert_eq!(finer_radius.to_rational(), rational(1, 128));
    }

    #[test]
    fn grid_encloses_nondyadic_products_and_quotients() {
        let grid = ComplexGrid::new(9);
        let p = precision(64);
        let a = ComplexBall::from_rationals(&rational(-1, 3), &rational(2, 5), p);
        let b = ComplexBall::from_rationals(&rational(3, 2), &rational(-7, 9), p);
        let x = grid.enclose(&a);
        let y = grid.enclose(&b);
        let product = grid.product(&x, &y);
        let quotient = grid.quotient(&x, &y).unwrap();
        assert!(grid.rectangle(&product, p).unwrap().encloses(&a.mul(&b)));
        assert!(
            grid.rectangle(&quotient, p)
                .unwrap()
                .encloses(&a.div(&b).unwrap())
        );
        let tiny = grid.point(&rational(-1, 1024), &integer(0));
        assert!(grid.quotient(&x, &tiny).is_none());
    }
}
