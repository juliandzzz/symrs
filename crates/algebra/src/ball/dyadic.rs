//! Shared fixed-point arithmetic for real intervals and complex enclosures.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{Error, RealBall, Result};
use crate::high_precision::BinaryPrecision;

pub(super) const GUARD_BITS: u32 = 32;

// A nearby pole or cut amplifies errors by up to 1/gap. At the backend
// ceiling the radius, not an unverified accuracy claim, records guard loss.
pub(super) fn working_precision(
    p: BinaryPrecision,
    growth: u64,
    gap: &BigRational,
) -> BinaryPrecision {
    let pole_bits = gap.denom().bits().saturating_sub(gap.numer().bits());
    let bits = u64::from(p.bits())
        .saturating_add(u64::from(GUARD_BITS))
        .saturating_add(growth)
        .saturating_add(pole_bits);
    let upper = u64::from(crate::high_precision::MAX_BINARY_PRECISION_BITS);
    BinaryPrecision::new(bits.min(upper) as u32).unwrap_or(p)
}

pub(super) fn unit(p: BinaryPrecision) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::one() << p.bits())
}

/// Interval coefficients on a shared grid of unit 2^-bits; only exact integer operations are used.
pub(crate) struct Scale {
    pub(crate) bits: u32,
    one: BigInt,
    mask: BigInt,
}

impl Scale {
    pub(crate) fn new(bits: u32) -> Self {
        let one = BigInt::one() << bits;
        let mask = &one - 1_u32;
        Self { bits, one, mask }
    }

    /// Truncate toward zero, returning the discarded magnitude in product units.
    pub(super) fn split_product(&self, value: &BigInt) -> (BigInt, BigInt) {
        let center = BigInt::from_biguint(value.sign(), value.magnitude() >> self.bits);
        let lost = BigInt::from(value.magnitude() & self.mask.magnitude());
        (center, lost)
    }

    pub(super) fn round_product_up(&self, product: BigInt) -> BigInt {
        (product + &self.mask) >> self.bits
    }

    pub(super) fn one(&self) -> Dyadic {
        Dyadic::point(self.one.clone())
    }

    pub(super) fn unit_range(&self) -> Dyadic {
        Dyadic {
            lo: -&self.one,
            hi: self.one.clone(),
        }
    }

    pub(super) fn within_unit(&self, coefficient: &BigInt) -> bool {
        coefficient.magnitude() <= self.one.magnitude()
    }

    /// Truncate toward zero and report whether a fractional grid unit was lost.
    pub(super) fn truncate(&self, value: &BigRational) -> (BigInt, bool) {
        let numerator = value.numer() << self.bits;
        let center = &numerator / value.denom();
        let inexact = &center * value.denom() != numerator;
        (center, inexact)
    }

    pub(crate) fn enclose_rational(&self, value: &BigRational) -> Dyadic {
        let (center, inexact) = self.truncate(value);
        if !inexact {
            return Dyadic::point(center);
        }
        if value.is_negative() {
            Dyadic {
                lo: &center - 1,
                hi: center,
            }
        } else {
            Dyadic {
                lo: center.clone(),
                hi: center + 1,
            }
        }
    }

    /// The caller bounds the omitted tail by one ulp. Division toward zero
    /// costs less than one additional ulp, independent of the numerator sign.
    pub(super) fn series(&self, sum: BigInt, denominator: &BigInt) -> Fixed {
        debug_assert!(denominator.is_positive());
        Fixed::exact((sum << self.bits) / denominator).widen(2)
    }

    pub(super) fn positive_reciprocal(&self, value: &Dyadic) -> Dyadic {
        debug_assert!(value.lo.is_positive());
        let square = &self.one << self.bits;
        Dyadic {
            lo: &square / &value.hi,
            hi: div_ceil(&square, &value.lo),
        }
    }

    pub(super) fn product(&self, lhs: &Fixed, rhs: &Fixed) -> Fixed {
        let (center, lost) = self.split_product(&(&lhs.center * &rhs.center));
        let error = lhs.center.abs() * &rhs.ulps
            + rhs.center.abs() * &lhs.ulps
            + &lhs.ulps * &rhs.ulps
            + lost;
        Fixed {
            center,
            ulps: self.round_product_up(error),
        }
    }

    pub(crate) fn mul(&self, lhs: &Dyadic, rhs: &Dyadic) -> Dyadic {
        if !lhs.lo.is_negative() && !rhs.lo.is_negative() {
            return self.mul_nonnegative(lhs, rhs);
        }
        let products = [
            &lhs.lo * &rhs.lo,
            &lhs.lo * &rhs.hi,
            &lhs.hi * &rhs.lo,
            &lhs.hi * &rhs.hi,
        ];
        Dyadic {
            lo: products.iter().min().expect("four products") >> self.bits,
            hi: self.round_product_up(products.into_iter().max().expect("four products")),
        }
    }

    pub(super) fn mul_nonnegative(&self, lhs: &Dyadic, rhs: &Dyadic) -> Dyadic {
        debug_assert!(!lhs.lo.is_negative() && !rhs.lo.is_negative());
        Dyadic {
            lo: (&lhs.lo * &rhs.lo) >> self.bits,
            hi: self.round_product_up(&lhs.hi * &rhs.hi),
        }
    }
}

/// Midpoint and absolute error count in units of the working grid. Unlike
/// the midpoint, the error is normally only a few machine words.
pub(super) struct Fixed {
    center: BigInt,
    ulps: BigInt,
}

impl Fixed {
    pub(super) fn exact(center: BigInt) -> Self {
        Self {
            center,
            ulps: BigInt::zero(),
        }
    }

    pub(super) fn add(self, rhs: Self) -> Self {
        Self {
            center: self.center + rhs.center,
            ulps: self.ulps + rhs.ulps,
        }
    }

    pub(super) fn sub(self, rhs: Self) -> Self {
        Self {
            center: self.center - rhs.center,
            ulps: self.ulps + rhs.ulps,
        }
    }

    pub(super) fn widen(mut self, count: u32) -> Self {
        self.ulps += count;
        self
    }

    pub(super) fn bounds(self) -> Dyadic {
        Dyadic {
            lo: &self.center - &self.ulps,
            hi: self.center + self.ulps,
        }
    }
}

impl RealBall {
    pub(super) fn from_dyadic(
        scale: &Scale,
        value: Dyadic,
        precision: BinaryPrecision,
    ) -> Result<Self> {
        if value.hi < value.lo {
            return Err(Error::InvalidBounds);
        }
        let shift = scale
            .bits
            .checked_sub(precision.bits())
            .ok_or(Error::Limit("dyadic scale"))?;
        Ok(Self::at_grid(value.downshift(shift), precision))
    }

    pub(super) fn nonnegative_root(
        lo: &BigRational,
        hi: &BigRational,
        precision: BinaryPrecision,
    ) -> Self {
        let bits = u64::from(precision.bits());
        let mut roots = Dyadic::sqrt_point(lo, bits);
        if !super::cmp_rational(lo, hi).is_eq() {
            roots.hi = Dyadic::sqrt_point(hi, bits).hi;
        }
        Self::at_grid(roots, precision)
    }

    fn at_grid(Dyadic { lo, hi }: Dyadic, precision: BinaryPrecision) -> Self {
        let bits = u64::from(precision.bits()) + 1;
        Self {
            midpoint: binary_rational(&lo + &hi, bits),
            radius: binary_rational(hi - lo, bits),
            precision,
        }
    }
}

fn binary_rational(coefficient: BigInt, bits: u64) -> BigRational {
    // The only common factor with the denominator is a power of two.
    let shift = coefficient.trailing_zeros().unwrap_or(bits).min(bits);
    BigRational::new_raw(coefficient >> shift, BigInt::one() << (bits - shift))
}

#[derive(Clone)]
pub(crate) struct Dyadic {
    pub(crate) lo: BigInt,
    pub(crate) hi: BigInt,
}

impl Dyadic {
    // floor(sqrt(floor(2^(2p) x))) is the lower endpoint in grid units.
    // A dyadic denominator needs only a shift. Preserve discarded bits to
    // distinguish an exact square from a point just above it.
    pub(super) fn sqrt_point(x: &BigRational, bits: u64) -> Self {
        debug_assert!(!x.is_negative());
        let shift = 2 * bits;
        let n = x.numer();
        let d = x.denom();
        let exponent = d.bits() - 1;
        let (radicand, lost) = if d.trailing_zeros() == Some(exponent) {
            if shift >= exponent {
                (n << (shift - exponent), false)
            } else {
                let k = exponent - shift;
                (n >> k, n.trailing_zeros().is_some_and(|v| v < k))
            }
        } else {
            let scaled = n << shift;
            let quotient = &scaled / d;
            let lost = &quotient * d != scaled;
            (quotient, lost)
        };
        let lo = radicand.sqrt();
        let hi = if lost || &lo * &lo < radicand {
            &lo + 1
        } else {
            lo.clone()
        };
        Self { lo, hi }
    }

    pub(super) fn sqrt_bound(x: &BigRational, bits: u64, up: bool) -> BigRational {
        let roots = Self::sqrt_point(x, bits);
        binary_rational(if up { roots.hi } else { roots.lo }, bits)
    }

    pub(crate) fn point(value: BigInt) -> Self {
        Self {
            lo: value.clone(),
            hi: value,
        }
    }

    pub(super) fn downshift(self, shift: u32) -> Self {
        let mask = (BigInt::one() << shift) - 1_u32;
        Self {
            lo: self.lo >> shift,
            hi: (self.hi + mask) >> shift,
        }
    }

    pub(crate) fn add(self, rhs: Self) -> Self {
        Self {
            lo: self.lo + rhs.lo,
            hi: self.hi + rhs.hi,
        }
    }

    pub(crate) fn sub(self, rhs: Self) -> Self {
        self.add(rhs.negated())
    }

    pub(super) fn negated(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    pub(super) fn widen(self, amount: &BigInt) -> Self {
        Self {
            lo: self.lo - amount,
            hi: self.hi + amount,
        }
    }

    pub(crate) fn mul_integer(&self, integer: &BigInt) -> Self {
        if integer.is_negative() {
            Self {
                lo: &self.hi * integer,
                hi: &self.lo * integer,
            }
        } else {
            Self {
                lo: &self.lo * integer,
                hi: &self.hi * integer,
            }
        }
    }

    pub(super) fn div_u32_nonnegative(&self, divisor: u32) -> Self {
        debug_assert!(!self.lo.is_negative());
        Self {
            lo: &self.lo / divisor,
            hi: (&self.hi + (divisor - 1)) / divisor,
        }
    }
}

pub(crate) fn div_floor(numerator: &BigInt, positive_divisor: &BigInt) -> BigInt {
    let quotient = numerator / positive_divisor;
    if numerator.is_negative() && &quotient * positive_divisor != *numerator {
        quotient - 1_u32
    } else {
        quotient
    }
}

/// Returns the ceiling of a signed numerator divided by a positive integer.
///
/// # Panics
/// Panics if `positive_divisor` is not strictly positive.
#[must_use]
pub fn div_ceil(numerator: &BigInt, positive_divisor: &BigInt) -> BigInt {
    assert!(
        positive_divisor.is_positive(),
        "expected a positive divisor"
    );
    if numerator.is_zero() {
        BigInt::zero()
    } else if numerator.is_negative() {
        numerator / positive_divisor
    } else {
        (numerator - 1_u32) / positive_divisor + 1_u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_product_contains_every_corner_and_canonicalizes_the_grid() {
        let scale = Scale::new(5);
        let p = BinaryPrecision::new(3).unwrap();
        for left in [-59, -1, 0, 7, 81] {
            let a = Fixed::exact(left.into()).widen(3);
            for right in [-40, 0, 2, 66] {
                let b = Fixed::exact(right.into()).widen(5);
                let interval = scale.product(&a, &b).bounds();
                let ball = RealBall::from_dyadic(&scale, interval, p).unwrap();
                for x in [left - 3, left + 3] {
                    for y in [right - 5, right + 5] {
                        assert!(ball.contains(&BigRational::new(BigInt::from(x * y), 1024.into())));
                    }
                }
                for value in [ball.midpoint(), ball.radius()] {
                    let normalized = BigRational::new(value.numer().clone(), value.denom().clone());
                    assert_eq!(value.numer(), normalized.numer());
                    assert_eq!(value.denom(), normalized.denom());
                }
            }
        }
    }

    #[test]
    fn signed_ceiling_and_grid_bounds_are_directed() {
        let scale = Scale::new(3);
        for numerator in [-11, -9, -1, 0, 1, 9, 11] {
            let value = BigRational::new(numerator.into(), 3.into());
            assert_eq!(
                div_ceil(value.numer(), value.denom()),
                value.ceil().to_integer()
            );
            let interval = scale.enclose_rational(&value);
            let units = &value * BigInt::from(8);
            assert_eq!(interval.lo, units.floor().to_integer());
            assert_eq!(interval.hi, units.ceil().to_integer());
        }
    }

    #[test]
    #[should_panic(expected = "expected a positive divisor")]
    fn ceiling_rejects_nonpositive_divisors_even_for_zero() {
        let _ = div_ceil(&BigInt::zero(), &BigInt::from(-1));
    }
}
