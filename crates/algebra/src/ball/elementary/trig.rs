//! Quadrant reduction and range evaluation for sine and cosine.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::Monotonicity::{Decreasing, Increasing};
use super::{
    Dyadic, Scale, burst, div_ceil, div_floor, magnitude_upper_exponent, pi_fixed, working_scale,
};
use crate::ball::{Error, RealBall, Result};
use crate::high_precision::{BinaryPrecision, MAX_NUMERIC_MAGNITUDE_BITS};

impl RealBall {
    /// Encloses the sine range, including any interior extrema.
    pub fn sin(&self) -> Result<Self> {
        Ok(self.sin_cos()?.0)
    }

    /// Encloses the cosine range, including any interior extrema.
    pub fn cos(&self) -> Result<Self> {
        Ok(self.sin_cos()?.1)
    }

    /// Encloses the tangent when the cosine enclosure excludes zero.
    pub fn tan(&self) -> Result<Self> {
        let (sin, cos) = self.sin_cos()?;
        sin.div(&cos)
    }

    /// Encloses the cotangent when the sine enclosure excludes zero.
    pub fn cot(&self) -> Result<Self> {
        let (sin, cos) = self.sin_cos()?;
        cos.div(&sin)
    }

    /// Encloses the secant when the cosine enclosure excludes zero.
    pub fn sec(&self) -> Result<Self> {
        self.cos()?.recip()
    }

    /// Encloses the cosecant when the sine enclosure excludes zero.
    pub fn csc(&self) -> Result<Self> {
        self.sin()?.recip()
    }

    /// Encloses the principal real inverse sine on `[-1, 1]`.
    pub fn asin(&self) -> Result<Self> {
        self.require_closed_unit_interval()?;
        self.map_monotone(Increasing, Self::asin_point)
    }

    /// Encloses the principal real inverse cosine on `[-1, 1]`.
    pub fn acos(&self) -> Result<Self> {
        self.require_closed_unit_interval()?;
        self.map_monotone(Decreasing, Self::acos_point)
    }

    /// Encloses the principal real inverse cotangent, with range `(0, π)`.
    pub fn acot(&self) -> Result<Self> {
        self.map_monotone(Decreasing, Self::acot_point)
    }

    /// Encloses `acos(1/x)` on one component of `|x| ≥ 1`.
    pub fn asec(&self) -> Result<Self> {
        self.exact_reciprocal()?.acos()
    }

    /// Encloses `asin(1/x)` on one component of `|x| ≥ 1`.
    pub fn acsc(&self) -> Result<Self> {
        self.exact_reciprocal()?.asin()
    }

    fn require_closed_unit_interval(&self) -> Result<()> {
        if self.midpoint().abs() + self.radius() > BigRational::one() {
            return Err(Error::Domain("requires an interval in [-1, 1]"));
        }
        Ok(())
    }

    pub(in crate::ball) fn sin_cos(&self) -> Result<(Self, Self)> {
        let (lo, hi) = self.elementary_endpoints()?;
        let precision = self.precision();
        if &hi - &lo >= BigRational::from_integer(BigInt::from(7)) {
            // A full period is enclosed since 2π < 7.
            let full = Self::from_bounds(-BigRational::one(), BigRational::one(), precision)?;
            return Ok((full.clone(), full));
        }
        let reduction = TrigReduction::new(&lo, &hi, precision)?;
        let (scale, sin, cos) = reduction.bounds(&lo, &hi)?;
        Ok((
            Self::from_dyadic(&scale, sin, precision)?,
            Self::from_dyadic(&scale, cos, precision)?,
        ))
    }

    fn asin_point(x: &BigRational, precision: BinaryPrecision) -> Result<Self> {
        let radicand = BigRational::one() - x * x;
        let root = Self::from_rational(&radicand, precision).sqrt()?;
        let ratio = Self::from_rational(x, precision).div(&Self::one(precision).add(&root))?;
        let theta = ratio.atan()?;
        Ok(theta.add(&theta))
    }

    fn acos_point(x: &BigRational, precision: BinaryPrecision) -> Result<Self> {
        let magnitude = x.abs();
        let ratio = (BigRational::one() - &magnitude) / (BigRational::one() + magnitude);
        let theta = Self::from_rational(&ratio, precision).sqrt()?.atan()?;
        let angle = theta.add(&theta);
        Ok(if x.is_negative() {
            Self::pi(precision)?.sub(&angle)
        } else {
            angle
        })
    }

    fn acot_point(x: &BigRational, precision: BinaryPrecision) -> Result<Self> {
        if x.is_zero() {
            let two = Self::from_rational(&BigRational::from_integer(2.into()), precision);
            return Self::pi(precision)?.div(&two);
        }
        let angle = Self::from_rational(&x.abs().recip(), precision).atan()?;
        Ok(if x.is_negative() {
            Self::pi(precision)?.sub(&angle)
        } else {
            angle
        })
    }
}

struct TrigReduction {
    reduction_scale: Scale,
    evaluation_scale: Scale,
    half_pi: Option<Dyadic>,
}

impl TrigReduction {
    fn new(lo: &BigRational, hi: &BigRational, precision: BinaryPrecision) -> Result<Self> {
        let cancellation = magnitude_upper_exponent(lo).max(magnitude_upper_exponent(hi));
        if cancellation > MAX_NUMERIC_MAGNITUDE_BITS {
            return Err(Error::Limit("trigonometric argument size"));
        }
        let reduction_scale = working_scale(precision, cancellation)?;
        let half_pi = if lo.abs() <= BigRational::one() && hi.abs() <= BigRational::one() {
            None
        } else {
            Some(pi_fixed(&reduction_scale)?.downshift(1))
        };
        Ok(Self {
            reduction_scale,
            evaluation_scale: working_scale(precision, 0)?,
            half_pi,
        })
    }

    fn bounds(self, lo: &BigRational, hi: &BigRational) -> Result<(Scale, Dyadic, Dyadic)> {
        let left = self.reduction_scale.enclose_rational(lo);
        let singleton = crate::ball::cmp_rational(lo, hi).is_eq();
        let right = if singleton {
            left.clone()
        } else {
            self.reduction_scale.enclose_rational(hi)
        };
        let (s1, c1) = self.endpoint(&left)?;
        let (s2, c2) = if singleton {
            (s1.clone(), c1.clone())
        } else {
            self.endpoint(&right)?
        };
        // Bound all k with kπ/2 in the input; include uncertain extrema.
        let extrema = self.half_pi.as_ref().map(|half_pi| {
            let min = if left.lo.is_negative() {
                &half_pi.lo
            } else {
                &half_pi.hi
            };
            let max = if right.hi.is_negative() {
                &half_pi.hi
            } else {
                &half_pi.lo
            };
            (div_ceil(&left.lo, min), div_floor(&right.hi, max))
        });
        let includes = |residue| match &extrema {
            Some((first, last)) => includes_quadrant(first, last, residue),
            // On [-1,1] the only possible extremum is cos(0).
            None => residue == 0 && !lo.is_positive() && !hi.is_negative(),
        };
        let range = |a: Dyadic, b: Dyadic, peak, trough| {
            let unit = self.evaluation_scale.unit_range();
            let lo = if includes(trough) {
                unit.lo
            } else {
                a.lo.min(b.lo).max(unit.lo)
            };
            let hi = if includes(peak) {
                unit.hi
            } else {
                a.hi.max(b.hi).min(unit.hi)
            };
            Dyadic { lo, hi }
        };
        let sin = range(s1, s2, 1, 3);
        let cos = range(c1, c2, 0, 2);
        Ok((self.evaluation_scale, sin, cos))
    }

    fn endpoint(&self, x: &Dyadic) -> Result<(Dyadic, Dyadic)> {
        // Pick a nearby quadrant with the lower approximation and subtract the full enclosure.
        let (quadrant, residual) = match &self.half_pi {
            Some(half_pi) => {
                let k = div_floor(&(&x.lo + (&half_pi.lo >> 1_u32)), &half_pi.lo);
                (quadrant(&k), x.clone().sub(half_pi.mul_integer(&k)))
            }
            None => (0, x.clone()),
        };
        let reduced = residual.downshift(self.reduction_scale.bits - self.evaluation_scale.bits);
        if !self.evaluation_scale.within_unit(&reduced.lo) {
            return Err(Error::Limit("trigonometric argument reduction"));
        }
        // Both components are 1-Lipschitz.
        let error = reduced.hi - &reduced.lo;
        let (sin, cos) = burst::sin_cos(&self.evaluation_scale, reduced.lo)?;
        let (sin, cos) = (sin.widen(&error), cos.widen(&error));
        Ok(match quadrant {
            0 => (sin, cos),
            1 => (cos, sin.negated()),
            2 => (sin.negated(), cos.negated()),
            _ => (cos.negated(), sin),
        })
    }
}

fn includes_quadrant(first: &BigInt, last: &BigInt, residue: u8) -> bool {
    first + ((residue + 4 - quadrant(first)) % 4) <= *last
}

fn quadrant(k: &BigInt) -> u8 {
    (k & BigInt::from(3)).to_u8().expect("two-bit residue")
}
