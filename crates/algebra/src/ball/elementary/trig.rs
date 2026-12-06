//! Quadrant reduction and range evaluation for sine and cosine.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::GUARD_BITS;
use super::Monotonicity::{Decreasing, Increasing};
use super::{
    Dyadic, Scale, Signs, div_ceil, div_floor, magnitude_upper_exponent, pi_fixed, sum_series,
};
use crate::ball::{Error, RealBall, Result};
use crate::high_precision::{BinaryPrecision, MAX_NUMERIC_MAGNITUDE_BITS};

impl RealBall {
    /// Encloses the sine range, including any interior extrema.
    pub fn sin(&self) -> Result<Self> {
        self.trig_evaluator()?(Trig::Sin)
    }

    /// Encloses the cosine range, including any interior extrema.
    pub fn cos(&self) -> Result<Self> {
        self.trig_evaluator()?(Trig::Cos)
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
        let evaluate = self.trig_evaluator()?;
        Ok((evaluate(Trig::Sin)?, evaluate(Trig::Cos)?))
    }

    fn trig_evaluator(&self) -> Result<impl Fn(Trig) -> Result<Self>> {
        let (lo, hi) = self.elementary_endpoints()?;
        let precision = self.precision();
        let reduction = TrigReduction::new(&lo, &hi, precision)?;
        Ok(move |trig| match &reduction {
            Some(reduction) => {
                let (lo, hi) = reduction.bounds(&lo, &hi, trig, precision)?;
                Self::from_bounds(lo, hi, precision)
            }
            None => Self::from_bounds(-BigRational::one(), BigRational::one(), precision),
        })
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

#[derive(Clone, Copy)]
enum Trig {
    Sin,
    Cos,
}

impl Trig {
    fn extreme_quadrants(self) -> (u8, u8) {
        match self {
            Self::Sin => (1, 3),
            Self::Cos => (0, 2),
        }
    }

    fn rotate(self, quadrant: u8) -> (Self, bool) {
        match (self, quadrant) {
            (Self::Sin, 0) | (Self::Cos, 3) => (Self::Sin, false),
            (Self::Sin, 1) | (Self::Cos, 0) => (Self::Cos, false),
            (Self::Sin, 2) | (Self::Cos, 1) => (Self::Sin, true),
            (Self::Sin, _) | (Self::Cos, _) => (Self::Cos, true),
        }
    }

    fn reduced_point(self, scale: &Scale, x: BigInt) -> Dyadic {
        debug_assert!(scale.within_unit(&x));
        let negative = x.is_negative() && matches!(self, Self::Sin);
        let x = Dyadic::point(x.abs());
        let step = scale.mul_nonnegative(&x, &x);
        let (first, degree_offset) = match self {
            Self::Sin => (x, 1),
            Self::Cos => (scale.one(), 0),
        };
        let enclosure = sum_series(scale, first, Signs::Alternating, |n, term| {
            let degree = 2 * n + degree_offset;
            scale
                .mul_nonnegative(term, &step)
                .div_u32_nonnegative(degree * (degree - 1))
        });
        if negative {
            enclosure.negated()
        } else {
            enclosure
        }
    }
}

struct TrigReduction {
    reduction_scale: Scale,
    evaluation_scale: Scale,
    half_pi: Dyadic,
}

impl TrigReduction {
    fn new(lo: &BigRational, hi: &BigRational, precision: BinaryPrecision) -> Result<Option<Self>> {
        if hi - lo >= BigRational::from_integer(BigInt::from(7)) {
            return Ok(None); // A full period is enclosed since 2π < 7.
        }
        let evaluation_scale = Scale::new(precision.bits() + GUARD_BITS);
        let cancellation = magnitude_upper_exponent(lo)
            .max(magnitude_upper_exponent(hi))
            .max(0) as u32;
        if u64::from(cancellation) > MAX_NUMERIC_MAGNITUDE_BITS {
            return Err(Error::Limit("trigonometric argument size"));
        }
        let reduction_scale = Scale::new(evaluation_scale.bits + cancellation);
        let half_pi = pi_fixed(&reduction_scale).downshift(1);
        Ok(Some(Self {
            reduction_scale,
            evaluation_scale,
            half_pi,
        }))
    }

    fn bounds(
        &self,
        lo: &BigRational,
        hi: &BigRational,
        trig: Trig,
        precision: BinaryPrecision,
    ) -> Result<(BigRational, BigRational)> {
        let left = self.reduction_scale.enclose_rational(lo);
        let right = if lo == hi {
            left.clone()
        } else {
            self.reduction_scale.enclose_rational(hi)
        };
        let l_value = self.endpoint(&left, trig)?;
        let r_value = if lo == hi {
            l_value.clone()
        } else {
            self.endpoint(&right, trig)?
        };

        // Bound all k with kπ/2 in the input; uncertain extrema are conservatively included.
        let min_divisor = if left.lo.is_negative() {
            &self.half_pi.lo
        } else {
            &self.half_pi.hi
        };
        let max_divisor = if right.hi.is_negative() {
            &self.half_pi.hi
        } else {
            &self.half_pi.lo
        };
        let first = div_ceil(&left.lo, min_divisor);
        let last = div_floor(&right.hi, max_divisor);
        let (peak, trough) = trig.extreme_quadrants();
        let unit = self.evaluation_scale.unit_range();
        let bottom = if includes_quadrant(&first, &last, trough) {
            unit.lo
        } else {
            l_value.lo.min(r_value.lo).max(unit.lo)
        };
        let top = if includes_quadrant(&first, &last, peak) {
            unit.hi
        } else {
            l_value.hi.max(r_value.hi).min(unit.hi)
        };
        Ok(self.evaluation_scale.rational_bounds(
            Dyadic {
                lo: bottom,
                hi: top,
            },
            precision,
        ))
    }

    fn endpoint(&self, x: &Dyadic, trig: Trig) -> Result<Dyadic> {
        // Choose any nearby quadrant using the lower approximation to π/2; subtract the full enclosure.
        let k = div_floor(&(&x.lo + (&self.half_pi.lo >> 1_u32)), &self.half_pi.lo);
        let reduced = x
            .clone()
            .sub(self.half_pi.mul_integer(&k))
            .downshift(self.reduction_scale.bits - self.evaluation_scale.bits);
        if !self.evaluation_scale.within_unit(&reduced.lo) {
            return Err(Error::Limit("trigonometric argument reduction"));
        }
        let (local, negate) = trig.rotate(quadrant(&k));
        // Both functions are 1-Lipschitz, so the residual width bounds the error at the left endpoint.
        let error = reduced.hi - &reduced.lo;
        let enclosure = local
            .reduced_point(&self.evaluation_scale, reduced.lo)
            .widen(&error);
        Ok(if negate {
            enclosure.negated()
        } else {
            enclosure
        })
    }
}

fn includes_quadrant(first: &BigInt, last: &BigInt, residue: u8) -> bool {
    first + ((residue + 4 - quadrant(first)) % 4) <= *last
}

fn quadrant(k: &BigInt) -> u8 {
    (k & BigInt::from(3)).to_u8().expect("two-bit residue")
}
