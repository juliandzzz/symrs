//! Real hyperbolic functions and principal inverse ranges.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::Monotonicity::{Decreasing, Increasing};
use super::{Error, RealBall, Result, at_endpoints, exp_point, exponential_scale};
use crate::high_precision::BinaryPrecision;

impl RealBall {
    /// Encloses the hyperbolic sine of every point in the ball.
    pub fn sinh(&self) -> Result<Self> {
        let (lo, hi) = self.elementary_endpoints()?;
        let scale = exponential_scale(self.precision(), &lo.abs().max(hi.abs()))?;
        let enclosure = at_endpoints(&lo, &hi, |x| {
            exp_point(&scale, x)
                .sub(exp_point(&scale, &-x))
                .downshift(1)
        });
        Self::from_dyadic(&scale, enclosure, self.precision())
    }

    /// Encloses the hyperbolic cosine range, with minimum 1 if the ball contains zero.
    pub fn cosh(&self) -> Result<Self> {
        let (lo, hi) = self.elementary_endpoints()?;
        let (abs_lo, abs_hi) = if lo.is_negative() && hi.is_positive() {
            (BigRational::zero(), (-lo).max(hi))
        } else if lo.is_negative() {
            (-hi, -lo)
        } else {
            (lo, hi)
        };
        let scale = exponential_scale(self.precision(), &abs_hi)?;
        let enclosure = at_endpoints(&abs_lo, &abs_hi, |x| {
            exp_point(&scale, x)
                .add(exp_point(&scale, &-x))
                .downshift(1)
        });
        Self::from_dyadic(&scale, enclosure, self.precision())
    }

    /// Encloses the hyperbolic tangent on the entire input.
    pub fn tanh(&self) -> Result<Self> {
        self.map_monotone(Increasing, |x, precision| {
            Self::tanh_or_coth(x, precision, false)
        })
    }

    /// Encloses the hyperbolic cotangent on a ball that excludes zero.
    pub fn coth(&self) -> Result<Self> {
        if self.contains_zero() {
            return Err(Error::Domain(
                "hyperbolic cotangent requires a nonzero interval",
            ));
        }
        self.map_monotone(Decreasing, |x, precision| {
            Self::tanh_or_coth(x, precision, true)
        })
    }

    /// Encloses the hyperbolic secant on the entire input.
    pub fn sech(&self) -> Result<Self> {
        self.cosh()?.recip()
    }

    /// Encloses the hyperbolic cosecant on a ball that excludes zero.
    pub fn csch(&self) -> Result<Self> {
        self.sinh()?.recip()
    }

    /// Encloses the real inverse hyperbolic sine on the entire input.
    pub fn asinh(&self) -> Result<Self> {
        self.map_monotone(Increasing, |x, precision| {
            let magnitude = x.abs();
            let log = Self::log_plus_root(
                &magnitude,
                &magnitude * &magnitude + BigRational::one(),
                precision,
            )?;
            Ok(if x.is_negative() { log.neg() } else { log })
        })
    }

    /// Encloses the principal real inverse hyperbolic cosine; the input must lie in `[1, ∞)`.
    pub fn acosh(&self) -> Result<Self> {
        if self.lower() < BigRational::one() {
            return Err(Error::Domain(
                "inverse hyperbolic cosine requires an interval in [1, infinity)",
            ));
        }
        self.map_monotone(Increasing, |x, precision| {
            Self::log_plus_root(x, x * x - BigRational::one(), precision)
        })
    }

    /// Encloses the real inverse hyperbolic tangent; the input must lie in `(-1, 1)`.
    pub fn atanh(&self) -> Result<Self> {
        self.require_open_unit_interval()?;
        self.map_monotone(Increasing, |x, precision| {
            Self::half_log(
                (BigRational::one() + x) / (BigRational::one() - x),
                precision,
            )
        })
    }

    /// Encloses the real inverse hyperbolic cotangent on one component of `|x| > 1`.
    pub fn acoth(&self) -> Result<Self> {
        self.require_outside_closed_unit_interval()?;
        self.map_monotone(Decreasing, |x, precision| {
            Self::half_log(
                (x + BigRational::one()) / (x - BigRational::one()),
                precision,
            )
        })
    }

    /// Encloses the principal real inverse hyperbolic secant on `(0, 1]`.
    pub fn asech(&self) -> Result<Self> {
        self.exact_reciprocal()?.acosh()
    }

    pub(in crate::ball) fn require_open_unit_interval(&self) -> Result<()> {
        if self.midpoint().abs() + self.radius() >= BigRational::one() {
            return Err(Error::Domain("requires an interval in (-1, 1)"));
        }
        Ok(())
    }

    pub(in crate::ball) fn require_outside_closed_unit_interval(&self) -> Result<()> {
        if self.midpoint().abs() - self.radius() <= BigRational::one() {
            return Err(Error::Domain("requires an interval outside [-1, 1]"));
        }
        Ok(())
    }

    fn tanh_or_coth(x: &BigRational, precision: BinaryPrecision, coth: bool) -> Result<Self> {
        // The negative exponential avoids overflow even for large input magnitudes.
        let decay = Self::from_rational(&(-x.abs() * BigInt::from(2)), precision).exp()?;
        let one = Self::one(precision);
        let difference = one.sub(&decay);
        let sum = one.add(&decay);
        let result = if coth {
            sum.div(&difference)?
        } else {
            difference.div(&sum)?
        };
        Ok(if x.is_negative() {
            result.neg()
        } else {
            result
        })
    }

    fn log_plus_root(
        x: &BigRational,
        radicand: BigRational,
        precision: BinaryPrecision,
    ) -> Result<Self> {
        let root = Self::from_rational(&radicand, precision).sqrt()?;
        Self::from_bounds(x + root.lower(), x + root.upper(), precision)?.ln()
    }

    fn half_log(argument: BigRational, precision: BinaryPrecision) -> Result<Self> {
        let log = Self::from_rational(&argument, precision).ln()?;
        let half = Self::from_rational(&BigRational::new(1.into(), 2.into()), precision);
        Ok(log.mul(&half))
    }
}
