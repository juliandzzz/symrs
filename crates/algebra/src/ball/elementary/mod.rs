//! Certified elementary functions via outward fixed-point arithmetic and bounded Taylor tails.
//!
//! Except for logarithms, operations reject oversized inputs. Exponentials can
//! additionally reject large positive arguments and trigonometric reduction can
//! reject arguments requiring too much cancellation precision.

mod burst;
mod hyperbolic;
mod trig;

use std::cell::OnceCell;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_core::check_cancelled;

use self::burst::Odd;
use super::dyadic::{Dyadic, GUARD_BITS, Scale, div_ceil, div_floor};
use super::{Error, RealBall, Result};
use crate::high_precision::{BinaryPrecision, MAX_NUMERIC_MAGNITUDE_BITS};

impl RealBall {
    /// Encloses the exponential of every point in the ball.
    pub fn exp(&self) -> Result<Self> {
        let (lo, hi) = self.elementary_endpoints()?;
        let scale = exponential_scale(self.precision(), &hi)?;
        Self::from_dyadic(
            &scale,
            at_endpoints(&lo, &hi, |x| exp_point(&scale, x))?,
            self.precision(),
        )
    }

    /// Encloses the natural logarithm; the entire ball must be strictly positive.
    pub fn ln(&self) -> Result<Self> {
        let (lo, hi) = (self.lower(), self.upper());
        if !lo.is_positive() {
            return Err(Error::Domain("logarithm requires a strictly positive ball"));
        }
        // Reserve bits for multiplication by the exponent in the power-of-two reduction.
        let bits = |x: &BigRational| x.numer().bits().max(x.denom().bits());
        let guards = bits(&lo).max(bits(&hi)).ilog2() + 2;
        let scale = working_scale(self.precision(), u64::from(guards))?;
        let ln_two = OnceCell::new();
        let enclosure = at_endpoints(&lo, &hi, |x| ln_point(&scale, x, &ln_two))?;
        Self::from_dyadic(&scale, enclosure, self.precision())
    }

    /// Encloses the inverse tangent of every point in the ball.
    pub fn atan(&self) -> Result<Self> {
        let (lo, hi) = self.elementary_endpoints()?;
        let scale = working_scale(self.precision(), 0)?;
        let pi = OnceCell::new();
        let enclosure = at_endpoints(&lo, &hi, |x| atan_point(&scale, x, &pi))?;
        Self::from_dyadic(&scale, enclosure, self.precision())
    }

    /// Encloses π at the requested fractional precision.
    pub fn pi(precision: BinaryPrecision) -> Result<Self> {
        let scale = working_scale(precision, 0)?;
        Self::from_dyadic(&scale, pi_fixed(&scale)?, precision)
    }

    /// Encloses Euler's number at the requested fractional precision.
    pub fn e(precision: BinaryPrecision) -> Result<Self> {
        Self::one(precision).exp()
    }

    fn map_monotone(
        &self,
        order: Monotonicity,
        evaluate: impl Fn(&BigRational, BinaryPrecision) -> Result<Self>,
    ) -> Result<Self> {
        let (lo, hi) = self.elementary_endpoints()?;
        let (first, last) = match order {
            Monotonicity::Increasing => (lo, hi),
            Monotonicity::Decreasing => (hi, lo),
        };
        let precision = self.precision();
        let left = evaluate(&first, precision)?;
        if self.radius().is_zero() {
            return Ok(left);
        }
        Self::from_bounds(left.lower(), evaluate(&last, precision)?.upper(), precision)
    }

    // Domain-limited compositions must not round across a domain boundary.
    fn exact_reciprocal(&self) -> Result<Self> {
        let (lo, hi) = self.reciprocal_bounds()?;
        Ok(Self::ordered_bounds(lo, hi, self.precision()))
    }

    pub(in crate::ball) fn elementary_endpoints(&self) -> Result<(BigRational, BigRational)> {
        check_cancelled()?;
        for component in [self.midpoint(), self.radius()] {
            if !self.precision().supports_rational(component) {
                return Err(Error::Limit("elementary ball input size"));
            }
        }
        Ok((self.lower(), self.upper()))
    }
}

enum Monotonicity {
    Increasing,
    Decreasing,
}

fn at_endpoints(
    lo: &BigRational,
    hi: &BigRational,
    mut evaluate: impl FnMut(&BigRational) -> Result<Dyadic>,
) -> Result<Dyadic> {
    let left = evaluate(lo)?;
    if super::cmp_rational(lo, hi).is_eq() {
        Ok(left)
    } else {
        Ok(Dyadic {
            lo: left.lo,
            hi: evaluate(hi)?.hi,
        })
    }
}

fn working_scale(precision: BinaryPrecision, extra: u64) -> Result<Scale> {
    check_cancelled()?;
    let bits = u64::from(precision.bits()) + u64::from(GUARD_BITS);
    let bits = bits
        .checked_add(extra)
        .and_then(|b| u32::try_from(b).ok())
        .ok_or(Error::Limit("elementary working precision"))?;
    Ok(Scale::new(bits))
}

fn exponential_scale(precision: BinaryPrecision, max_argument: &BigRational) -> Result<Scale> {
    if !max_argument.is_positive() {
        return working_scale(precision, 0);
    }
    // e^x < 2^(2x): reserve enough fractional bits for the absolute error
    // after squaring, without exceeding the numeric magnitude contract.
    let argument = max_argument
        .ceil()
        .to_integer()
        .to_u64()
        .filter(|&x| x <= MAX_NUMERIC_MAGNITUDE_BITS / 2)
        .ok_or(Error::Limit("exponential argument size"))?;
    working_scale(precision, 2 * argument)
}

fn exp_point(scale: &Scale, value: &BigRational) -> Result<Dyadic> {
    if value.numer() <= &(-BigInt::from(scale.bits) * value.denom()) {
        // e > 2, so the positive exponential is below one working unit.
        return Ok(Dyadic {
            lo: BigInt::zero(),
            hi: BigInt::one(),
        });
    }
    let halvings = magnitude_upper_exponent(value);
    let reduced = BigRational::new_raw(value.numer().clone(), value.denom() << halvings);
    let (x, inexact) = scale.truncate(&reduced);
    let mut y = burst::exp(scale, x)?;
    if inexact {
        // The derivative of exp is bounded by 3 on [-1,1].
        y = y.widen(3);
    }
    for _ in 0..halvings {
        check_cancelled()?;
        y = scale.product(&y, &y);
    }
    let mut result = y.bounds();
    result.lo = result.lo.max(BigInt::zero());
    Ok(result)
}

fn ln_point(scale: &Scale, x: &BigRational, ln_two: &OnceCell<Result<Dyadic>>) -> Result<Dyadic> {
    // Normalize x = 2^k m with 1 <= m < 2, so z = (m - 1)/(m + 1) lies in [0, 1/3].
    let mut k = i128::from(x.numer().bits()) - i128::from(x.denom().bits());
    let shift = x.numer().bits().abs_diff(x.denom().bits());
    let (mut n, mut d) = (x.numer().clone(), x.denom().clone());
    if k >= 0 {
        d <<= shift;
    } else {
        n <<= shift;
    }
    if n < d {
        k -= 1;
        n <<= 1;
    }
    let log_m = Odd::Atanh
        .evaluate(scale, &n - &d, n + d)?
        .mul_integer(&BigInt::from(2));
    if k == 0 {
        return Ok(log_m);
    }
    let constant = ln_two
        .get_or_init(|| {
            Ok(Odd::Atanh
                .reciprocal(scale, 3)?
                .mul_integer(&BigInt::from(2)))
        })
        .clone()?;
    Ok(log_m.add(constant.mul_integer(&BigInt::from(k))))
}

fn atan_point(scale: &Scale, x: &BigRational, pi: &OnceCell<Result<Dyadic>>) -> Result<Dyadic> {
    let n = x.numer().abs();
    let d = x.denom();
    let pi = || pi.get_or_init(|| pi_fixed(scale)).clone();
    let result = if (&n << 1_u32) <= *d {
        Odd::Atan.evaluate(scale, n, d.clone())?
    } else if n >= (d << 1_u32) {
        let angle = Odd::Atan.evaluate(scale, d.clone(), n)?;
        pi()?.downshift(1).sub(angle)
    } else {
        // Here |(x - 1)/(x + 1)| <= 1/3 after reflection.
        let angle = Odd::Atan.evaluate(scale, (&n - d).abs(), &n + d)?;
        let quarter_pi = pi()?.downshift(2);
        if &n < d {
            quarter_pi.sub(angle)
        } else {
            quarter_pi.add(angle)
        }
    };
    Ok(if x.is_negative() {
        result.negated()
    } else {
        result
    })
}

fn pi_fixed(scale: &Scale) -> Result<Dyadic> {
    // Machin’s identity: π = 16 atan(1/5) - 4 atan(1/239).
    let a = Odd::Atan.reciprocal(scale, 5)?;
    let b = Odd::Atan.reciprocal(scale, 239)?;
    Ok(a.mul_integer(&BigInt::from(16))
        .sub(b.mul_integer(&BigInt::from(4))))
}

fn magnitude_upper_exponent(x: &BigRational) -> u64 {
    (x.numer().bits() + 1).saturating_sub(x.denom().bits())
}

#[cfg(test)]
mod differential;

#[cfg(test)]
mod tests;
