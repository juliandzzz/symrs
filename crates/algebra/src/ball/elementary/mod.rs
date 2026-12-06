//! Certified elementary functions via outward fixed-point arithmetic and bounded Taylor tails.
//!
//! Elementary operations reject oversized input components. Exponentials can
//! additionally reject large positive arguments and trigonometric reduction can
//! reject arguments requiring too much cancellation precision.

mod hyperbolic;
mod trig;

use std::cell::OnceCell;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::{Error, RealBall, Result};
use crate::high_precision::{
    BinaryPrecision, MAX_NUMERIC_MAGNITUDE_BITS, MAX_NUMERIC_RATIONAL_BITS,
};

const GUARD_BITS: u32 = 32;
// e^x < 2^(2x) for positive x, so this also bounds the exponential output size.
const MAX_EXP_ARGUMENT: u32 = MAX_NUMERIC_MAGNITUDE_BITS as u32 / 2;

impl RealBall {
    /// Encloses the exponential of every point in the ball.
    pub fn exp(&self) -> Result<Self> {
        let (lo, hi) = self.elementary_endpoints()?;
        let scale = exponential_scale(self.precision(), &hi)?;
        Self::from_dyadic(
            &scale,
            at_endpoints(&lo, &hi, |x| exp_point(&scale, x)),
            self.precision(),
        )
    }

    /// Encloses the natural logarithm; the entire ball must be strictly positive.
    pub fn ln(&self) -> Result<Self> {
        let (lo, hi) = self.elementary_endpoints()?;
        if !lo.is_positive() {
            return Err(Error::Domain("logarithm requires a strictly positive ball"));
        }
        // Reserve bits for multiplication by the exponent in the power-of-two reduction.
        let scale = Scale::new(
            self.precision().bits() + GUARD_BITS + MAX_NUMERIC_RATIONAL_BITS.ilog2() + 2,
        );
        let ln_two = OnceCell::new();
        let enclosure = at_endpoints(&lo, &hi, |x| ln_point(&scale, x, &ln_two));
        Self::from_dyadic(&scale, enclosure, self.precision())
    }

    /// Encloses the inverse tangent of every point in the ball.
    pub fn atan(&self) -> Result<Self> {
        let (lo, hi) = self.elementary_endpoints()?;
        let scale = Scale::new(self.precision().bits() + GUARD_BITS);
        let pi = OnceCell::new();
        let enclosure = at_endpoints(&lo, &hi, |x| atan_point(&scale, x, &pi));
        Self::from_dyadic(&scale, enclosure, self.precision())
    }

    /// Encloses π at the requested fractional precision.
    pub fn pi(precision: BinaryPrecision) -> Result<Self> {
        let scale = Scale::new(precision.bits() + GUARD_BITS);
        Self::from_dyadic(&scale, pi_fixed(&scale), precision)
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
        if first == last {
            return Ok(left);
        }
        Self::from_bounds(left.lower(), evaluate(&last, precision)?.upper(), precision)
    }

    // Domain-limited compositions must not round across a domain boundary.
    fn exact_reciprocal(&self) -> Result<Self> {
        let (lo, hi) = self.reciprocal_bounds()?;
        Ok(Self::ordered_bounds(lo, hi, self.precision()))
    }

    fn from_dyadic(scale: &Scale, value: Dyadic, precision: BinaryPrecision) -> Result<Self> {
        let (lo, hi) = scale.rational_bounds(value, precision);
        Self::from_bounds(lo, hi, precision)
    }

    pub(in crate::ball) fn elementary_endpoints(&self) -> Result<(BigRational, BigRational)> {
        for component in [self.midpoint(), self.radius()] {
            if component.numer().bits().max(component.denom().bits()) > MAX_NUMERIC_RATIONAL_BITS {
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
    mut evaluate: impl FnMut(&BigRational) -> Dyadic,
) -> Dyadic {
    let left = evaluate(lo);
    if lo == hi {
        left
    } else {
        Dyadic {
            lo: left.lo,
            hi: evaluate(hi).hi,
        }
    }
}

fn exponential_scale(precision: BinaryPrecision, max_argument: &BigRational) -> Result<Scale> {
    if !max_argument.is_positive() {
        return Ok(Scale::new(precision.bits() + GUARD_BITS));
    }
    let argument_bits = max_argument
        .ceil()
        .to_integer()
        .to_u32()
        .filter(|&argument| argument <= MAX_EXP_ARGUMENT)
        .ok_or(Error::Limit("exponential argument size"))?;
    Ok(Scale::new(
        precision.bits() + 2 * argument_bits + GUARD_BITS,
    ))
}

fn exp_point(scale: &Scale, value: &BigRational) -> Dyadic {
    if value.numer() <= &(-BigInt::from(scale.bits) * value.denom()) {
        // e > 2, so the positive exponential is below one working unit.
        return Dyadic {
            lo: BigInt::zero(),
            hi: BigInt::one(),
        };
    }
    let halvings = (magnitude_upper_exponent(value) + 1).max(0) as u32;
    let reduced = BigRational::new(value.numer().abs(), value.denom() << halvings);
    let reduced = scale.enclose_rational(&reduced);
    let signs = if value.is_negative() {
        Signs::Alternating
    } else {
        Signs::Positive
    };
    let mut enclosure = sum_series(scale, scale.one(), signs, |n, term| {
        scale.mul_nonnegative(term, &reduced).div_u32_nonnegative(n)
    });
    for _ in 0..halvings {
        enclosure = scale.mul_nonnegative(&enclosure, &enclosure);
    }
    enclosure
}

fn ln_point(scale: &Scale, x: &BigRational, ln_two: &OnceCell<Dyadic>) -> Dyadic {
    // Normalize x = 2^k m with 1 <= m < 2, so z = (m - 1)/(m + 1) lies in [0, 1/3].
    let mut k = magnitude_upper_exponent(x) - 1;
    let (mut n, mut d) = (x.numer().clone(), x.denom().clone());
    if k >= 0 {
        d <<= k as u32;
    } else {
        n <<= (-k) as u32;
    }
    if n < d {
        k -= 1;
        n <<= 1;
    }
    let z = BigRational::new(&n - &d, n + d);
    let log_m = odd_series(scale, &z, Signs::Positive).mul_integer(&BigInt::from(2));
    if k == 0 {
        log_m
    } else {
        let constant = ln_two.get_or_init(|| {
            reciprocal_odd_series(scale, 3, Signs::Positive).mul_integer(&BigInt::from(2))
        });
        log_m.add(constant.mul_integer(&BigInt::from(k)))
    }
}

fn atan_point(scale: &Scale, x: &BigRational, pi: &OnceCell<Dyadic>) -> Dyadic {
    let n = x.numer().abs();
    let d = x.denom();
    let result = if (&n << 1_u32) <= *d {
        odd_series(scale, &x.abs(), Signs::Alternating)
    } else if n >= (d << 1_u32) {
        let angle = odd_series(scale, &BigRational::new(d.clone(), n), Signs::Alternating);
        pi.get_or_init(|| pi_fixed(scale))
            .clone()
            .downshift(1)
            .sub(angle)
    } else {
        // Here |(x - 1)/(x + 1)| <= 1/3 after reflecting x to the positive half-line.
        let t = BigRational::new(&n - d, n + d);
        let angle = odd_series(scale, &t.abs(), Signs::Alternating);
        let quarter_pi = pi.get_or_init(|| pi_fixed(scale)).clone().downshift(2);
        if t.is_negative() {
            quarter_pi.sub(angle)
        } else {
            quarter_pi.add(angle)
        }
    };
    if x.is_negative() {
        result.negated()
    } else {
        result
    }
}

fn pi_fixed(scale: &Scale) -> Dyadic {
    // Machin's identity: π = 16 atan(1/5) - 4 atan(1/239).
    reciprocal_odd_series(scale, 5, Signs::Alternating)
        .mul_integer(&BigInt::from(16))
        .sub(reciprocal_odd_series(scale, 239, Signs::Alternating).mul_integer(&BigInt::from(4)))
}

fn odd_series(scale: &Scale, z: &BigRational, signs: Signs) -> Dyadic {
    let power = scale.enclose_rational(z);
    let step = scale.mul_nonnegative(&power, &power);
    sum_odd_series(scale, power, signs, |power| {
        scale.mul_nonnegative(power, &step)
    })
}

fn reciprocal_odd_series(scale: &Scale, denominator: u32, signs: Signs) -> Dyadic {
    let power = scale.one().div_u32_nonnegative(denominator);
    sum_odd_series(scale, power, signs, |power| {
        power.div_u32_nonnegative(denominator * denominator)
    })
}

fn sum_odd_series(
    scale: &Scale,
    mut power: Dyadic,
    signs: Signs,
    next_power: impl Fn(&Dyadic) -> Dyadic,
) -> Dyadic {
    sum_series(scale, power.clone(), signs, |n, _| {
        power = next_power(&power);
        power.div_u32_nonnegative(2 * n + 1)
    })
}

fn magnitude_upper_exponent(x: &BigRational) -> i32 {
    // Endpoint bit lengths are bounded by twice MAX_NUMERIC_RATIONAL_BITS, plus one bit for addition.
    x.numer().bits() as i32 - x.denom().bits() as i32 + 1
}

#[derive(Clone, Copy)]
enum Signs {
    Positive,
    Alternating,
}

fn sum_series(
    scale: &Scale,
    mut term: Dyadic,
    signs: Signs,
    mut next: impl FnMut(u32, &Dyadic) -> Dyadic,
) -> Dyadic {
    let mut sum = term.clone();
    for n in 1..=scale.bits + 2 {
        term = next(n, &term);
        let subtract = matches!(signs, Signs::Alternating) && n % 2 == 1;
        if term.hi <= BigInt::one() {
            // Alternating remainders lie between zero and the first omitted signed term.
            // For a positive series each exact term is at most half its predecessor.
            match signs {
                Signs::Alternating if subtract => sum.lo -= term.hi,
                Signs::Alternating => sum.hi += term.hi,
                Signs::Positive => sum.hi += term.hi << 1_u32,
            }
            return sum;
        }
        sum = if subtract {
            sum.sub(term.clone())
        } else {
            sum.add(term.clone())
        };
    }
    unreachable!("each reduced series halves its rounded term (or power) up to one unit")
}

/// Interval coefficients on a shared grid of unit 2^-bits; only exact integer operations are used.
struct Scale {
    bits: u32,
    one: BigInt,
    mask: BigInt,
}

impl Scale {
    fn new(bits: u32) -> Self {
        let one = BigInt::one() << bits;
        let mask = &one - 1_u32;
        Self { bits, one, mask }
    }

    fn one(&self) -> Dyadic {
        Dyadic::point(self.one.clone())
    }

    fn unit_range(&self) -> Dyadic {
        Dyadic {
            lo: -&self.one,
            hi: self.one.clone(),
        }
    }

    fn within_unit(&self, coefficient: &BigInt) -> bool {
        coefficient.magnitude() <= self.one.magnitude()
    }

    fn enclose_rational(&self, value: &BigRational) -> Dyadic {
        let numerator = value.numer() << self.bits;
        Dyadic {
            lo: div_floor(&numerator, value.denom()),
            hi: div_ceil(&numerator, value.denom()),
        }
    }

    fn rational_bounds(
        &self,
        value: Dyadic,
        precision: BinaryPrecision,
    ) -> (BigRational, BigRational) {
        let dyadic = value.downshift(self.bits - precision.bits());
        let denominator = BigInt::one() << precision.bits();
        (
            BigRational::new(dyadic.lo, denominator.clone()),
            BigRational::new(dyadic.hi, denominator),
        )
    }

    fn mul_nonnegative(&self, lhs: &Dyadic, rhs: &Dyadic) -> Dyadic {
        debug_assert!(!lhs.lo.is_negative() && !rhs.lo.is_negative());
        Dyadic {
            lo: (&lhs.lo * &rhs.lo) >> self.bits,
            hi: ((&lhs.hi * &rhs.hi) + &self.mask) >> self.bits,
        }
    }
}

#[derive(Clone)]
struct Dyadic {
    lo: BigInt,
    hi: BigInt,
}

impl Dyadic {
    fn point(value: BigInt) -> Self {
        Self {
            lo: value.clone(),
            hi: value,
        }
    }

    fn downshift(self, shift: u32) -> Self {
        let mask = (BigInt::one() << shift) - 1_u32;
        Self {
            lo: self.lo >> shift,
            hi: (self.hi + mask) >> shift,
        }
    }

    fn add(self, rhs: Self) -> Self {
        Self {
            lo: self.lo + rhs.lo,
            hi: self.hi + rhs.hi,
        }
    }

    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.negated())
    }

    fn negated(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    fn widen(self, amount: &BigInt) -> Self {
        Self {
            lo: self.lo - amount,
            hi: self.hi + amount,
        }
    }

    fn mul_integer(&self, integer: &BigInt) -> Self {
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

    fn div_u32_nonnegative(&self, divisor: u32) -> Self {
        debug_assert!(!self.lo.is_negative());
        Self {
            lo: &self.lo / divisor,
            hi: (&self.hi + (divisor - 1)) / divisor,
        }
    }
}

fn div_floor(numerator: &BigInt, positive_divisor: &BigInt) -> BigInt {
    let quotient = numerator / positive_divisor;
    if numerator.is_negative() && &quotient * positive_divisor != *numerator {
        quotient - 1_u32
    } else {
        quotient
    }
}

fn div_ceil(numerator: &BigInt, positive_divisor: &BigInt) -> BigInt {
    -div_floor(&-numerator, positive_divisor)
}

#[cfg(test)]
mod tests;
