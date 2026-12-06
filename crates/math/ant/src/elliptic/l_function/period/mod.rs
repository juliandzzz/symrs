use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::high_precision::BinaryPrecision;

use super::super::{WeierstrassCurve, enclosure::Ball};
use crate::{AntError, Result};

pub(super) fn real_period(curve: &WeierstrassCurve, precision: BinaryPrecision) -> Result<Ball> {
    let b = curve.invariants();
    let a = -&b.c4 / BigInt::from(48);
    let c = -&b.c6 / BigInt::from(864);
    let bound = a.abs().max(c.abs()) + BigRational::one();
    let cubic = |x: &BigRational| x * (x * x + &a) + &c;
    let pi = Ball::pi(precision);
    if b.discriminant.is_positive() {
        let critical = Ball::rational(&(-&a / BigInt::from(3)), precision).sqrt()?;
        let (point, _) = critical.endpoints();
        if !cubic(&(-&point)).is_positive() || !cubic(&point).is_negative() {
            return Err(AntError::ResourceLimit("isolating real period roots"));
        }
        let e1 = isolate(&cubic, -&bound, -&point, precision);
        let e2 = isolate(&cubic, -point.clone(), point.clone(), precision);
        let e3 = isolate(&cubic, point, bound, precision);
        pi.mul_int(2)
            .div(&agm(e3.sub(&e1).sqrt()?, e3.sub(&e2).sqrt()?)?)
    } else {
        let e = isolate(&cubic, -&bound, bound, precision);
        let radius = e
            .pow(2)
            .mul_int(3)
            .add(&Ball::rational(&a, precision))
            .sqrt()?;
        let x = radius.sqrt()?;
        let y = radius.mul_int(2).add(&e.mul_int(3)).div_int(4).sqrt()?;
        pi.div(&agm(x, y)?)
    }
}

fn isolate(
    cubic: &impl Fn(&BigRational) -> BigRational,
    mut lo: BigRational,
    mut hi: BigRational,
    precision: BinaryPrecision,
) -> Ball {
    // Start from integer endpoints where possible; preserve the isolating signs.
    let left_is_positive = cubic(&lo).is_positive();
    let tolerance = BigRational::new(BigInt::one(), BigInt::one() << precision.bits());
    while &hi - &lo > tolerance {
        let midpoint = (&hi + &lo) / BigInt::from(2);
        let value = cubic(&midpoint);
        if value.is_zero() {
            return Ball::rational(&midpoint, precision);
        }
        if value.is_positive() == left_is_positive {
            lo = midpoint;
        } else {
            hi = midpoint;
        }
    }
    Ball::rational(&lo, precision).hull(&Ball::rational(&hi, precision))
}

fn agm(mut a: Ball, mut b: Ball) -> Result<Ball> {
    let precision = a.precision();
    for _ in 0..(2 * precision.bits().ilog2() + 4) {
        (a, b) = (a.add(&b).div_int(2), a.mul(&b).sqrt()?);
    }
    Ok(a.hull(&b))
}
