//! Exact coefficient contexts and canonical changes of presentation.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Euclid, Zero};

use super::{
    AlgebraError, AlgebraResult, CanIsoFromTo, EuclideanRing, FiniteField, OrderedRing,
    RealEmbedding, RingBase, SampleableRing, TruthValue,
};
use crate::{Zp64, ball::RealBall, high_precision::BinaryPrecision};

/// The arbitrary-precision integer ring.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct IntegerRing;

/// The rational field, with arbitrary-precision reduced fractions.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RationalRing;

const ZERO_DIVISOR: AlgebraError = AlgebraError::Domain("division by zero");
const WRONG_CONTEXT: AlgebraError = AlgebraError::Domain("incompatible ring contexts");

impl RingBase for IntegerRing {
    type Element = BigInt;

    fn map_i64(&self, n: i64) -> BigInt {
        n.into()
    }

    fn add(&self, x: &BigInt, y: &BigInt) -> BigInt {
        x + y
    }

    fn sub(&self, x: &BigInt, y: &BigInt) -> BigInt {
        x - y
    }

    fn mul(&self, x: &BigInt, y: &BigInt) -> BigInt {
        x * y
    }

    fn neg(&self, x: &BigInt) -> BigInt {
        -x
    }

    fn eq(&self, x: &BigInt, y: &BigInt) -> TruthValue {
        (x == y).into()
    }

    fn is_zero(&self, x: &BigInt) -> TruthValue {
        x.is_zero().into()
    }

    fn try_div(&self, x: &BigInt, y: &BigInt) -> AlgebraResult<BigInt> {
        let (q, r) = self.div_rem(x, y)?;
        if !r.is_zero() {
            return Err(AlgebraError::Domain("nonintegral quotient"));
        }
        Ok(q)
    }
}

impl EuclideanRing for IntegerRing {
    fn div_rem(&self, x: &BigInt, y: &BigInt) -> AlgebraResult<(BigInt, BigInt)> {
        if y.is_zero() {
            return Err(ZERO_DIVISOR);
        }
        Ok(x.div_rem_euclid(y))
    }
}

impl OrderedRing for IntegerRing {
    fn try_cmp(&self, x: &BigInt, y: &BigInt) -> AlgebraResult<Ordering> {
        Ok(x.cmp(y))
    }
}

impl RealEmbedding for IntegerRing {
    fn embed_real(&self, x: &BigInt, precision: BinaryPrecision) -> AlgebraResult<RealBall> {
        Ok(RealBall::from_integer(x.clone(), precision))
    }
}

impl CanIsoFromTo<Self> for IntegerRing {
    fn try_iso_from(&self, _: &Self, x: &BigInt) -> AlgebraResult<BigInt> {
        Ok(x.clone())
    }

    fn try_iso_to(&self, target: &Self, x: &BigInt) -> AlgebraResult<BigInt> {
        target.try_iso_from(self, x)
    }
}

impl RingBase for RationalRing {
    type Element = BigRational;

    fn map_i64(&self, n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn add(&self, x: &BigRational, y: &BigRational) -> BigRational {
        x + y
    }

    fn sub(&self, x: &BigRational, y: &BigRational) -> BigRational {
        x - y
    }

    fn mul(&self, x: &BigRational, y: &BigRational) -> BigRational {
        x * y
    }

    fn neg(&self, x: &BigRational) -> BigRational {
        -x
    }

    fn eq(&self, x: &BigRational, y: &BigRational) -> TruthValue {
        (x == y).into()
    }

    fn is_zero(&self, x: &BigRational) -> TruthValue {
        x.is_zero().into()
    }

    fn try_div(&self, x: &BigRational, y: &BigRational) -> AlgebraResult<BigRational> {
        if y.is_zero() {
            return Err(ZERO_DIVISOR);
        }
        Ok(x / y)
    }
}

impl OrderedRing for RationalRing {
    fn try_cmp(&self, x: &BigRational, y: &BigRational) -> AlgebraResult<Ordering> {
        Ok(x.cmp(y))
    }
}

impl RealEmbedding for RationalRing {
    fn embed_real(&self, x: &BigRational, precision: BinaryPrecision) -> AlgebraResult<RealBall> {
        Ok(RealBall::from_rational(x, precision))
    }
}

impl CanIsoFromTo<Self> for RationalRing {
    fn try_iso_from(&self, _: &Self, x: &BigRational) -> AlgebraResult<BigRational> {
        Ok(x.clone())
    }

    fn try_iso_to(&self, target: &Self, x: &BigRational) -> AlgebraResult<BigRational> {
        target.try_iso_from(self, x)
    }
}

impl RingBase for Zp64 {
    type Element = u64;

    fn map_i64(&self, n: i64) -> u64 {
        let r = self.normalize(n.unsigned_abs());
        if n < 0 { (*self).neg(r) } else { r }
    }

    fn zero(&self) -> u64 {
        0
    }

    fn one(&self) -> u64 {
        1
    }

    fn add(&self, x: &u64, y: &u64) -> u64 {
        (*self).add(*x, *y)
    }

    fn sub(&self, x: &u64, y: &u64) -> u64 {
        (*self).sub(*x, *y)
    }

    fn mul(&self, x: &u64, y: &u64) -> u64 {
        (*self).mul(*x, *y)
    }

    fn neg(&self, x: &u64) -> u64 {
        (*self).neg(*x)
    }

    fn eq(&self, x: &u64, y: &u64) -> TruthValue {
        (x == y).into()
    }

    fn is_zero(&self, x: &u64) -> TruthValue {
        (*x == 0).into()
    }

    fn try_div(&self, x: &u64, y: &u64) -> AlgebraResult<u64> {
        (*self).div(*x, *y).ok_or(ZERO_DIVISOR)
    }

    fn try_inv(&self, x: &u64) -> AlgebraResult<u64> {
        (*self).inv(*x).ok_or(ZERO_DIVISOR)
    }
}

impl FiniteField for Zp64 {
    fn characteristic(&self) -> u64 {
        (*self).characteristic()
    }

    fn extension_degree(&self) -> u32 {
        1
    }
}

impl SampleableRing for Zp64 {
    fn sample(&self, mut next: impl FnMut() -> u64) -> AlgebraResult<u64> {
        let p = self.characteristic();
        // Discard the incomplete residue block so every value has equal mass.
        let excess = p.wrapping_neg() % p;
        loop {
            symrs_core::check_cancelled()?;
            let word = next();
            if word >= excess {
                return Ok(self.normalize(word));
            }
        }
    }
}

impl CanIsoFromTo<Self> for Zp64 {
    fn try_iso_from(&self, source: &Self, x: &u64) -> AlgebraResult<u64> {
        if self != source || *x >= self.characteristic() {
            return Err(WRONG_CONTEXT);
        }
        Ok(*x)
    }

    fn try_iso_to(&self, target: &Self, x: &u64) -> AlgebraResult<u64> {
        target.try_iso_from(self, x)
    }
}
