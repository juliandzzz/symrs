//! Exact scalar arithmetic over the rationals and prime fields.

use std::fmt::Debug;

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
pub use symrs_algebra::modular::Zp64;

/// The supported exact fields. Arithmetic accepts normalized scalars.
pub trait ExactField: sealed::Sealed + Copy + Debug + Eq {
    type Scalar: Clone + Debug + Eq;

    fn zero(self) -> Self::Scalar;
    fn one(self) -> Self::Scalar;
    fn is_zero(self, value: &Self::Scalar) -> bool;
    /// Tests whether a raw scalar can be normalized in this field.
    fn is_valid(self, value: &Self::Scalar) -> bool;
    /// Canonicalizes a scalar that has passed [`ExactField::is_valid`].
    fn normalize(self, value: &Self::Scalar) -> Self::Scalar;
    fn reduce_integer(self, value: &BigInt) -> Self::Scalar;
    fn add(self, lhs: &Self::Scalar, rhs: &Self::Scalar) -> Self::Scalar;
    fn sub(self, lhs: &Self::Scalar, rhs: &Self::Scalar) -> Self::Scalar;
    fn mul(self, lhs: &Self::Scalar, rhs: &Self::Scalar) -> Self::Scalar;
    /// Returns the inverse, or `None` for zero.
    fn inv(self, value: &Self::Scalar) -> Option<Self::Scalar>;
}

/// The field of arbitrary-precision rational numbers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RationalField;

impl ExactField for RationalField {
    type Scalar = BigRational;

    fn zero(self) -> BigRational {
        BigRational::zero()
    }

    fn one(self) -> BigRational {
        BigRational::one()
    }

    fn is_zero(self, value: &BigRational) -> bool {
        value.is_zero()
    }

    fn is_valid(self, value: &BigRational) -> bool {
        !value.denom().is_zero()
    }

    fn normalize(self, value: &BigRational) -> BigRational {
        BigRational::new(value.numer().clone(), value.denom().clone())
    }

    fn reduce_integer(self, value: &BigInt) -> BigRational {
        BigRational::from_integer(value.clone())
    }

    fn add(self, lhs: &BigRational, rhs: &BigRational) -> BigRational {
        lhs + rhs
    }

    fn sub(self, lhs: &BigRational, rhs: &BigRational) -> BigRational {
        lhs - rhs
    }

    fn mul(self, lhs: &BigRational, rhs: &BigRational) -> BigRational {
        lhs * rhs
    }

    fn inv(self, value: &BigRational) -> Option<BigRational> {
        (!value.is_zero()).then(|| value.recip())
    }
}

impl ExactField for Zp64 {
    type Scalar = u64;

    fn zero(self) -> u64 {
        0
    }

    fn one(self) -> u64 {
        1
    }

    fn is_zero(self, value: &u64) -> bool {
        *value == 0
    }

    fn is_valid(self, _value: &u64) -> bool {
        true
    }

    fn normalize(self, value: &u64) -> u64 {
        self.normalize(*value)
    }

    fn reduce_integer(self, value: &BigInt) -> u64 {
        let reduced = (value % self.characteristic())
            .magnitude()
            .to_u64()
            .expect("the remainder modulo a u64 fits in a u64");
        match value.sign() {
            Sign::Minus => self.neg(reduced),
            _ => reduced,
        }
    }

    fn add(self, lhs: &u64, rhs: &u64) -> u64 {
        self.add(*lhs, *rhs)
    }

    fn sub(self, lhs: &u64, rhs: &u64) -> u64 {
        self.sub(*lhs, *rhs)
    }

    fn mul(self, lhs: &u64, rhs: &u64) -> u64 {
        self.mul(*lhs, *rhs)
    }

    fn inv(self, value: &u64) -> Option<u64> {
        self.inv(*value)
    }
}

mod sealed {
    pub trait Sealed {}

    impl Sealed for super::RationalField {}
    impl Sealed for super::Zp64 {}
}
