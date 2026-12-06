//! Scalar domains for on-shell kinematics and the tree recursions.

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::modular::Zp64;

use crate::flow::Complex64;

/// Complex binary64 arithmetic, with relative tolerance for on-shell checks.
#[derive(Clone, Copy, Debug, Default)]
pub struct ComplexField;

/// Exact rational arithmetic (split-signature or complexified kinematics).
#[derive(Clone, Copy, Debug, Default)]
pub struct RationalField;

/// A scalar domain for spinor kinematics. Implementations represent `0`, `1`,
/// and `2` distinctly. `Zp64` is supported at odd characteristic.
pub trait SpinorField: sealed::Sealed + Copy {
    type Scalar: Clone;

    fn integer(self, value: i64) -> Self::Scalar;
    fn rational(self, value: &BigRational) -> Option<Self::Scalar>;
    fn canonicalize(self, value: &Self::Scalar) -> Option<Self::Scalar>;
    fn add(self, a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;
    fn sub(self, a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;
    fn mul(self, a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;
    fn div(self, a: &Self::Scalar, b: &Self::Scalar) -> Option<Self::Scalar>;
    fn is_zero(self, value: &Self::Scalar) -> bool;
    fn agrees(self, a: &Self::Scalar, b: &Self::Scalar, tolerance: f64) -> bool;
    fn sum_is_zero(self, terms: impl Iterator<Item = Self::Scalar>) -> bool;
}

impl SpinorField for ComplexField {
    type Scalar = Complex64;

    fn integer(self, value: i64) -> Complex64 {
        Complex64::from(value as f64)
    }
    fn rational(self, value: &BigRational) -> Option<Complex64> {
        self.canonicalize(&Complex64::from(value.to_f64()?))
    }
    fn canonicalize(self, value: &Complex64) -> Option<Complex64> {
        value.is_finite().then_some(*value)
    }
    fn add(self, a: &Complex64, b: &Complex64) -> Complex64 {
        *a + *b
    }
    fn sub(self, a: &Complex64, b: &Complex64) -> Complex64 {
        *a - *b
    }
    fn mul(self, a: &Complex64, b: &Complex64) -> Complex64 {
        *a * *b
    }
    fn div(self, a: &Complex64, b: &Complex64) -> Option<Complex64> {
        self.canonicalize(&(*a / *b))
    }
    fn is_zero(self, value: &Complex64) -> bool {
        *value == Complex64::ZERO
    }
    fn agrees(self, a: &Complex64, b: &Complex64, tolerance: f64) -> bool {
        a.is_finite()
            && b.is_finite()
            && (*a - *b).norm() <= tolerance * a.norm().max(b.norm()).max(1.0)
    }
    fn sum_is_zero(self, terms: impl Iterator<Item = Complex64>) -> bool {
        let (sum, scale) = terms.fold((Complex64::ZERO, 0.0), |(sum, scale), term| {
            (sum + term, scale + term.norm())
        });
        scale.is_finite() && sum.norm() <= 64.0 * f64::EPSILON * scale
    }
}

impl SpinorField for RationalField {
    type Scalar = BigRational;

    fn integer(self, value: i64) -> BigRational {
        BigRational::from_integer(value.into())
    }
    fn rational(self, value: &BigRational) -> Option<BigRational> {
        Some(value.clone())
    }
    fn canonicalize(self, value: &BigRational) -> Option<BigRational> {
        Some(value.clone())
    }
    fn add(self, a: &BigRational, b: &BigRational) -> BigRational {
        a + b
    }
    fn sub(self, a: &BigRational, b: &BigRational) -> BigRational {
        a - b
    }
    fn mul(self, a: &BigRational, b: &BigRational) -> BigRational {
        a * b
    }
    fn div(self, a: &BigRational, b: &BigRational) -> Option<BigRational> {
        (!b.is_zero()).then(|| a / b)
    }
    fn is_zero(self, value: &BigRational) -> bool {
        value.is_zero()
    }
    fn agrees(self, a: &BigRational, b: &BigRational, _: f64) -> bool {
        a == b
    }
    fn sum_is_zero(self, terms: impl Iterator<Item = BigRational>) -> bool {
        terms.sum::<BigRational>().is_zero()
    }
}

impl SpinorField for Zp64 {
    type Scalar = u64;

    fn integer(self, value: i64) -> u64 {
        let residue = self.normalize(value.unsigned_abs());
        if value < 0 {
            self.neg(residue)
        } else {
            residue
        }
    }
    fn rational(self, value: &BigRational) -> Option<u64> {
        self.div(residue(self, value.numer()), residue(self, value.denom()))
    }
    fn canonicalize(self, value: &u64) -> Option<u64> {
        Some(self.normalize(*value))
    }
    fn add(self, a: &u64, b: &u64) -> u64 {
        self.add(*a, *b)
    }
    fn sub(self, a: &u64, b: &u64) -> u64 {
        self.sub(*a, *b)
    }
    fn mul(self, a: &u64, b: &u64) -> u64 {
        self.mul(*a, *b)
    }
    fn div(self, a: &u64, b: &u64) -> Option<u64> {
        self.div(*a, *b)
    }
    fn is_zero(self, value: &u64) -> bool {
        *value == 0
    }
    fn agrees(self, a: &u64, b: &u64, _: f64) -> bool {
        a == b
    }
    fn sum_is_zero(self, terms: impl Iterator<Item = u64>) -> bool {
        terms.fold(0, |sum, term| self.add(sum, term)) == 0
    }
}

fn residue(field: Zp64, value: &BigInt) -> u64 {
    let base = field.add(field.normalize(u64::MAX), field.normalize(1));
    let value_mod = value.iter_u64_digits().rev().fold(0, |sum, digit| {
        field.add(field.mul(sum, base), field.normalize(digit))
    });
    if value.sign() == Sign::Minus {
        field.neg(value_mod)
    } else {
        value_mod
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::ComplexField {}
    impl Sealed for super::RationalField {}
    impl Sealed for symrs_algebra::modular::Zp64 {}
}
