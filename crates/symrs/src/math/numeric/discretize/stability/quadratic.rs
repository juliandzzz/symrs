//! Exact scalar arithmetic for the two-stage Gauss tableau over `Q(√3)`.

use std::{cmp::Ordering, convert::Infallible};

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::linear::{exact_field, exact_ldl::OrderedFieldContext};
use symrs_core::Expr;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct Quadratic {
    rational: BigRational,
    radical: BigRational,
}

impl Quadratic {
    pub(super) const fn new(rational: BigRational, radical: BigRational) -> Self {
        Self { rational, radical }
    }

    pub(super) fn as_expr(&self) -> Expr {
        let rational = Expr::from_normalized_rational(self.rational.clone());
        let radical = Expr::from_normalized_rational(self.radical.clone());
        let sqrt3 =
            Expr::pow_rational(Expr::integer(3), BigRational::new(1.into(), 2.into())).unwrap();
        rational + radical * sqrt3
    }

    pub(super) fn into_rational(self) -> BigRational {
        assert!(
            self.radical.is_zero(),
            "stability coefficients are rational by stage conjugation"
        );
        self.rational
    }

    pub(super) fn is_zero(&self) -> bool {
        self.rational.is_zero() && self.radical.is_zero()
    }

    pub(super) fn is_negative(&self) -> bool {
        let a = &self.rational;
        let b = &self.radical;
        if a.is_zero() {
            return b.is_negative();
        }
        if b.is_zero() || a.is_negative() == b.is_negative() {
            return a.is_negative();
        }
        if norm(a, b).is_positive() {
            a.is_negative()
        } else {
            b.is_negative()
        }
    }

    pub(super) fn add(&self, other: &Self) -> Self {
        Self::new(
            &self.rational + &other.rational,
            &self.radical + &other.radical,
        )
    }

    pub(super) fn sub(&self, other: &Self) -> Self {
        Self::new(
            &self.rational - &other.rational,
            &self.radical - &other.radical,
        )
    }

    pub(super) fn mul(&self, other: &Self) -> Self {
        Self::new(
            &self.rational * &other.rational
                + &self.radical * &other.radical * num_bigint::BigInt::from(3),
            &self.rational * &other.radical + &self.radical * &other.rational,
        )
    }
}

impl From<BigRational> for Quadratic {
    fn from(value: BigRational) -> Self {
        Self::new(value, BigRational::zero())
    }
}

fn norm(a: &BigRational, b: &BigRational) -> BigRational {
    a * a - b * b * num_bigint::BigInt::from(3)
}

pub(super) struct QuadraticField;

impl exact_field::FieldContext<Quadratic> for QuadraticField {
    type Error = Infallible;

    fn zero(&self) -> Quadratic {
        Quadratic::default()
    }

    fn one(&self) -> Quadratic {
        Quadratic::from(BigRational::from_integer(1.into()))
    }

    fn is_zero(&self, x: &Quadratic) -> bool {
        x.is_zero()
    }

    fn add(&self, x: &Quadratic, y: &Quadratic) -> Result<Quadratic, Infallible> {
        Ok(x.add(y))
    }

    fn sub(&self, x: &Quadratic, y: &Quadratic) -> Result<Quadratic, Infallible> {
        Ok(x.sub(y))
    }

    fn mul(&self, x: &Quadratic, y: &Quadratic) -> Result<Quadratic, Infallible> {
        Ok(x.mul(y))
    }

    fn neg(&self, x: &Quadratic) -> Quadratic {
        Quadratic::new(-&x.rational, -&x.radical)
    }

    fn try_inv(&self, x: &Quadratic) -> Option<Quadratic> {
        if x.is_zero() {
            return None;
        }
        let scale = norm(&x.rational, &x.radical).recip();
        Some(Quadratic::new(&x.rational * &scale, -&x.radical * scale))
    }
}

impl OrderedFieldContext<Quadratic> for QuadraticField {
    fn cmp_zero(&self, x: &Quadratic) -> Result<Ordering, Infallible> {
        Ok(if x.is_zero() {
            Ordering::Equal
        } else if x.is_negative() {
            Ordering::Less
        } else {
            Ordering::Greater
        })
    }
}
