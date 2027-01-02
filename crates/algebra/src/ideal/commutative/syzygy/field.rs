//! Bounded coefficient operations shared by module reduction and graded elimination.

use std::ops::Neg;

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::{
    CoefficientDomain, Polynomial, RationalField, RationalFunction, RationalFunctionField,
};

use super::{CommutativeAlgebraError as Error, Work};

pub(super) trait Field:
    CoefficientDomain<Element: Neg<Output = Self::Element>> + Sized + 'static
{
    fn is_one(value: &Self::Element) -> bool;
    fn constant(value: &Polynomial) -> Self::Element;
    fn check(value: &Self::Element, work: &mut Work) -> Result<(), Error>;
    fn product(
        a: &Self::Element,
        b: &Self::Element,
        work: &mut Work,
    ) -> Result<Self::Element, Error>;
    fn quotient(
        a: &Self::Element,
        b: &Self::Element,
        work: &mut Work,
    ) -> Result<Self::Element, Error>;
    fn accumulate(a: &mut Self::Element, b: Self::Element, work: &mut Work) -> Result<(), Error>;
}

impl Field for RationalField {
    fn is_one(value: &BigRational) -> bool {
        value.is_one()
    }

    fn constant(value: &Polynomial) -> BigRational {
        value
            .terms()
            .next()
            .map_or_else(BigRational::zero, |(_, c)| c.clone())
    }

    fn check(value: &BigRational, work: &mut Work) -> Result<(), Error> {
        work.coefficient(value)
    }

    fn product(a: &BigRational, b: &BigRational, _: &mut Work) -> Result<BigRational, Error> {
        Ok(a * b)
    }

    fn quotient(a: &BigRational, b: &BigRational, _: &mut Work) -> Result<BigRational, Error> {
        Self::div(a, b).map_err(|_| Error::Invariant("zero pivot in Schreyer reduction"))
    }

    fn accumulate(a: &mut BigRational, b: BigRational, work: &mut Work) -> Result<(), Error> {
        *a += b;
        work.coefficient(a)
    }
}

impl Field for RationalFunctionField {
    fn is_one(value: &RationalFunction) -> bool {
        value.is_one()
    }

    fn constant(value: &Polynomial) -> RationalFunction {
        RationalFunction::from_polynomial(value.clone())
    }

    fn check(value: &RationalFunction, work: &mut Work) -> Result<(), Error> {
        for part in [value.numerator(), value.denominator()] {
            work.charge(part.term_count().saturating_mul(part.variables().len()))?;
            for (_, c) in part.terms() {
                work.coefficient(c)?;
            }
        }
        Ok(())
    }

    fn product(
        a: &RationalFunction,
        b: &RationalFunction,
        work: &mut Work,
    ) -> Result<RationalFunction, Error> {
        if a.is_zero() || b.is_zero() {
            return Ok(RationalFunction::zero());
        }
        if a.is_one() {
            return Ok(b.clone());
        }
        if b.is_one() {
            return Ok(a.clone());
        }
        charge_products(a, b, work)?;
        Ok(Self::mul(a, b)?)
    }

    fn quotient(
        a: &RationalFunction,
        b: &RationalFunction,
        work: &mut Work,
    ) -> Result<RationalFunction, Error> {
        if b.is_one() {
            return Ok(a.clone());
        }
        if a.is_zero() {
            return Ok(RationalFunction::zero());
        }
        if a == b {
            return Ok(RationalFunction::one());
        }
        charge_products(a, b, work)?;
        Ok(Self::div(a, b)?)
    }

    fn accumulate(
        a: &mut RationalFunction,
        b: RationalFunction,
        work: &mut Work,
    ) -> Result<(), Error> {
        charge_products(a, &b, work)?;
        *a = Self::add(a, &b)?;
        Self::check(a, work)
    }
}

// Precharge the sparse cross products before allocating any expanded numerator or denominator.
fn charge_products(
    a: &RationalFunction,
    b: &RationalFunction,
    work: &mut Work,
) -> Result<(), Error> {
    let size = |f: &RationalFunction| {
        f.numerator()
            .term_count()
            .saturating_add(f.denominator().term_count())
    };
    work.charge(size(a).saturating_mul(size(b)))
}
