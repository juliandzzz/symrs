//! Certified polynomials over Q. Only a monic irreducible modulus makes
//! polynomial residues a field; square-freeness alone is not sufficient.

use num_traits::{One, Zero};
use symrs_core::{Cancelled, Symbol, check_cancelled};
use thiserror::Error;

use crate::{
    FactorizationError, FactorizationLimits, FactorizationOutcome, FactorizationResourceLimit,
    UniPolynomial, factor_univariate_polynomial_with_limits, linear::FieldContext,
};

/// A nonzero rational polynomial with no repeated irreducible factor.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SquareFreePoly(UniPolynomial);

/// A positive-degree monic irreducible polynomial over Q. As a [`FieldContext`],
/// it accepts arbitrary rational polynomial representatives of `Q[x]/(f)`.
/// Use `try_is_zero` to test unreduced representatives and `try_inverse` to
/// distinguish cancellation from zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MonicIrreducible(SquareFreePoly);

#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[non_exhaustive]
pub enum CertificationError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("a coefficient has a zero denominator")]
    InvalidCoefficient,
    #[error("the zero polynomial is not square-free")]
    Zero,
    #[error("the polynomial has a repeated factor")]
    RepeatedFactor,
    #[error("a field modulus must have positive degree")]
    Constant,
    #[error("the leading coefficient must be one")]
    NotMonic,
    #[error("the polynomial is reducible over the rationals")]
    Reducible,
    #[error("the polynomial degree exceeds the factorization representation")]
    DegreeOverflow,
    #[error("incomplete factorization: {0:?}")]
    Incomplete(FactorizationResourceLimit),
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
}

impl TryFrom<UniPolynomial> for SquareFreePoly {
    type Error = CertificationError;

    fn try_from(poly: UniPolynomial) -> Result<Self, Self::Error> {
        validate(&poly)?;
        // A derivative is a unit modulo f iff gcd(f, f') = 1. This route
        // through the Bézout kernel remains interruptible during division.
        if poly.degree() != Some(0) && poly.derivative().inverse_mod(&poly)?.is_none() {
            return Err(CertificationError::RepeatedFactor);
        }
        Ok(Self(poly))
    }
}

impl AsRef<UniPolynomial> for SquareFreePoly {
    fn as_ref(&self) -> &UniPolynomial {
        &self.0
    }
}

impl TryFrom<UniPolynomial> for MonicIrreducible {
    type Error = CertificationError;

    fn try_from(poly: UniPolynomial) -> Result<Self, Self::Error> {
        validate(&poly)?;
        certify_irreducible(&poly)?;
        Ok(Self(SquareFreePoly(poly)))
    }
}

impl TryFrom<SquareFreePoly> for MonicIrreducible {
    type Error = CertificationError;

    fn try_from(poly: SquareFreePoly) -> Result<Self, Self::Error> {
        certify_irreducible(poly.as_ref())?;
        Ok(Self(poly))
    }
}

impl AsRef<UniPolynomial> for MonicIrreducible {
    fn as_ref(&self) -> &UniPolynomial {
        self.0.as_ref()
    }
}

impl From<MonicIrreducible> for SquareFreePoly {
    fn from(poly: MonicIrreducible) -> Self {
        poly.0
    }
}

impl MonicIrreducible {
    /// Canonical representative of degree below the certified modulus.
    pub fn reduce(&self, polynomial: UniPolynomial) -> Result<UniPolynomial, Cancelled> {
        Ok(polynomial
            .try_residue(self.as_ref())?
            .expect("certified nonzero modulus"))
    }
}

impl FieldContext<UniPolynomial> for MonicIrreducible {
    type Error = Cancelled;

    fn zero(&self) -> UniPolynomial {
        UniPolynomial::zero()
    }
    fn one(&self) -> UniPolynomial {
        UniPolynomial::one()
    }
    fn is_zero(&self, x: &UniPolynomial) -> bool {
        x.is_zero()
    }
    fn try_is_zero(&self, x: &UniPolynomial) -> Result<bool, Cancelled> {
        if x.degree() < self.as_ref().degree() {
            return Ok(x.is_zero());
        }
        Ok(self.reduce(x.clone())?.is_zero())
    }
    fn add(&self, x: &UniPolynomial, y: &UniPolynomial) -> Result<UniPolynomial, Cancelled> {
        self.reduce(x.add(y))
    }
    fn sub(&self, x: &UniPolynomial, y: &UniPolynomial) -> Result<UniPolynomial, Cancelled> {
        self.reduce(x.sub(y))
    }
    fn mul(&self, x: &UniPolynomial, y: &UniPolynomial) -> Result<UniPolynomial, Cancelled> {
        self.reduce(UniPolynomial::product_with(
            x.coefficients(),
            y.coefficients(),
            check_cancelled,
        )?)
    }
    fn neg(&self, x: &UniPolynomial) -> UniPolynomial {
        x.neg()
            .residue(self.as_ref())
            .expect("certified nonzero modulus")
    }
    fn try_inv(&self, x: &UniPolynomial) -> Option<UniPolynomial> {
        self.try_inverse(x).ok().flatten()
    }
    fn try_inverse(&self, x: &UniPolynomial) -> Result<Option<UniPolynomial>, Cancelled> {
        x.inverse_mod(self.as_ref())
    }
}

fn validate(poly: &UniPolynomial) -> Result<(), CertificationError> {
    check_cancelled()?;
    if poly.is_zero() {
        return Err(CertificationError::Zero);
    }
    for coefficient in poly.coefficients() {
        check_cancelled()?;
        if coefficient.denom().is_zero() {
            return Err(CertificationError::InvalidCoefficient);
        }
    }
    Ok(())
}

fn certify_irreducible(poly: &UniPolynomial) -> Result<(), CertificationError> {
    check_cancelled()?;
    let degree = poly.degree().ok_or(CertificationError::Zero)?;
    if degree == 0 {
        return Err(CertificationError::Constant);
    }
    if !poly[degree].is_one() {
        return Err(CertificationError::NotMonic);
    }
    if degree == 1 {
        return Ok(());
    }
    u32::try_from(degree).map_err(|_| CertificationError::DegreeOverflow)?;
    let polynomial = poly.to_polynomial(&Symbol::new("_modulus"));
    match factor_univariate_polynomial_with_limits(&polynomial, FactorizationLimits::unbounded())? {
        FactorizationOutcome::Complete(result) => match result.factors() {
            [factor] if factor.multiplicity() == 1 => Ok(()),
            _ => Err(CertificationError::Reducible),
        },
        FactorizationOutcome::ResourceExhausted(limit) => {
            Err(CertificationError::Incomplete(limit))
        }
        FactorizationOutcome::Zero | FactorizationOutcome::Unsupported(_) => Err(
            FactorizationError::InvariantViolation("expected a nonzero univariate polynomial")
                .into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational;
    use symrs_core::{CancellationToken, with_cancellation};

    fn q(coefficients: &[i64]) -> UniPolynomial {
        UniPolynomial::from_coefficients(
            coefficients
                .iter()
                .map(|&c| BigRational::from_integer(c.into())),
        )
    }

    #[test]
    fn square_free_and_irreducible_are_distinct_proofs() {
        assert_eq!(
            SquareFreePoly::try_from(q(&[])),
            Err(CertificationError::Zero)
        );
        assert_eq!(
            SquareFreePoly::try_from(q(&[1, -2, 1])),
            Err(CertificationError::RepeatedFactor)
        );
        let invalid = UniPolynomial::constant(BigRational::new_raw(1.into(), 0.into()));
        assert_eq!(
            MonicIrreducible::try_from(invalid),
            Err(CertificationError::InvalidCoefficient)
        );
        let unit = SquareFreePoly::try_from(q(&[1])).unwrap();
        assert_eq!(
            MonicIrreducible::try_from(unit),
            Err(CertificationError::Constant)
        );
        let split = SquareFreePoly::try_from(q(&[-1, 0, 1])).unwrap();
        assert_eq!(
            MonicIrreducible::try_from(split),
            Err(CertificationError::Reducible)
        );
        assert_eq!(
            MonicIrreducible::try_from(q(&[-4, 0, 2])),
            Err(CertificationError::NotMonic)
        );
        assert_eq!(
            MonicIrreducible::try_from(q(&[1, -2, 1])),
            Err(CertificationError::Reducible)
        );
        let field = MonicIrreducible::try_from(q(&[3, 1])).unwrap();
        assert_eq!(SquareFreePoly::from(field).as_ref(), &q(&[3, 1]));
    }

    #[test]
    fn certified_residue_field_reduces_products_and_inverts_nonzero_classes() {
        let modulus = q(&[-2, 0, 1]);
        let square_free = SquareFreePoly::try_from(modulus.clone()).unwrap();
        let field = MonicIrreducible::try_from(square_free).unwrap();
        let x = q(&[0, 1]);
        assert_eq!(field.mul(&x, &x).unwrap(), q(&[2]));
        let inverse = field.try_inverse(&x).unwrap().unwrap();
        assert_eq!(field.mul(&x, &inverse).unwrap(), field.one());
        assert!(field.try_is_zero(&modulus).unwrap());
        assert_eq!(field.try_inverse(&modulus).unwrap(), None);
        assert_eq!(field.sub(&modulus, &x).unwrap(), field.neg(&x));
        assert_eq!(field.add(&modulus, &x).unwrap(), x);
    }

    #[test]
    fn cancellation_cannot_be_mistaken_for_a_failed_proof_or_nonunit() {
        let modulus = q(&[1, 0, 1]);
        let field = MonicIrreducible::try_from(modulus.clone()).unwrap();
        let token = CancellationToken::new();
        token.cancel();
        with_cancellation(&token, || {
            assert!(matches!(
                SquareFreePoly::try_from(modulus.clone()),
                Err(CertificationError::Cancelled(_))
            ));
            assert!(matches!(
                MonicIrreducible::try_from(modulus),
                Err(CertificationError::Cancelled(_))
            ));
            assert!(field.try_inverse(&q(&[0, 1])).is_err());
        });
    }
}
