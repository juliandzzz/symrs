//! Polynomial-basis finite extensions of a prime field.

use super::finite_field::{FiniteFieldError, FiniteFieldPolynomial};

/// A quotient by a certified monic irreducible polynomial.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteExtension {
    modulus: FiniteFieldPolynomial,
}

impl FiniteExtension {
    /// Tests irreducibility over the given prime field. Zero, constants and
    /// reducible inputs return `None`; scalar multiples give the same presentation.
    pub fn new(modulus: FiniteFieldPolynomial) -> Result<Option<Self>, FiniteFieldError> {
        if !modulus.is_irreducible()? {
            return Ok(None);
        }
        Ok(Some(Self {
            modulus: modulus.into_monic()?,
        }))
    }

    /// The monic defining polynomial in ascending degree order.
    #[must_use]
    pub const fn modulus(&self) -> &FiniteFieldPolynomial {
        &self.modulus
    }

    /// Degree over the prime field.
    #[must_use]
    pub fn degree(&self) -> usize {
        self.modulus.coefficients().len() - 1
    }

    /// Apply a power of Frobenius, reducing the exponent modulo the extension degree.
    pub fn frobenius(
        &self,
        value: &FiniteFieldPolynomial,
        power: usize,
    ) -> Result<FiniteFieldPolynomial, FiniteFieldError> {
        let mut conjugate = value.remainder(&self.modulus)?;
        for _ in 0..power % self.degree() {
            symrs_core::check_cancelled()?;
            conjugate = conjugate.frobenius_mod(&self.modulus)?;
        }
        Ok(conjugate)
    }

    /// Sum all Frobenius conjugates in the prime field, including repetitions.
    pub fn trace(&self, value: &FiniteFieldPolynomial) -> Result<u64, FiniteFieldError> {
        self.fold_conjugates(value, FiniteFieldPolynomial::add)
    }

    /// Multiply all Frobenius conjugates in the prime field, including repetitions.
    pub fn norm(&self, value: &FiniteFieldPolynomial) -> Result<u64, FiniteFieldError> {
        self.fold_conjugates(value, |a, b| a.multiply(b)?.remainder(&self.modulus))
    }

    fn fold_conjugates(
        &self,
        value: &FiniteFieldPolynomial,
        fold: impl Fn(
            &FiniteFieldPolynomial,
            &FiniteFieldPolynomial,
        ) -> Result<FiniteFieldPolynomial, FiniteFieldError>,
    ) -> Result<u64, FiniteFieldError> {
        let mut conjugate = value.remainder(&self.modulus)?;
        let mut aggregate = conjugate.clone();
        for _ in 1..self.degree() {
            symrs_core::check_cancelled()?;
            conjugate = conjugate.frobenius_mod(&self.modulus)?;
            aggregate = fold(&aggregate, &conjugate)?;
        }
        match aggregate.coefficients() {
            [] => Ok(0),
            [constant] => Ok(*constant),
            _ => Err(FiniteFieldError::InvariantViolation(
                "conjugate aggregate is not in the prime field",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PrimeField;

    #[test]
    fn frobenius_handles_nonmonic_moduli_and_repeated_conjugates() {
        let field = PrimeField::new(5).unwrap();
        let poly = |coefficients: &[u64]| {
            FiniteFieldPolynomial::from_coefficients(field, coefficients).unwrap()
        };
        let modulus = poly(&[4, 0, 2]);
        let x = poly(&[0, 1]);
        assert_eq!(x.frobenius_mod(&modulus).unwrap(), poly(&[0, 4]));
        assert_eq!(x.pow_mod(&0u32.into(), &modulus).unwrap(), poly(&[1]));
        let extension = FiniteExtension::new(modulus).unwrap().unwrap();
        assert_eq!(extension.modulus(), &poly(&[2, 0, 1]));
        assert_eq!(extension.trace(&poly(&[3])).unwrap(), 1);
        assert_eq!(extension.norm(&poly(&[3])).unwrap(), 4);
        let foreign = FiniteFieldPolynomial::one(PrimeField::new(7).unwrap());
        assert_eq!(
            extension.frobenius(&foreign, 0),
            Err(FiniteFieldError::DifferentFields)
        );
        assert_eq!(
            x.pow_mod(&0u32.into(), &poly(&[])),
            Err(FiniteFieldError::DivisionByZero)
        );
    }
}
