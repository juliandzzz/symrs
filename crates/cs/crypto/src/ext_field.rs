//! Exact polynomial-basis finite fields, for symbolic computation rather than constant-time cryptography.

use std::sync::Arc;

use num_bigint::BigUint;
use symrs_algebra::modular::extension::FiniteExtension;
use symrs_algebra::modular::finite_field::{
    FiniteFieldError, FiniteFieldPolynomial, MAX_FINITE_FIELD_DEGREE, PrimeField,
};
use thiserror::Error;

/// Degree bound for the polynomial-basis extension presentation.
pub const MAX_EXTENSION_DEGREE: usize = MAX_FINITE_FIELD_DEGREE / 2;
/// Maximum bit length of an exponent (includes the cardinality of every supported field).
pub const MAX_EXTENSION_EXPONENT_BITS: u64 = 8192;

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum ExtFieldError {
    #[error(transparent)]
    PrimeField(#[from] FiniteFieldError),
    #[error("extension degree must be in 1..={MAX_EXTENSION_DEGREE}")]
    InvalidDegree,
    #[error("extension polynomial is reducible over the prime field")]
    ReducibleModulus,
    #[error("elements have different extension fields")]
    DifferentFields,
    #[error("zero has no multiplicative inverse")]
    InverseOfZero,
    #[error("extension-field exponent exceeds {MAX_EXTENSION_EXPONENT_BITS} bits")]
    ExponentLimit,
}

/// A verified presentation of F_(p^m) as F_p[t]/(f). Equality compares presentations,
/// not isomorphism classes; scalar multiples of the modulus are normalized to the same f.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteExtField {
    extension: Arc<FiniteExtension>,
}

/// A canonical polynomial representative in a particular extension-field presentation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExtFieldElem {
    extension: Arc<FiniteExtension>,
    representative: FiniteFieldPolynomial,
}

impl FiniteExtField {
    /// Validates p and certifies irreducibility by Frobenius gcds. Coefficients
    /// are in ascending degree order and are interpreted modulo p.
    pub fn new(characteristic: u64, coefficients: &[u64]) -> Result<Self, ExtFieldError> {
        let field = PrimeField::new(characteristic)?;
        if coefficients.len() > MAX_EXTENSION_DEGREE + 1 {
            return Err(ExtFieldError::InvalidDegree);
        }
        let modulus = FiniteFieldPolynomial::from_coefficients(field, coefficients)?;
        if modulus.degree().is_none_or(|degree| degree == 0) {
            return Err(ExtFieldError::InvalidDegree);
        }
        let extension = FiniteExtension::new(modulus)?.ok_or(ExtFieldError::ReducibleModulus)?;
        Ok(Self {
            extension: Arc::new(extension),
        })
    }

    pub fn characteristic(&self) -> u64 {
        self.extension.modulus().field().characteristic()
    }

    pub fn degree(&self) -> usize {
        self.extension.degree()
    }

    pub fn cardinality(&self) -> BigUint {
        BigUint::from(self.characteristic()).pow(self.degree() as u32)
    }

    /// Returns whether an element uses this exact field presentation.
    pub fn contains(&self, element: &ExtFieldElem) -> bool {
        self.extension == element.extension
    }

    /// Interprets an ascending coefficient sequence and reduces it modulo the defining polynomial.
    pub fn element(&self, coefficients: &[u64]) -> Result<ExtFieldElem, ExtFieldError> {
        let field = self.extension.modulus().field();
        let capacity = MAX_FINITE_FIELD_DEGREE + 1;
        let chunk_len = capacity - self.degree();
        let mut buffer = Vec::with_capacity(coefficients.len().min(capacity));
        let mut remainder = FiniteFieldPolynomial::zero(field);
        for chunk in coefficients.chunks(chunk_len).rev() {
            // Append the higher-degree remainder above the next low block (Horner in t^chunk_len).
            buffer.clear();
            buffer.extend_from_slice(chunk);
            buffer.extend_from_slice(remainder.coefficients());
            remainder = FiniteFieldPolynomial::from_coefficients(field, &buffer)?
                .remainder(self.extension.modulus())?;
        }
        Ok(self.represent(remainder))
    }

    pub fn constant(&self, value: u64) -> ExtFieldElem {
        let polynomial =
            FiniteFieldPolynomial::from_coefficients(self.extension.modulus().field(), &[value])
                .expect("a constant is within the degree bound");
        self.represent(polynomial)
    }

    pub fn one(&self) -> ExtFieldElem {
        self.represent(FiniteFieldPolynomial::one(self.extension.modulus().field()))
    }

    pub fn zero(&self) -> ExtFieldElem {
        self.represent(FiniteFieldPolynomial::zero(
            self.extension.modulus().field(),
        ))
    }

    fn represent(&self, representative: FiniteFieldPolynomial) -> ExtFieldElem {
        ExtFieldElem {
            extension: self.extension.clone(),
            representative,
        }
    }
}

impl ExtFieldElem {
    /// Returns the canonical polynomial-basis coefficients in ascending order.
    pub fn coefficients(&self) -> &[u64] {
        self.representative.coefficients()
    }

    pub fn is_zero(&self) -> bool {
        self.representative.is_zero()
    }

    /// Extracts the base-prime-field residue if this element is in the prime subfield.
    pub fn as_prime_field(&self) -> Option<u64> {
        match self.coefficients() {
            [] => Some(0),
            [value] => Some(*value),
            _ => None,
        }
    }

    pub fn add(&self, other: &Self) -> Result<Self, ExtFieldError> {
        self.require_same_field(other)?;
        Ok(self.represent(self.representative.add(&other.representative)?))
    }

    pub fn sub(&self, other: &Self) -> Result<Self, ExtFieldError> {
        self.require_same_field(other)?;
        Ok(self.represent(self.representative.subtract(&other.representative)?))
    }

    pub fn neg(&self) -> Self {
        let zero = FiniteFieldPolynomial::zero(self.extension.modulus().field());
        self.represent(
            zero.subtract(&self.representative)
                .expect("zero is in the same prime field"),
        )
    }

    pub fn mul(&self, other: &Self) -> Result<Self, ExtFieldError> {
        self.require_same_field(other)?;
        let product = self.representative.multiply(&other.representative)?;
        Ok(self.represent(product.remainder(self.extension.modulus())?))
    }

    /// Computes the inverse by polynomial extended Euclid.
    pub fn inverse(&self) -> Result<Self, ExtFieldError> {
        if self.is_zero() {
            return Err(ExtFieldError::InverseOfZero);
        }
        let inverse = self
            .representative
            .inverse_mod(self.extension.modulus())?
            .expect("every nonzero element modulo an irreducible polynomial is invertible");
        Ok(self.represent(inverse))
    }

    /// Computes a nonnegative power, with the exponent zero returning one.
    pub fn pow(&self, exponent: &BigUint) -> Result<Self, ExtFieldError> {
        if exponent.bits() > MAX_EXTENSION_EXPONENT_BITS {
            return Err(ExtFieldError::ExponentLimit);
        }
        Ok(self.represent(
            self.representative
                .pow_mod(exponent, self.extension.modulus())?,
        ))
    }

    /// Applies the prime Frobenius x ↦ x^p.
    pub fn frobenius(&self) -> Result<Self, ExtFieldError> {
        Ok(self.represent(self.extension.frobenius(&self.representative, 1)?))
    }

    /// Returns the sum of all m Frobenius conjugates in F_p, counting repetitions.
    pub fn trace(&self) -> Result<u64, ExtFieldError> {
        Ok(self.extension.trace(&self.representative)?)
    }

    /// Returns the product of all m Frobenius conjugates in F_p, counting repetitions.
    pub fn norm(&self) -> Result<u64, ExtFieldError> {
        Ok(self.extension.norm(&self.representative)?)
    }

    /// Returns the monic minimal polynomial over F_p in a fresh indeterminate.
    pub fn minimal_polynomial(&self) -> Result<FiniteFieldPolynomial, ExtFieldError> {
        let field = self.extension.modulus().field();
        let mut coefficients = vec![self.represent(FiniteFieldPolynomial::one(field))];
        let mut conjugate = self.clone();
        loop {
            coefficients.push(self.represent(FiniteFieldPolynomial::zero(field)));
            for index in (1..coefficients.len()).rev() {
                coefficients[index] =
                    coefficients[index - 1].sub(&conjugate.mul(&coefficients[index])?)?;
            }
            coefficients[0] = conjugate.mul(&coefficients[0])?.neg();
            conjugate = conjugate.frobenius()?;
            if conjugate == *self {
                break;
            }
            assert!(
                coefficients.len() <= self.extension.degree(),
                "Frobenius orbit did not close"
            );
        }
        let residues: Vec<_> = coefficients
            .iter()
            .map(|c| {
                c.as_prime_field()
                    .expect("orbit polynomial is fixed by Frobenius")
            })
            .collect();
        Ok(FiniteFieldPolynomial::from_coefficients(field, &residues)?)
    }

    fn represent(&self, representative: FiniteFieldPolynomial) -> Self {
        Self {
            extension: self.extension.clone(),
            representative,
        }
    }

    fn require_same_field(&self, other: &Self) -> Result<(), ExtFieldError> {
        if self.extension == other.extension {
            Ok(())
        } else {
            Err(ExtFieldError::DifferentFields)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aes_rijndael_field_arithmetic() {
        let field = FiniteExtField::new(2, &[1, 1, 0, 1, 1, 0, 0, 0, 1]).unwrap();
        let byte = |value: u8| {
            let coefficients: Vec<_> = (0..8).map(|bit| u64::from((value >> bit) & 1)).collect();
            field.element(&coefficients).unwrap()
        };
        assert_eq!(field.cardinality(), BigUint::from(256_u32));
        assert_eq!(byte(0x57).mul(&byte(0x83)).unwrap(), byte(0xc1));
        assert_eq!(byte(0x53).inverse().unwrap(), byte(0xca));
        for value in 1..=255 {
            let elem = byte(value);
            assert_eq!(elem.inverse().unwrap().mul(&elem).unwrap(), field.one());
        }
        assert_eq!(field.zero().inverse(), Err(ExtFieldError::InverseOfZero));
    }

    #[test]
    fn element_reduces_large_dense_representatives_in_bounded_blocks() {
        let aes = FiniteExtField::new(2, &[1, 1, 0, 1, 1, 0, 0, 0, 1]).unwrap();
        let mut frobenius = vec![0; 258];
        frobenius[2] = 1;
        frobenius[257] = 1;
        assert_eq!(aes.element(&frobenius).unwrap(), aes.zero());

        let field = FiniteExtField::new(7, &[1, 0, 1]).unwrap();
        let t = field.element(&[0, 1]).unwrap();
        let coefficients: Vec<_> = (0..777).map(|k| k * k + k / 3).collect();
        let expected = coefficients.iter().rev().fold(field.zero(), |acc, &value| {
            acc.mul(&t).unwrap().add(&field.constant(value)).unwrap()
        });
        assert_eq!(field.element(&coefficients).unwrap(), expected);
    }

    #[test]
    fn frobenius_orbits_give_trace_norm_and_minimal_polynomials() {
        let field = FiniteExtField::new(3, &[1, 0, 1]).unwrap();
        let x = field.element(&[1, 1]).unwrap();
        let conjugate = x.frobenius().unwrap();
        assert_eq!(conjugate.coefficients(), &[1, 2]);
        assert_eq!(conjugate.frobenius().unwrap(), x);
        assert_eq!(x.trace().unwrap(), 2);
        assert_eq!(x.norm().unwrap(), 2);
        assert_eq!(x.minimal_polynomial().unwrap().coefficients(), &[2, 1, 1]);
        assert_eq!(
            field
                .constant(2)
                .minimal_polynomial()
                .unwrap()
                .coefficients(),
            &[1, 1]
        );
        assert_eq!(field.zero().norm().unwrap(), 0);
    }

    #[test]
    fn rabin_rejects_reducibility_even_when_the_last_frobenius_check_passes() {
        assert_eq!(
            FiniteExtField::new(2, &[0, 1, 1]),
            Err(ExtFieldError::ReducibleModulus)
        );
        assert_eq!(
            FiniteExtField::new(2, &[1, 0, 1]),
            Err(ExtFieldError::ReducibleModulus)
        );
        assert_eq!(
            FiniteExtField::new(3, &[2, 0, 2]),
            FiniteExtField::new(3, &[1, 0, 1])
        );
        let linear = FiniteExtField::new(7, &[2, 1]).unwrap();
        assert_eq!(linear.element(&[0, 1]).unwrap().as_prime_field(), Some(5));
    }

    #[test]
    fn presentation_and_resource_limits_are_enforced() {
        let left = FiniteExtField::new(2, &[1, 1, 0, 1]).unwrap();
        let right = FiniteExtField::new(2, &[1, 0, 1, 1]).unwrap();
        assert!(left.contains(&FiniteExtField::new(2, &[1, 1, 0, 1]).unwrap().one()));
        assert!(!left.contains(&right.one()));
        assert_eq!(
            left.one().add(&right.one()),
            Err(ExtFieldError::DifferentFields)
        );
        assert_eq!(
            left.one()
                .pow(&(BigUint::from(1_u32) << MAX_EXTENSION_EXPONENT_BITS)),
            Err(ExtFieldError::ExponentLimit)
        );
        assert_eq!(
            FiniteExtField::new(2, &[1; MAX_EXTENSION_DEGREE + 2]),
            Err(ExtFieldError::InvalidDegree)
        );
    }
}
