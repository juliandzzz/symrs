//! Certified Kedlaya point counting for odd-degree hyperelliptic curves.

mod cohomology;
mod extension;
mod matrix;
mod polynomial;
mod zeta;

use num_bigint::BigInt;
use symrs_algebra::modular::finite_field::MAX_FINITE_FIELD_DEGREE;

use self::extension::UnramifiedRing;
use self::polynomial::{Polynomial, inverse_derivative_mod_p, trim};
use crate::galois::FiniteFieldExtension;
use crate::{AntError, Result};

pub use self::zeta::{KedlayaFrobenius, KedlayaLimits, KedlayaZeta};

/// The smooth projective curve with affine equation `y² = Q(x)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HyperellipticCurve {
    field: FiniteFieldExtension,
    equation: Polynomial,
    inverse_derivative: Polynomial,
}

impl HyperellipticCurve {
    /// Constructs a curve from ascending coefficients of `Q`.
    ///
    /// Each coefficient is given in ascending powers of the field generator,
    /// with scalar representatives reduced modulo the characteristic. An empty
    /// vector represents zero; the coefficients need not make `Q` monic.
    ///
    /// # Errors
    /// Rejects characteristic two, oversized input, and `Q` that is not
    /// squarefree of odd degree at least three.
    pub fn new(field: FiniteFieldExtension, coefficients: &[Vec<u64>]) -> Result<Self> {
        if field.characteristic() == 2 {
            return Err(AntError::Unsupported("Kedlaya requires odd characteristic"));
        }
        if coefficients.len() > MAX_FINITE_FIELD_DEGREE + 1 {
            return Err(AntError::ResourceLimit("Kedlaya curve polynomial degree"));
        }
        if coefficients
            .iter()
            .any(|entry| entry.len() > field.degree())
        {
            return Err(AntError::InvalidInput(
                "Kedlaya coefficients must be given in the field power basis",
            ));
        }
        let ring = UnramifiedRing::new(&field, 1);
        let mut equation: Polynomial = coefficients
            .iter()
            .map(|entry| ring.element(entry.iter().copied().map(BigInt::from)))
            .collect();
        trim(&mut equation);
        if equation.len() < 4 || !equation.len().is_multiple_of(2) {
            return Err(AntError::InvalidInput(
                "Kedlaya requires an odd curve degree of at least three",
            ));
        }
        let inverse_derivative = inverse_derivative_mod_p(&ring, &equation).ok_or(
            AntError::InvalidInput("Kedlaya curve polynomial must be squarefree"),
        )?;
        Ok(Self {
            field,
            equation,
            inverse_derivative,
        })
    }

    /// Constructs a curve over a prime field from ascending scalar coefficients.
    ///
    /// # Errors
    /// Rejects a nonprime characteristic or an invalid curve equation.
    pub fn over_prime(prime: u64, coefficients: &[u64]) -> Result<Self> {
        if coefficients.len() > MAX_FINITE_FIELD_DEGREE + 1 {
            return Err(AntError::ResourceLimit("Kedlaya curve polynomial degree"));
        }
        let field = FiniteFieldExtension::new(prime, &[0, 1])?;
        let coefficients: Vec<_> = coefficients.iter().map(|&entry| vec![entry]).collect();
        Self::new(field, &coefficients)
    }

    /// Returns the genus.
    #[must_use]
    pub fn genus(&self) -> usize {
        (self.equation.len() - 2) / 2
    }

    /// Computes the exact zeta numerator, point count, and a certified
    /// finite-precision matrix of the linear field-size Frobenius.
    ///
    /// # Errors
    /// Returns an error when the requested limits cannot accommodate a
    /// certified computation or a reconstruction postcondition fails.
    pub fn zeta(&self, limits: KedlayaLimits) -> Result<KedlayaZeta> {
        zeta::compute(
            &self.field,
            &self.equation,
            &self.inverse_derivative,
            limits,
        )
    }
}

#[cfg(test)]
mod tests;
