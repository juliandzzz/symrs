use symrs_algebra::finite_field::{
    FiniteFieldError, FiniteFieldPolynomial, MAX_FINITE_FIELD_DEGREE, PrimeField,
};
use symrs_algebra::modular::extension::FiniteExtension;

use crate::{AntError, Result};

/// The field F_p[x]/(m), with a certified irreducible modulus m.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteFieldExtension {
    extension: FiniteExtension,
}

impl FiniteFieldExtension {
    /// Constructs an extension from the ascending coefficients of a monic modulus.
    /// Coefficients are reduced modulo the characteristic before validation.
    ///
    /// # Errors
    /// Returns an error for a composite characteristic, nonmonic or reducible
    /// modulus, or a modulus outside the algebra kernel's characteristic or
    /// multiplication bound.
    pub fn new(characteristic: u64, modulus: &[u64]) -> Result<Self> {
        let field = PrimeField::new(characteristic).map_err(field_error)?;
        let modulus =
            FiniteFieldPolynomial::from_coefficients(field, modulus).map_err(field_error)?;
        let Some(degree @ 1..) = modulus.degree() else {
            return Err(AntError::InvalidInput(
                "finite-field modulus must have positive degree",
            ));
        };
        if modulus.leading_coefficient() != Some(1) {
            return Err(AntError::InvalidInput("finite-field modulus must be monic"));
        }
        if degree > MAX_FINITE_FIELD_DEGREE / 2 + 1 {
            return Err(AntError::ResourceLimit("finite-field extension degree"));
        }
        let extension = FiniteExtension::new(modulus)
            .map_err(field_error)?
            .ok_or(AntError::InvalidInput("finite-field modulus is reducible"))?;
        Ok(Self { extension })
    }

    #[must_use]
    pub const fn characteristic(&self) -> u64 {
        self.modulus().field().characteristic()
    }

    #[must_use]
    pub fn degree(&self) -> usize {
        self.extension.degree()
    }

    #[must_use]
    pub const fn modulus(&self) -> &FiniteFieldPolynomial {
        self.extension.modulus()
    }

    /// Applies a power of the p-Frobenius to an ascending coefficient vector.
    /// The output is the canonical representative of degree below the modulus.
    ///
    /// # Errors
    /// Returns an error if the input exceeds the dense algebra kernel's degree bound.
    pub fn frobenius(&self, coefficients: &[u64], power: usize) -> Result<FiniteFieldPolynomial> {
        self.extension
            .frobenius(&self.polynomial(coefficients)?, power)
            .map_err(field_error)
    }

    /// Computes the norm to F_p as a canonical residue in `[0, p)`.
    ///
    /// # Errors
    /// Returns an error if the input exceeds the dense algebra kernel's degree bound.
    pub fn norm(&self, coefficients: &[u64]) -> Result<u64> {
        self.extension
            .norm(&self.polynomial(coefficients)?)
            .map_err(field_error)
    }

    /// Computes the trace to F_p as a canonical residue in `[0, p)`.
    ///
    /// # Errors
    /// Returns an error if the input exceeds the dense algebra kernel's degree bound.
    pub fn trace(&self, coefficients: &[u64]) -> Result<u64> {
        self.extension
            .trace(&self.polynomial(coefficients)?)
            .map_err(field_error)
    }

    fn polynomial(&self, coefficients: &[u64]) -> Result<FiniteFieldPolynomial> {
        FiniteFieldPolynomial::from_coefficients(self.modulus().field(), coefficients)
            .map_err(field_error)
    }
}

/// Returns the irreducible factor degrees (including repetitions of the same
/// degree) of a positive-degree reduction, or None for a nonsquare-free one.
pub(super) fn squarefree_factor_degrees(
    mut remaining: FiniteFieldPolynomial,
) -> Result<Option<Vec<usize>>> {
    if has_common_factor(&remaining, &remaining.derivative())? {
        return Ok(None);
    }
    let field = remaining.field();
    let x = FiniteFieldPolynomial::indeterminate(field);
    let mut frobenius = x.clone();
    let mut factor_degrees = Vec::new();
    let mut degree = 1;
    while remaining.degree().is_some_and(|d| d >= 2 * degree) {
        frobenius = frobenius.frobenius_mod(&remaining).map_err(field_error)?;
        let fixed = frobenius.subtract(&x).map_err(field_error)?;
        let component = remaining.gcd(&fixed).map_err(field_error)?;
        // All smaller-degree factors have already been removed, so the GCD
        // with x^(p^degree) - x comprises exactly the degree-size factors.
        let count = (component.coefficients().len() - 1) / degree;
        if count != 0 {
            factor_degrees.extend(std::iter::repeat_n(degree, count));
            remaining = remaining.div_rem(&component).map_err(field_error)?.0;
            frobenius = frobenius.remainder(&remaining).map_err(field_error)?;
        }
        degree += 1;
    }
    if let Some(last @ 1..) = remaining.degree() {
        factor_degrees.push(last);
    }
    Ok(Some(factor_degrees))
}

pub(super) fn field_error(error: FiniteFieldError) -> AntError {
    match error {
        FiniteFieldError::Cancelled(reason) => AntError::Cancelled(reason),
        FiniteFieldError::InvalidModulus { modulus } => AntError::NotPrime(modulus),
        FiniteFieldError::UnsupportedModulus { .. } => {
            AntError::Unsupported("finite-field characteristic")
        }
        FiniteFieldError::PolynomialDegreeLimit { .. } => {
            AntError::ResourceLimit("finite-field polynomial degree")
        }
        _ => AntError::Arithmetic("exact finite-field polynomial operation failed"),
    }
}

fn has_common_factor(left: &FiniteFieldPolynomial, right: &FiniteFieldPolynomial) -> Result<bool> {
    let gcd = left.gcd(right).map_err(field_error)?;
    Ok(gcd.degree().is_some_and(|degree| degree > 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frobenius_trace_and_norm_in_f25() {
        let field = FiniteFieldExtension::new(5, &[2, 0, 1]).unwrap();
        assert_eq!(field.characteristic(), 5);
        assert_eq!(field.degree(), 2);
        assert_eq!(field.frobenius(&[1, 1], 1).unwrap().coefficients(), &[1, 4]);
        assert_eq!(field.frobenius(&[1, 1], 2).unwrap().coefficients(), &[1, 1]);
        assert_eq!(field.frobenius(&[0, 0, 1], 0).unwrap().coefficients(), &[3]);
        assert_eq!(field.trace(&[1, 1]).unwrap(), 2);
        assert_eq!(field.norm(&[1, 1]).unwrap(), 3);
        assert_eq!(field.norm(&[]).unwrap(), 0);
    }

    #[test]
    fn characteristic_two_and_degree_one() {
        let field = FiniteFieldExtension::new(2, &[1, 1, 0, 1]).unwrap();
        assert_eq!(field.trace(&[0, 1]).unwrap(), 0);
        assert_eq!(field.trace(&[1]).unwrap(), 1);
        assert_eq!(field.norm(&[0, 1]).unwrap(), 1);
        let base = FiniteFieldExtension::new(7, &[2, 1]).unwrap();
        assert_eq!(
            base.frobenius(&[0, 1], usize::MAX).unwrap().coefficients(),
            &[5]
        );
        assert_eq!(base.trace(&[0, 1]).unwrap(), 5);
        assert_eq!(base.norm(&[0, 1]).unwrap(), 5);
    }

    #[test]
    fn cycle_degrees_use_squarefree_frobenius_factors() {
        let field = PrimeField::new(101).unwrap();
        let linear = FiniteFieldPolynomial::from_coefficients(field, &[1, 1]).unwrap();
        let quadratic = FiniteFieldPolynomial::from_coefficients(field, &[99, 0, 1]).unwrap();
        let product = linear.multiply(&quadratic).unwrap();
        assert_eq!(
            squarefree_factor_degrees(product.clone()).unwrap(),
            Some(vec![1, 2])
        );
        assert_eq!(
            squarefree_factor_degrees(product.multiply(&linear).unwrap()).unwrap(),
            None
        );
    }

    #[test]
    fn rejects_invalid_extension_inputs() {
        assert!(matches!(
            FiniteFieldExtension::new(9, &[1, 1]),
            Err(AntError::NotPrime(9))
        ));
        for modulus in [&[][..], &[2], &[2, 2], &[4, 0, 1], &[1, 2, 1]] {
            assert!(matches!(
                FiniteFieldExtension::new(5, modulus),
                Err(AntError::InvalidInput(_))
            ));
        }
        let mut too_large = vec![0; MAX_FINITE_FIELD_DEGREE / 2 + 3];
        *too_large.last_mut().unwrap() = 1;
        assert!(matches!(
            FiniteFieldExtension::new(5, &too_large),
            Err(AntError::ResourceLimit(_))
        ));
    }
}
