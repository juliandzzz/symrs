use num_rational::BigRational;
use rayon::prelude::*;

use super::rational::{factor_rational, is_square_free};
use super::{AlgExtElem, ExtPoly, ExtensionError};
use crate::factorization::FactorizationLimits;

/// The leading coefficient times distinct monic irreducible factors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExtFactorization {
    unit: AlgExtElem,
    factors: Vec<(ExtPoly, u32)>,
}

impl ExtFactorization {
    pub fn unit(&self) -> &AlgExtElem {
        &self.unit
    }

    /// Monic irreducible factors and positive multiplicities in deterministic order.
    pub fn factors(&self) -> &[(ExtPoly, u32)] {
        &self.factors
    }

    /// Multiplies the factors and unit in the exact coefficient field.
    pub fn reconstruct(&self) -> Result<ExtPoly, ExtensionError> {
        self.factors
            .iter()
            .try_fold(ExtPoly::constant(self.unit.clone()), |product, (f, e)| {
                product.mul(&f.pow(*e)?)
            })
    }
}

/// Trager factorization over a certified simple number field.
/// A nonzero result is returned only after exact reconstruction. Norm
/// factorization is subject to the existing rational factorizer's work limits.
pub fn factor_over_extension(input: &ExtPoly) -> Result<ExtFactorization, ExtensionError> {
    let unit = input
        .leading_coefficient()
        .ok_or(ExtensionError::ZeroPolynomial)?
        .clone();
    let mut factors = Vec::new();
    for (component, multiplicity) in input.square_free()? {
        factors.extend(
            component
                .factor_square_free()?
                .into_iter()
                .map(|factor| (factor, multiplicity)),
        );
    }
    let result = ExtFactorization { unit, factors };
    if result.reconstruct()? != *input {
        return Err(ExtensionError::CertificationFailed);
    }
    Ok(result)
}

impl ExtPoly {
    fn factor_square_free(self) -> Result<Vec<Self>, ExtensionError> {
        let polynomial = self;
        let degree = polynomial
            .degree()
            .expect("nonconstant square-free component");
        if degree == 1 {
            return Ok(vec![polynomial]);
        }
        let field = polynomial.field();
        let norm_degree = degree
            .checked_mul(field.degree())
            .ok_or(ExtensionError::ResourceLimit)?;
        if norm_degree > FactorizationLimits::default().max_degree {
            return Err(ExtensionError::ResourceLimit);
        }
        let alpha = field.generator();
        // For any pair of distinct conjugate roots, their shifted roots coincide for
        // at most one shift, unless their embeddings agree (already square-free).
        let shift_bound = norm_degree * (norm_degree - 1) / 2;
        for s in 0..=shift_bound {
            let shift = alpha.mul(&field.from_rational(BigRational::from_integer(s.into())))?;
            let shifted = polynomial.shift(&shift.neg())?;
            let norm = shifted.norm()?;
            if !is_square_free(&norm) {
                continue;
            }
            let rational_factors = factor_rational(&norm)?;
            let recover = |(h, _): &(crate::univariate::UniPolynomial, u32)| {
                let gcd = shifted.gcd(&ExtPoly::embed(field, h))?;
                if gcd.is_one() {
                    return Err(ExtensionError::CertificationFailed);
                }
                gcd.shift(&shift)
            };
            // Indexed collection preserves the rational factorizer's order.
            return if rational_factors.len() >= 4 && norm_degree >= 16 {
                rational_factors.par_iter().map(recover).collect()
            } else {
                rational_factors.iter().map(recover).collect()
            };
        }
        Err(ExtensionError::CertificationFailed)
    }
}
