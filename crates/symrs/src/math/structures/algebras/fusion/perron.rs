use num_rational::BigRational;
use symrs_algebra::linear::{CanonicalRing, charpoly, normal_forms::DenseMatrix};
use symrs_algebra::{
    AlgExtElem, AlgebraicExtension, AlgebraicRoot, FactorizationError, FactorizationOutcome,
    UniPolynomial, factor_univariate_polynomial,
};
use symrs_core::Symbol;

use super::FusionError;

pub(super) fn dimensions(
    matrix: &DenseMatrix<BigRational>,
) -> Result<Vec<AlgExtElem>, FusionError> {
    let coefficients = charpoly::characteristic_polynomial_with(&CanonicalRing, matrix)?
        .expect("square sum of fusion matrices");
    let charpoly = UniPolynomial::from_coefficients(coefficients.into_iter().rev());
    let root = largest_root(&charpoly)?;
    let field = AlgebraicExtension::from_root(&root);
    let adjugate_column = perron_column(matrix, &charpoly, &field)?;
    let vacuum = &adjugate_column[0];
    adjugate_column
        .iter()
        .map(|entry| Ok(entry.div(vacuum)?))
        .collect()
}

fn largest_root(poly: &UniPolynomial) -> Result<AlgebraicRoot, FusionError> {
    let variable = Symbol::new("fusion_eigenvalue");
    let degree = poly.coefficients().len() - 1;
    let FactorizationOutcome::Complete(factors) = factor_univariate_polynomial(
        &poly.to_polynomial(&variable),
    )
    .map_err(|error| match error {
        FactorizationError::Cancelled(reason) => FusionError::Cancelled(reason),
        _ => FusionError::Invalid("PF characteristic polynomial factorization failed"),
    })?
    else {
        return Err(FusionError::Invalid(
            "PF characteristic polynomial factorization incomplete",
        ));
    };
    let mut largest: Option<AlgebraicRoot> = None;
    for factor in factors.factors() {
        let factor = UniPolynomial::from_polynomial(factor.polynomial(), &variable, degree)
            .expect("factors of a univariate polynomial are univariate");
        // The sum of fusion matrices is symmetric by rigidity, so all roots are real.
        let mut candidate = AlgebraicRoot::new(
            factor.coefficients().iter().cloned(),
            factor.coefficients().len() - 2,
        )?;
        if let Some(current) = &mut largest {
            let mut digits = 1;
            while candidate.interval().0 < current.interval().1
                && current.interval().0 < candidate.interval().1
            {
                candidate.refine(digits);
                current.refine(digits);
                digits *= 2;
            }
            if candidate.interval().1 <= current.interval().0 {
                continue;
            }
        }
        largest = Some(candidate);
    }
    largest.ok_or(FusionError::Invalid("missing PF eigenvalue"))
}

// Apply charpoly(X)/(X - lambda) to the vacuum basis vector by synthetic division
// followed by Horner evaluation. This is a nonzero multiple of the PF projector.
fn perron_column(
    matrix: &DenseMatrix<BigRational>,
    charpoly: &UniPolynomial,
    field: &AlgebraicExtension,
) -> Result<Vec<AlgExtElem>, FusionError> {
    let eigenvalue = field.generator();
    let mut quotient = field.one();
    let mut vector = vec![field.zero(); matrix.rows()];
    vector[0] = quotient.clone();
    for coefficient in charpoly.coefficients()[1..matrix.rows()].iter().rev() {
        quotient = quotient
            .mul(&eigenvalue)?
            .add(&field.from_rational(coefficient.clone()))?;
        vector = matrix
            .as_slice()
            .chunks_exact(matrix.cols())
            .map(|row| {
                row.iter()
                    .zip(&vector)
                    .try_fold(field.zero(), |acc, (weight, x)| {
                        acc.add(&x.mul(&field.from_rational(weight.clone()))?)
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        vector[0] = vector[0].add(&quotient)?;
    }
    Ok(vector)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::fusion::FusionRing;

    #[test]
    fn positive_perron_character_satisfies_fusion_in_multiple_families() {
        let ty =
            FusionRing::tambara_yamagami(&[vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]]).unwrap();
        for ring in [
            FusionRing::fibonacci(),
            FusionRing::ising(),
            FusionRing::cyclic(3).unwrap(),
            ty,
            FusionRing::su2(4).unwrap(),
        ] {
            let d = ring.perron_dimensions().unwrap();
            let field = d[0].field();
            assert!(d[0].is_one());
            for a in ring.simples() {
                for b in ring.simples() {
                    let sum = ring.simples().fold(field.zero(), |acc, c| {
                        let n = field.from_rational(BigRational::from_integer(
                            ring.n(a, b, c).clone().into(),
                        ));
                        acc.add(&d[c].mul(&n).unwrap()).unwrap()
                    });
                    assert_eq!(sum, d[a].mul(&d[b]).unwrap());
                }
            }
        }
    }
}
