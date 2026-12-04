//! Quotient-ring multiplication operators over the standard-monomial basis.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::One;

use crate::math::GroebnerBasis;
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

use super::RurError;
use super::linear_algebra::{ExactWork, Matrix, identity_matrix, matrix_multiply, zero_matrix};

pub(super) fn build_variable_matrices(
    basis: &GroebnerBasis,
    variables: &[Symbol],
    monomials: &[Vec<u32>],
    indices: &BTreeMap<Vec<u32>, usize>,
    work: &mut ExactWork,
) -> Result<Vec<Matrix>, RurError> {
    let dimension = monomials.len();
    let mut result = Vec::with_capacity(variables.len());
    for variable_index in 0..variables.len() {
        let mut matrix = zero_matrix(dimension);
        for (column, monomial) in monomials.iter().enumerate() {
            let mut product = monomial.clone();
            product[variable_index] = product[variable_index]
                .checked_add(1)
                .ok_or(RurError::InvariantViolation("monomial exponent overflow"))?;
            let polynomial = Polynomial {
                variables: variables.to_vec(),
                terms: BTreeMap::from([(Monomial(product.into_boxed_slice()), BigRational::one())]),
            };
            let remainder = basis.normal_form(&polynomial)?;
            for (term, coefficient) in remainder.terms {
                let mut exponents = vec![0; variables.len()];
                for (symbol, exponent) in remainder.variables.iter().zip(term.0.iter()) {
                    let index = variables.binary_search(symbol).map_err(|_| {
                        RurError::InvariantViolation(
                            "normal form introduced an undeclared variable",
                        )
                    })?;
                    exponents[index] = *exponent;
                }
                let row = indices.get(&exponents).ok_or(RurError::InvariantViolation(
                    "normal form contained a nonstandard monomial",
                ))?;
                work.bump()?;
                matrix[*row][column] += coefficient;
                work.check_rational(&matrix[*row][column])?;
            }
        }
        result.push(matrix);
    }
    Ok(result)
}

pub(super) fn build_basis_multiplication_matrices(
    monomials: &[Vec<u32>],
    indices: &BTreeMap<Vec<u32>, usize>,
    variables: &[Matrix],
    work: &mut ExactWork,
) -> Result<Vec<Matrix>, RurError> {
    let dimension = monomials.len();
    let mut result = vec![identity_matrix(dimension)];
    for monomial in monomials.iter().skip(1) {
        let variable =
            monomial
                .iter()
                .rposition(|e| *e > 0)
                .ok_or(RurError::InvariantViolation(
                    "nonconstant standard monomial had no positive exponent",
                ))?;
        let mut parent = monomial.clone();
        parent[variable] -= 1;
        let parent_index = indices.get(&parent).ok_or(RurError::InvariantViolation(
            "standard monomial parent was not standard",
        ))?;
        let product = matrix_multiply(&result[*parent_index], &variables[variable], work)?;
        result.push(product);
    }
    Ok(result)
}
