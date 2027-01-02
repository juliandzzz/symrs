//! Standard-monomial quotient basis, multiplication operators, and separating-form search.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::{MatrixField, dense_modular, normal_forms::DenseMatrix};

use crate::math::GroebnerBasis;
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

use super::linear_algebra::{
    ExactWork, Matrix, add_scaled_matrix, identity_matrix, matrix_multiply, matrix_vector,
    zero_matrix,
};
use super::{RurError, RurLimits, RurResource, resource_error};

pub(super) fn leading_monomials(
    basis: &GroebnerBasis,
    variables: &[Symbol],
) -> Result<Vec<Vec<u32>>, RurError> {
    basis
        .leading_monomials(variables)
        .ok_or(RurError::InvariantViolation(
            "a Gröbner variable was not declared",
        ))
}

pub(super) fn standard_monomials(
    leading: &[Vec<u32>],
    variable_count: usize,
    limits: RurLimits,
) -> Result<Vec<Vec<u32>>, RurError> {
    let mut bounds = Vec::with_capacity(variable_count);
    for variable in 0..variable_count {
        crate::check_cancelled()?;
        let bound = leading
            .iter()
            .filter_map(|monomial| {
                (monomial[variable] > 0
                    && monomial
                        .iter()
                        .enumerate()
                        .all(|(i, e)| i == variable || *e == 0))
                .then_some(monomial[variable])
            })
            .min()
            .ok_or(RurError::NonZeroDimensional)?;
        bounds.push(bound);
    }
    let box_size = bounds.iter().try_fold(1usize, |size, bound| {
        size.checked_mul(usize::try_from(*bound).ok()?)
    });
    let Some(box_size) = box_size else {
        return Err(resource_error(
            RurResource::StandardMonomialCandidates,
            limits.max_standard_monomial_candidates,
        ));
    };
    if box_size > limits.max_standard_monomial_candidates {
        return Err(resource_error(
            RurResource::StandardMonomialCandidates,
            limits.max_standard_monomial_candidates,
        ));
    }
    let mut standard = Vec::new();
    let mut candidate = vec![0; variable_count];
    for _ in 0..box_size {
        crate::check_cancelled()?;
        if !leading
            .iter()
            .any(|monomial| monomial_divides(monomial, &candidate))
        {
            if standard.len() == limits.max_quotient_dimension {
                return Err(resource_error(
                    RurResource::QuotientDimension,
                    limits.max_quotient_dimension,
                ));
            }
            standard.push(candidate.clone());
        }
        // Advance in lexicographic order without recursing once per variable.
        for (exponent, bound) in candidate.iter_mut().zip(&bounds).rev() {
            *exponent += 1;
            if *exponent < *bound {
                break;
            }
            *exponent = 0;
        }
    }
    if standard.is_empty() {
        return Err(RurError::InvariantViolation(
            "a proper zero-dimensional ideal had an empty standard basis",
        ));
    }
    if standard.first().is_none_or(|m| m.iter().any(|e| *e != 0)) {
        return Err(RurError::InvariantViolation(
            "the constant monomial was absent from the quotient basis",
        ));
    }
    Ok(standard)
}

fn monomial_divides(divisor: &[u32], multiple: &[u32]) -> bool {
    divisor.len() == multiple.len() && divisor.iter().zip(multiple).all(|(a, b)| a <= b)
}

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
            crate::check_cancelled()?;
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
        crate::check_cancelled()?;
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

pub(super) struct Separator {
    pub(super) candidate: usize,
    pub(super) coefficients: Vec<BigRational>,
    pub(super) matrix: Matrix,
    pub(super) coordinates: Vec<Vec<BigRational>>,
    pub(super) minimal_polynomial: Vec<BigRational>,
}
pub(super) fn find_separator(
    variables: &[Matrix],
    work: &mut ExactWork,
) -> Result<Separator, RurError> {
    let dimension = variables.first().map(Vec::len).unwrap_or(1);
    for candidate in 0..work.limits.max_separator_candidates {
        crate::check_cancelled()?;
        let integer = BigRational::from_integer(BigInt::from(candidate));
        let mut coefficient = BigRational::one();
        let mut coefficients = Vec::with_capacity(variables.len());
        let mut matrix = zero_matrix(dimension);
        for (index, variable) in variables.iter().enumerate() {
            coefficients.push(coefficient.clone());
            add_scaled_matrix(&mut matrix, variable, &coefficient, work)?;
            if index + 1 < variables.len() {
                coefficient *= &integer;
                work.check_rational(&coefficient)?;
            }
        }
        let mut krylov = DenseMatrix::from_fn(dimension, dimension, |_, _| BigRational::zero())?;
        let mut power = vec![BigRational::zero(); dimension];
        if dimension > 0 {
            power[0] = BigRational::one();
        }
        for j in 0..dimension {
            for i in 0..dimension {
                krylov[(i, j)] = power[i].clone();
            }
            power = matrix_vector(&matrix, &power, work)?;
        }
        // Express t^d and every coordinate in the same power basis, sharing all pivots.
        let rhs = DenseMatrix::from_fn(dimension, variables.len() + 1, |i, j| {
            if j == 0 {
                power[i].clone()
            } else {
                variables[j - 1][i][0].clone()
            }
        })?;
        let solution = if work.unbounded_arithmetic() {
            dense_modular::solve_rational(&krylov, &rhs)?
        } else {
            work.field().solve(&krylov, &rhs)?
        };
        let Some(solution) = solution else {
            continue;
        };
        let mut minimal_polynomial = (0..dimension)
            .map(|i| -&solution[(i, 0)])
            .collect::<Vec<_>>();
        minimal_polynomial.push(BigRational::one());
        let coordinates = (1..solution.cols())
            .map(|j| (0..dimension).map(|i| solution[(i, j)].clone()).collect())
            .collect();
        return Ok(Separator {
            candidate,
            coefficients,
            matrix,
            coordinates,
            minimal_polynomial,
        });
    }
    Err(resource_error(
        RurResource::SeparatorCandidates,
        work.limits.max_separator_candidates,
    ))
}
