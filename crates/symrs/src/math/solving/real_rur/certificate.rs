//! Exact RUR certificate checks in the quotient algebra.

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::{Polynomial, Symbol};

use super::RurError;
use super::linear_algebra::{
    ExactWork, Matrix, add_scaled_matrix, identity_matrix, matrix_multiply, zero_matrix,
};

pub(super) fn verify_matrix_certificate(
    separator: &Matrix,
    variables: &[Matrix],
    eliminant: &[BigRational],
    coordinates: &[Vec<BigRational>],
    work: &mut ExactWork,
) -> Result<(), RurError> {
    let dimension = separator.len();
    let mut powers = Vec::with_capacity(dimension + 1);
    powers.push(identity_matrix(dimension));
    for power in 1..=dimension {
        let next = matrix_multiply(separator, &powers[power - 1], work)?;
        powers.push(next);
    }
    let relation = evaluate_matrix_polynomial(eliminant, &powers, work)?;
    if relation.iter().flatten().any(|c| !c.is_zero()) {
        return Err(RurError::InvariantViolation(
            "h(t) was nonzero in the quotient algebra",
        ));
    }
    for (variable, coefficients) in variables.iter().zip(coordinates) {
        if evaluate_matrix_polynomial(coefficients, &powers, work)? != *variable {
            return Err(RurError::InvariantViolation(
                "a coordinate polynomial differed from its variable operator",
            ));
        }
    }
    Ok(())
}
pub(super) fn evaluate_matrix_polynomial(
    coefficients: &[BigRational],
    powers: &[Matrix],
    work: &mut ExactWork,
) -> Result<Matrix, RurError> {
    let dimension = powers.first().map(Vec::len).unwrap_or(0);
    let mut result = zero_matrix(dimension);
    for (power, coefficient) in coefficients.iter().enumerate() {
        let matrix = powers.get(power).ok_or(RurError::InvariantViolation(
            "a polynomial exceeded the computed matrix powers",
        ))?;
        add_scaled_matrix(&mut result, matrix, coefficient, work)?;
    }
    Ok(result)
}

// Substitution is carried out in Q[t]/(h), so a zero remainder proves every
// returned real-root tuple satisfies each original generator exactly.
pub(super) fn verify_original_generator_substitution(
    generators: &[Polynomial],
    sorted_variables: &[Symbol],
    coordinates: &[Vec<BigRational>],
    eliminant: &[BigRational],
    work: &mut ExactWork,
) -> Result<(), RurError> {
    let dimension = eliminant.len() - 1;
    for generator in generators {
        let mut sum = vec![BigRational::zero(); dimension];
        for (exponents, coefficient) in generator.terms() {
            let mut term = vec![BigRational::zero(); dimension];
            term[0] = BigRational::one();
            for (symbol, exponent) in generator.variables().iter().zip(exponents) {
                if *exponent == 0 {
                    continue;
                }
                let index = sorted_variables.binary_search(symbol).map_err(|_| {
                    RurError::InvariantViolation("a generator variable disappeared")
                })?;
                let power = polynomial_power_mod(&coordinates[index], *exponent, eliminant, work)?;
                term = polynomial_multiply_mod(&term, &power, eliminant, work)?;
            }
            for (result, value) in sum.iter_mut().zip(term) {
                if value.is_zero() {
                    continue;
                }
                work.bump()?;
                *result += coefficient * value;
                work.check_rational(result)?;
            }
        }
        if sum.iter().any(|coefficient| !coefficient.is_zero()) {
            return Err(RurError::InvariantViolation(
                "an original generator did not vanish after RUR substitution",
            ));
        }
    }
    Ok(())
}

pub(super) fn polynomial_power_mod(
    polynomial: &[BigRational],
    mut exponent: u32,
    eliminant: &[BigRational],
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, RurError> {
    let dimension = eliminant.len() - 1;
    let mut result = vec![BigRational::zero(); dimension];
    result[0] = BigRational::one();
    let mut factor = polynomial.to_vec();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = polynomial_multiply_mod(&result, &factor, eliminant, work)?;
        }
        exponent >>= 1;
        if exponent > 0 {
            factor = polynomial_multiply_mod(&factor, &factor, eliminant, work)?;
        }
    }
    Ok(result)
}

pub(super) fn polynomial_multiply_mod(
    left: &[BigRational],
    right: &[BigRational],
    eliminant: &[BigRational],
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, RurError> {
    let dimension = eliminant.len() - 1;
    if eliminant.last() != Some(&BigRational::one()) {
        return Err(RurError::InvariantViolation("RUR eliminant was not monic"));
    }
    let mut product = vec![BigRational::zero(); dimension * 2 - 1];
    for (left_power, left_value) in left.iter().enumerate() {
        if left_value.is_zero() {
            continue;
        }
        for (right_power, right_value) in right.iter().enumerate() {
            if right_value.is_zero() {
                continue;
            }
            work.bump()?;
            product[left_power + right_power] += left_value * right_value;
            work.check_rational(&product[left_power + right_power])?;
        }
    }
    for power in (dimension..product.len()).rev() {
        let leading = product[power].clone();
        if leading.is_zero() {
            continue;
        }
        let offset = power - dimension;
        for (lower_power, coefficient) in eliminant.iter().take(dimension).enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            work.bump()?;
            product[offset + lower_power] -= &leading * coefficient;
            work.check_rational(&product[offset + lower_power])?;
        }
        product[power] = BigRational::zero();
    }
    product.truncate(dimension);
    Ok(product)
}
