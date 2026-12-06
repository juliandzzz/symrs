//! Coordinate-polynomial root selection and exact RUR certificate verification.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::{RealAlgebraic, RealAlgebraicLimits};
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

use super::linear_algebra::{
    ExactWork, Matrix, add_scaled_matrix, identity_matrix, matrix_multiply, zero_matrix,
};
use super::{RurError, RurResource, resource_error};

pub(super) fn fresh_parameter(variables: &[Symbol]) -> Symbol {
    let mut name = String::from("t");
    while variables.iter().any(|variable| variable.name() == name) {
        name.push('_');
    }
    Symbol::new(name)
}
pub(super) fn univariate_polynomial(variable: &Symbol, coefficients: &[BigRational]) -> Polynomial {
    let terms = coefficients
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(power, c)| {
            (
                Monomial(
                    vec![u32::try_from(power).expect("RUR degree fits u32")].into_boxed_slice(),
                ),
                c.clone(),
            )
        })
        .collect();
    Polynomial {
        variables: vec![variable.clone()],
        terms,
    }
}

pub(super) fn select_coordinate_root(
    coefficients: &[BigRational],
    candidates: &[RealAlgebraic],
    parameter_root: &mut RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RurError> {
    if candidates.is_empty() {
        return Err(RurError::InvariantViolation(
            "a real parameter root had no real coordinate root",
        ));
    }
    for refinement in 0..=limits.max_refinements {
        let (lower, upper) = evaluate_polynomial_interval(coefficients, parameter_root);
        let lower_value = RealAlgebraic::from_rational_with_limits(lower, limits)?;
        let upper_value = RealAlgebraic::from_rational_with_limits(upper, limits)?;
        let mut selected = None;
        let mut matches = 0;
        for candidate in candidates {
            let above_lower = candidate.compare_with_limits(&lower_value, limits)?;
            let below_upper = candidate.compare_with_limits(&upper_value, limits)?;
            if above_lower != Ordering::Less && below_upper != Ordering::Greater {
                matches += 1;
                selected = Some(candidate);
            }
        }
        if matches == 1 {
            return Ok(selected.expect("one matching coordinate root").clone());
        }
        if refinement == limits.max_refinements {
            return Err(resource_error(
                RurResource::CoordinateSeparation,
                limits.max_refinements,
            ));
        }
        parameter_root.refine_with_limits(limits)?;
    }
    Err(RurError::InvariantViolation(
        "coordinate-root refinement loop exited unexpectedly",
    ))
}

fn evaluate_polynomial_interval(
    coefficients: &[BigRational],
    value: &RealAlgebraic,
) -> (BigRational, BigRational) {
    let alpha = (
        value.isolating_interval().lower().clone(),
        value.isolating_interval().upper().clone(),
    );
    let mut result = (BigRational::zero(), BigRational::zero());
    for coefficient in coefficients.iter().rev() {
        result = multiply_intervals(&result, &alpha);
        result.0 += coefficient;
        result.1 += coefficient;
    }
    result
}

fn multiply_intervals(
    left: &(BigRational, BigRational),
    right: &(BigRational, BigRational),
) -> (BigRational, BigRational) {
    let products = [
        &left.0 * &right.0,
        &left.0 * &right.1,
        &left.1 * &right.0,
        &left.1 * &right.1,
    ];
    (
        products
            .iter()
            .min()
            .expect("four endpoint products")
            .clone(),
        products
            .iter()
            .max()
            .expect("four endpoint products")
            .clone(),
    )
}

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
