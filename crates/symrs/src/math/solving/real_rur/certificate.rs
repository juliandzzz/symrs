//! Coordinate-polynomial root selection and exact RUR certificate verification.

use std::borrow::Cow;
use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::{RealAlgebraic, RealAlgebraicLimits};
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

use super::linear_algebra::{ExactWork, Matrix, matrix_multiply, matrix_vector};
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
        crate::check_cancelled()?;
        let (lower, upper) = evaluate_polynomial_interval(coefficients, parameter_root);
        let mut selected = None;
        let mut matches = 0;
        for candidate in candidates {
            let above_lower = candidate.compare_rational_with_limits(&lower, limits)?;
            let below_upper = candidate.compare_rational_with_limits(&upper, limits)?;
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

// The nonsingular Krylov solve proved that e, Te, ..., T^(d-1)e span
// the quotient, where e is the class of 1. Two maps commuting with T
// agree on this entire basis iff they agree on e. Check commutation
// explicitly so this proof does not rely on the candidate operators.
pub(super) fn verify_matrix_certificate(
    separator: &Matrix,
    variables: &[Matrix],
    eliminant: &[BigRational],
    coordinates: &[Vec<BigRational>],
    work: &mut ExactWork,
) -> Result<(), RurError> {
    let dimension = separator.len();
    let mut power = vec![BigRational::zero(); dimension];
    power[0] = BigRational::one();
    let mut krylov = vec![vec![BigRational::zero(); dimension]; dimension];
    for column in 0..dimension {
        for (row, value) in krylov.iter_mut().zip(&power) {
            row[column].clone_from(value);
        }
        power = matrix_vector(separator, &power, work)?;
    }
    let relation = matrix_vector(&krylov, &eliminant[..dimension], work)?;
    if !eliminant[dimension].is_one() || relation.into_iter().zip(power).any(|(s, t)| s != -t) {
        return Err(RurError::InvariantViolation(
            "h(t) was nonzero in the quotient algebra",
        ));
    }
    for (variable, coefficients) in variables.iter().zip(coordinates) {
        let image = matrix_vector(&krylov, coefficients, work)?;
        if image.iter().ne(variable.iter().map(|row| &row[0]))
            || matrix_multiply(separator, variable, work)?
                != matrix_multiply(variable, separator, work)?
        {
            return Err(RurError::InvariantViolation(
                "a coordinate polynomial differed from its variable operator",
            ));
        }
    }
    Ok(())
}

// Each M_i was verified equal to g_i(T). Evaluating a generator on the
// unit vector therefore computes exactly its residue in Q[t]/(h), in the
// original standard-monomial basis rather than the denser power basis.
pub(super) fn verify_original_generator_substitution(
    generators: &[Polynomial],
    sorted_variables: &[Symbol],
    matrices: &[Matrix],
    dimension: usize,
    work: &mut ExactWork,
) -> Result<(), RurError> {
    for generator in generators {
        crate::check_cancelled()?;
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
                term = apply_power(&matrices[index], *exponent, term, work)?;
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

fn apply_power(
    matrix: &Matrix,
    mut exponent: u32,
    mut vector: Vec<BigRational>,
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, RurError> {
    // Up to d matrix-vector products cost no more than a matrix square.
    let mut power = Cow::Borrowed(matrix);
    while exponent as usize > matrix.len() {
        if exponent & 1 == 1 {
            vector = matrix_vector(&power, &vector, work)?;
        }
        power = Cow::Owned(matrix_multiply(&power, &power, work)?);
        exponent >>= 1;
    }
    for _ in 0..exponent {
        vector = matrix_vector(&power, &vector, work)?;
    }
    Ok(vector)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_the_unit_vector_alone_is_not_an_operator_certificate() {
        let q = |x: i32| BigRational::from_integer(x.into());
        let separator = vec![vec![q(0), q(2)], vec![q(1), q(0)]];
        let mut wrong = separator.clone();
        wrong[0][1] = q(3);
        let mut work = ExactWork::new(Default::default());
        let result = verify_matrix_certificate(
            &separator,
            &[wrong],
            &[q(-2), q(0), q(1)],
            &[vec![q(0), q(1)]],
            &mut work,
        );
        assert!(matches!(result, Err(RurError::InvariantViolation(_))));
    }
}
