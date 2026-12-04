//! Standard-monomial bases of reduced zero-dimensional quotients.

use crate::Symbol;
use crate::math::GroebnerBasis;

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
    enumerate_monomial_box(0, &bounds, &mut candidate, leading, &mut standard, limits)?;
    if standard.is_empty() {
        return Err(RurError::InvariantViolation(
            "a proper zero-dimensional ideal had an empty standard basis",
        ));
    }
    if standard.len() > limits.max_quotient_dimension {
        return Err(resource_error(
            RurResource::QuotientDimension,
            limits.max_quotient_dimension,
        ));
    }
    standard.sort_unstable();
    if standard.first().is_none_or(|m| m.iter().any(|e| *e != 0)) {
        return Err(RurError::InvariantViolation(
            "the constant monomial was absent from the quotient basis",
        ));
    }
    Ok(standard)
}

fn enumerate_monomial_box(
    variable: usize,
    bounds: &[u32],
    candidate: &mut [u32],
    leading: &[Vec<u32>],
    standard: &mut Vec<Vec<u32>>,
    limits: RurLimits,
) -> Result<(), RurError> {
    if variable == bounds.len() {
        if !leading
            .iter()
            .any(|monomial| monomial_divides(monomial, candidate))
        {
            standard.push(candidate.to_vec());
            if standard.len() > limits.max_quotient_dimension {
                return Err(resource_error(
                    RurResource::QuotientDimension,
                    limits.max_quotient_dimension,
                ));
            }
        }
        return Ok(());
    }
    for exponent in 0..bounds[variable] {
        candidate[variable] = exponent;
        enumerate_monomial_box(variable + 1, bounds, candidate, leading, standard, limits)?;
    }
    Ok(())
}

fn monomial_divides(divisor: &[u32], multiple: &[u32]) -> bool {
    divisor.len() == multiple.len() && divisor.iter().zip(multiple).all(|(a, b)| a <= b)
}
