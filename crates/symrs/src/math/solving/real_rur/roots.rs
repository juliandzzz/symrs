//! Coordinate-polynomial construction and exact real-root selection.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::Zero;

use crate::math::{RealAlgebraic, RealAlgebraicLimits};
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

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
