//! Complex polynomial Newton iteration with local output certification.

use std::collections::BTreeMap;

use num_traits::Signed;

use crate::math::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
    MAX_BINARY_PRECISION_BITS, NumericEvaluationError, evaluate_complex,
};
use crate::{Expr, Symbol};

use super::expression::inspect_expression;
use super::polynomial::{PolynomialData, power_of_two_reciprocal};
use super::{
    MAX_NUMERICAL_ROOT_ITERATIONS, NUMERICAL_ROOT_GUARD_BITS, NumericalRootError,
    NumericalRootFailure, NumericalRootResult,
};

/// Finds a root of a univariate rational polynomial from a complex Newton start.
///
/// The start and all iterates are finite binary values. The input grammar is
/// rational constants, the selected symbol, addition, multiplication, and
/// nonnegative integer powers. Negative powers and functions are rejected after
/// the start has been checked for a domain error. Real roots are upgraded to
/// Sturm-certified algebraic results when a unique root lies near a converged or
/// stalled real iterate; exact Gaussian-rational roots are verified by substitution.
///
/// An approximate result carries the exact polynomial residual at its dyadic
/// value. This residual is not an isolating interval and does not prove that a
/// root exists nearby.
///
/// # Errors
/// Returns typed errors for undefined starts, repeated roots, insufficient
/// precision, unsupported input, resource bounds, and non-convergence.
#[must_use = "root finding returns an exact/provisional result or a typed refusal"]
pub fn nsolve(
    expression: &Expr,
    variable: &Symbol,
    start: &HighPrecisionComplex,
    precision: BinaryPrecision,
) -> Result<NumericalRootResult, NumericalRootError> {
    inspect_expression(expression, variable)?;
    let work_precision = BinaryPrecision::new(
        (precision.bits() + NUMERICAL_ROOT_GUARD_BITS).min(MAX_BINARY_PRECISION_BITS),
    )?;
    let mut current = reprecision_complex(start, work_precision)?;
    if !expression.is_unguarded_polynomial() {
        let bindings = BTreeMap::from([(variable.clone(), current)]);
        evaluate_complex(expression, &bindings, work_precision).map_err(map_start_error)?;
        return Err(NumericalRootError::UnsupportedExpression);
    }
    let data = PolynomialData::new(expression, variable)?;
    let coefficients = data
        .dense
        .coefficients()
        .iter()
        .map(|q| {
            HighPrecisionReal::from_rational(q, work_precision).map(HighPrecisionComplex::from_real)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let tolerance = power_of_two_reciprocal(precision.bits().saturating_sub(2).max(2));
    let tolerance_squared = &tolerance * &tolerance;
    let mut iterations = 0usize;
    let failure = loop {
        crate::check_cancelled()?;
        let (value, derivative) = current.polynomial_value_derivative(&coefficients)?;
        let small = value.real().to_rational().abs() <= tolerance
            && value.imaginary().to_rational().abs() <= tolerance;
        if (iterations == 0 || small)
            && let Some(result) = data.check_candidate(
                variable,
                reprecision_complex(if iterations == 0 { start } else { &current }, precision)?,
                work_precision,
                &tolerance_squared,
                iterations,
            )?
        {
            return Ok(result);
        }
        if iterations == MAX_NUMERICAL_ROOT_ITERATIONS {
            break NumericalRootFailure::IterationLimit;
        }
        if derivative.is_zero() {
            break NumericalRootFailure::ZeroDerivative;
        }
        let step = value.checked_div(&derivative)?;
        if step.is_zero() {
            break NumericalRootFailure::Stagnation;
        }
        current = current.checked_sub(&step)?;
        iterations += 1;
    };
    if current.imaginary().is_zero() {
        let center = current.real().to_rational();
        let value = data.dense.evaluate(&center);
        if let Some(root) = data.nearby_real(&center, &value, precision, work_precision)? {
            return Ok(NumericalRootResult::ProvedReal(root));
        }
    }
    Err(NumericalRootError::NonConvergent {
        iterations,
        failure,
    })
}

fn map_start_error(error: NumericEvaluationError) -> NumericalRootError {
    let undefined = matches!(
        &error,
        NumericEvaluationError::DomainViolation(_)
            | NumericEvaluationError::HighPrecision(
                HighPrecisionError::DivisionByZero
                    | HighPrecisionError::NegativeSquareRoot
                    | HighPrecisionError::NonPositiveLogarithm
            )
    );
    if undefined {
        NumericalRootError::UndefinedStart { source: error }
    } else {
        NumericalRootError::NumericEvaluation(error)
    }
}

fn reprecision_complex(
    value: &HighPrecisionComplex,
    precision: BinaryPrecision,
) -> Result<HighPrecisionComplex, HighPrecisionError> {
    HighPrecisionComplex::new(
        value.real().with_precision(precision)?,
        value.imaginary().with_precision(precision)?,
    )
}
