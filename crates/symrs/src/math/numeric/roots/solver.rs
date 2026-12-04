//! The bounded complex Newton solver and its precision bookkeeping.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;

use crate::math::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, MAX_BINARY_PRECISION_BITS,
    NumericEvaluationError, RealAlgebraicLimits, evaluate_complex, real_roots_with_limits,
    refine_real_algebraic_to_width,
};
use crate::{Expr, Polynomial, Symbol};

use super::certification::{
    RealRootMatch, approximate_residual_is_small, evaluate_high_precision, exact_rational_root,
    exact_residual, matching_real_root, nearby_proved_real_root,
};
use super::expression::{estimate_degree, inspect_expression};
use super::polynomial::{
    check_multiplicity, check_root_separation, derivative_coefficients, polynomial_data,
    power_of_two_reciprocal,
};
use super::{
    ApproximateRoot, MAX_NUMERICAL_ROOT_DEGREE, MAX_NUMERICAL_ROOT_ITERATIONS,
    NUMERICAL_ROOT_GUARD_BITS, NumericalRootError, NumericalRootFailure, NumericalRootResult,
    RootPrecisionEvidence,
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
    let symbols = inspect_expression(expression)?;
    for symbol in symbols {
        if &symbol != variable {
            return Err(NumericalRootError::OtherVariable {
                name: symbol.name().to_owned(),
            });
        }
    }

    let work_precision = BinaryPrecision::new(
        precision
            .bits()
            .saturating_add(NUMERICAL_ROOT_GUARD_BITS)
            .min(MAX_BINARY_PRECISION_BITS),
    )?;
    let work_start = reprecision_complex(start, work_precision)?;
    let mut bindings = BTreeMap::new();
    bindings.insert(variable.clone(), work_start.clone());
    evaluate_complex(expression, &bindings, work_precision).map_err(map_start_error)?;

    if !expression.domain_conditions().is_empty() {
        return Err(NumericalRootError::UnsupportedExpression);
    }
    let estimated_degree = estimate_degree(expression, variable, 0)?;
    let polynomial =
        Polynomial::from_expr(expression).map_err(|_| NumericalRootError::UnsupportedExpression)?;
    let data = polynomial_data(polynomial, variable, estimated_degree)?;
    if data.coefficients.is_empty() {
        return Err(NumericalRootError::InfiniteRootSet);
    }

    let degree = data.coefficients.len() - 1;
    if degree == 0 {
        return Err(NumericalRootError::NonConvergent {
            iterations: 0,
            failure: NumericalRootFailure::ZeroDerivative,
        });
    }

    let algebraic_limits = numerical_algebraic_limits();
    check_multiplicity(&data.polynomial)?;
    check_root_separation(&data, variable, precision)?;
    let real_roots = real_roots_with_limits(&data.polynomial, algebraic_limits)?;
    let derivative = derivative_coefficients(&data.coefficients);
    let tolerance = residual_tolerance(precision);
    let tolerance_squared = &tolerance * &tolerance;
    let output_start = reprecision_complex(start, precision)?;
    if let Some(root) = exact_rational_root(&data, variable, &output_start, algebraic_limits)? {
        return Ok(root);
    }

    let mut current = work_start;
    for iteration in 0..MAX_NUMERICAL_ROOT_ITERATIONS {
        let value = evaluate_high_precision(&data.coefficients, &current, work_precision)?;
        if approximate_residual_is_small(&value, &tolerance)? {
            let candidate = reprecision_complex(&current, precision)?;
            let residual = exact_residual(&data.coefficients, &candidate);
            if residual.squared_magnitude() <= tolerance_squared {
                if residual.real.is_zero()
                    && residual.imaginary.is_zero()
                    && let Some(root) =
                        exact_rational_root(&data, variable, &candidate, algebraic_limits)?
                {
                    return Ok(root);
                }
                if candidate.imaginary().is_zero() {
                    match matching_real_root(
                        &real_roots,
                        candidate.real(),
                        precision,
                        algebraic_limits,
                    )? {
                        RealRootMatch::One(mut root) => {
                            let maximum_width = power_of_two_reciprocal(precision.bits());
                            refine_real_algebraic_to_width(
                                &mut root,
                                &maximum_width,
                                algebraic_limits,
                            )?;
                            return Ok(NumericalRootResult::ProvedReal(root));
                        }
                        RealRootMatch::Several(count) => {
                            return Err(
                                NumericalRootError::InsufficientPrecisionToDistinguishRoots {
                                    requested_bits: precision.bits(),
                                    evidence: RootPrecisionEvidence::NearbyRealRoots { count },
                                },
                            );
                        }
                        RealRootMatch::None => {}
                    }
                }
                return Ok(NumericalRootResult::Approximate(ApproximateRoot {
                    value: candidate,
                    residual,
                    iterations: iteration,
                    precision,
                }));
            }
        }

        let derivative_value = evaluate_high_precision(&derivative, &current, work_precision)?;
        if derivative_value.is_zero() {
            if let Some(root) =
                nearby_proved_real_root(&real_roots, &current, precision, algebraic_limits)?
            {
                return Ok(root);
            }
            return Err(NumericalRootError::NonConvergent {
                iterations: iteration,
                failure: NumericalRootFailure::ZeroDerivative,
            });
        }
        let step = value.checked_div(&derivative_value)?;
        let next = current.checked_sub(&step)?;
        if next == current {
            if let Some(root) =
                nearby_proved_real_root(&real_roots, &current, precision, algebraic_limits)?
            {
                return Ok(root);
            }
            return Err(NumericalRootError::NonConvergent {
                iterations: iteration,
                failure: NumericalRootFailure::Stagnation,
            });
        }
        current = next;
    }

    if let Some(root) = nearby_proved_real_root(&real_roots, &current, precision, algebraic_limits)?
    {
        return Ok(root);
    }

    Err(NumericalRootError::NonConvergent {
        iterations: MAX_NUMERICAL_ROOT_ITERATIONS,
        failure: NumericalRootFailure::IterationLimit,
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

fn numerical_algebraic_limits() -> RealAlgebraicLimits {
    RealAlgebraicLimits {
        max_degree: MAX_NUMERICAL_ROOT_DEGREE,
        ..RealAlgebraicLimits::default()
    }
}

fn residual_tolerance(precision: BinaryPrecision) -> BigRational {
    power_of_two_reciprocal(precision.bits().saturating_sub(2).max(2))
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
