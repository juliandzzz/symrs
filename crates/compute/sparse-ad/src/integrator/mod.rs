//! Fixed-step real ODE integrators for compiled symbolic models.
//!
//! Use [`SeparableHamiltonian`] with [`SymplecticMethod`] for an autonomous
//! canonical Hamiltonian `H(q, p) = T(p) + V(q)`. For a general first-order
//! system `y' = f(t, y)`, use [`GaussLegendre4`]. Models and their analytical
//! derivatives must be supported by the
//! [positional binary64 optimizer](symrs::math::optimize_for_evaluation_with_variables);
//! unsupported expressions and symbolic domain conditions are rejected.

use symrs::math::{OptimizationError, OptimizedProgram};
use symrs_core::Symbol;
use thiserror::Error;

use crate::ad::SparseAdError;

mod gauss_legendre;
mod hamiltonian;

pub use gauss_legendre::{GaussLegendre4, NewtonOptions};
pub use hamiltonian::{SeparableHamiltonian, SymplecticMethod};

/// Failure to compile or step a symbolic ODE model.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum IntegratorError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(
        "expected equal position and momentum lists of length 1..={maximum}, got {positions} and {momenta}"
    )]
    HamiltonianDimension {
        positions: usize,
        momenta: usize,
        maximum: usize,
    },
    #[error("symbol {0:?} is declared as both a position and a momentum")]
    SharedCanonicalSymbol(Symbol),
    #[error("Gauss–Legendre state dimension must be in 1..={maximum}, got {actual}")]
    OdeDimension { actual: usize, maximum: usize },
    #[error("expected {states} right-hand sides, got {equations}")]
    EquationCount { states: usize, equations: usize },
    #[error("expected {expected} {field} values, got {actual}")]
    StateDimension {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("{0} must be finite")]
    NonFiniteInput(&'static str),
    #[error("step size must be finite and nonzero")]
    InvalidStep,
    #[error(
        "Newton requires a positive finite absolute tolerance, a nonnegative finite relative tolerance, and at least one iteration"
    )]
    InvalidNewtonOptions,
    #[error("nonfinite value while evaluating or stepping the model")]
    NonFiniteResult,
    #[error("singular Gauss–Legendre Newton matrix")]
    SingularNewtonMatrix,
    #[error("Gauss–Legendre Newton iteration did not converge after {iterations} corrections")]
    NewtonDidNotConverge { iterations: usize },
    #[error(transparent)]
    Differentiation(#[from] SparseAdError),
    #[error(transparent)]
    Compilation(#[from] OptimizationError),
}

fn validate_state(
    values: &[f64],
    expected: usize,
    field: &'static str,
) -> Result<(), IntegratorError> {
    if values.len() != expected {
        return Err(IntegratorError::StateDimension {
            field,
            expected,
            actual: values.len(),
        });
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(IntegratorError::NonFiniteInput(field));
    }
    Ok(())
}

fn validate_step(step: f64) -> Result<(), IntegratorError> {
    if step.is_finite() && step != 0.0 {
        Ok(())
    } else {
        Err(IntegratorError::InvalidStep)
    }
}

fn evaluate(program: &OptimizedProgram, point: &[f64]) -> Result<f64, IntegratorError> {
    finite(
        program
            .eval_point_f64(point)
            .expect("compiled positional arity"),
    )
}

fn finite(value: f64) -> Result<f64, IntegratorError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(IntegratorError::NonFiniteResult)
    }
}
