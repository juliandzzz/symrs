//! Scalar calculus shared by diffusion models and their derived equations.

use symrs::math::{DifferentiationError, SymbolicMatrixError};
use symrs::{Expr, Symbol, differentiate, simplify_full};
use thiserror::Error;

/// Failure to construct or operate on a symbolic diffusion.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SdeError {
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    #[error("the system needs distinct coordinates, including time, and at least one state")]
    InvalidCoordinates,
    #[error(
        "{states} states require {states} drift entries and diffusion rows (got {drift} and {rows})"
    )]
    Shape {
        states: usize,
        drift: usize,
        rows: usize,
    },
    #[error("response-momentum vector length {got} does not match state dimension {expected}")]
    ResponseShape { expected: usize, got: usize },
    #[error("SDE {resource} exceeds the limit of {limit}")]
    Limit {
        resource: &'static str,
        limit: usize,
    },
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

pub(super) fn partial(value: &Expr, coordinate: &Symbol) -> Result<Expr, SdeError> {
    symrs::check_cancelled()?;
    if !value.contains_symbol(coordinate) {
        return Ok(Expr::integer(0).with_conditions(value.domain_conditions().iter().cloned()));
    }
    Ok(differentiate(value, coordinate)?)
}

pub(super) fn checked_simplify(value: Expr) -> Result<Expr, SdeError> {
    symrs::check_cancelled()?;
    let result = simplify_full(&value, None);
    symrs::check_cancelled()?;
    Ok(result)
}
