//! Bounded scalar calculus shared by diffusion models and their derived equations.

use symrs::{
    DifferentiationError, Expr, Symbol, SymbolicMatrixError, differentiate, simplify_full,
};
use thiserror::Error;

const MAX_EXPRESSION_NODES: usize = 2_048;
const MAX_EXPRESSION_BYTES: usize = 256 * 1024;

/// Failure to construct or operate on a symbolic diffusion.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SdeError {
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
    check_expression(value)?;
    if !value.contains_symbol(coordinate) {
        return Ok(Expr::integer(0).with_conditions(value.domain_conditions().iter().cloned()));
    }
    let derivative = differentiate(value, coordinate)?;
    check_expression(&derivative)?;
    Ok(derivative)
}

pub(super) fn checked_simplify(value: Expr) -> Result<Expr, SdeError> {
    check_expression(&value)?;
    Ok(simplify_full(&value, None))
}

pub(super) fn check_expression(expression: &Expr) -> Result<(), SdeError> {
    if expression.node_count() > MAX_EXPRESSION_NODES {
        return Err(SdeError::Limit {
            resource: "expression DAG nodes",
            limit: MAX_EXPRESSION_NODES,
        });
    }
    if expression.estimated_size_bytes() > MAX_EXPRESSION_BYTES {
        return Err(SdeError::Limit {
            resource: "expression DAG bytes",
            limit: MAX_EXPRESSION_BYTES,
        });
    }
    Ok(())
}
