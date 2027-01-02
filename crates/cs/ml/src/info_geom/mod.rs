//! Exact information geometry, finite-law divergences, privacy, and strategic games.
//!
//! [`FiniteLaw`] handles an explicit rational probability simplex, including zero
//! masses. [`ExponentialFamily`] describes full natural charts of minimal finite
//! families; its dual operations use expectation coordinates at known natural
//! parameters. The [`privacy`] and [`games`] modules state the adjacency,
//! equilibrium, or dynamics assumptions needed for their guarantees.

mod family;
mod finite;
pub mod games;
pub mod privacy;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::{Expr, ExprError, ln};
use thiserror::Error;

pub use family::{ExponentialFamily, ExponentialPoint};
pub use finite::{Divergence, ExtendedValue, FiniteLaw, ScoringRule};

/// Invalid inputs or failures in the underlying exact expression and geometry engines.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum InformationGeometryError {
    #[error("{0}")]
    InvalidInput(&'static str),
    #[error("expected {expected} coordinates, got {actual}")]
    Dimension { expected: usize, actual: usize },
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Probability(#[from] symrs_stats::ProbabilityError),
    #[error(transparent)]
    Geometry(#[from] symrs_diffgeom::GeometryError),
    #[error(transparent)]
    Matrix(#[from] symrs::math::SymbolicMatrixError),
}

fn normalize(value: &BigRational) -> Result<BigRational, ExprError> {
    if value.denom().is_zero() {
        return Err(ExprError::ZeroDenominator);
    }
    Ok(value.reduced())
}

fn ln_positive(value: Expr) -> Expr {
    if value.as_rational().is_some_and(One::is_one) {
        Expr::integer(0).with_conditions(value.domain_conditions().iter().cloned())
    } else {
        ln(value)
    }
}

#[cfg(test)]
mod tests;
