//! Exact molecular geometry, normal-mode analysis, perturbation theory, and kinetics.
//!
//! Formula outputs are symbolic. Unresolved real-domain premises remain attached
//! as `DomainCondition`s; numerical classification never uses floating point.

pub mod geometry;
pub mod kinetics;
pub mod vpt2;
pub mod wilson;

mod domain;

use symrs::math::{AlgebraicExpressionRootError, ElementarySimplifyError, SymbolicMatrixError};
use symrs_core::{BudgetExceeded, ExprError};
use symrs_sparse_ad::ad::SparseAdError;
use thiserror::Error;

/// An inadmissible input, an unproved requirement, or a backend failure.
#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum VibrationalError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("invalid vibrational input: {0}")]
    InvalidInput(&'static str),
    #[error("required domain could not be certified: {0}")]
    Uncertified(&'static str),
    #[error("vibrational work limit reached: {0}")]
    Limit(&'static str),
    #[error("cubic coupling between exactly degenerate states {0:?} and {1:?}; use deperturbation")]
    ExactResonance(Vec<u16>, Vec<u16>),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    AlgebraicRoot(#[from] AlgebraicExpressionRootError),
    #[error(transparent)]
    Simplification(#[from] ElementarySimplifyError),
    #[error(transparent)]
    SparseDerivative(#[from] SparseAdError),
}

impl VibrationalError {
    fn work(error: BudgetExceeded, resource: &'static str) -> Self {
        match error {
            BudgetExceeded::Cancelled(reason) => Self::Cancelled(reason),
            BudgetExceeded::Exhausted { .. } | BudgetExceeded::Overflow => Self::Limit(resource),
        }
    }

    fn ladder_work(error: BudgetExceeded) -> Self {
        Self::work(error, "VPT2 ladder operations")
    }
}

pub type Result<T> = std::result::Result<T, VibrationalError>;

#[cfg(test)]
mod tests;
