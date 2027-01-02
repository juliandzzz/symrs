//! Exact equations, comparisons, real-root isolation and numerical refinement.

pub mod domain;
pub mod exact;
pub mod inequalities;
pub mod numeric_root;
pub mod rational_inequalities;
pub mod roots;
pub mod semialgebraic;

pub use domain::{
    Completeness, SolutionBranch, SolutionSet, SolutionValue, SolveDomain, solve_in_domain,
};

use crate::math::{declarations::DeclarationError, simplify::BridgeError};

/// Failures while lowering or solving a system of expressions.
#[derive(Debug, thiserror::Error)]
pub enum SolveError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    ResourceLimit(String),
    #[error("{0}")]
    Unsupported(&'static str),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Declarations(#[from] DeclarationError),
    #[error(transparent)]
    Bridge(#[from] BridgeError),
}

impl SolveError {
    fn invalid(reason: impl std::fmt::Display) -> Self {
        Self::Invalid(reason.to_string())
    }

    fn limit(reason: impl std::fmt::Display) -> Self {
        Self::ResourceLimit(reason.to_string())
    }
}

type SolveResult<T> = Result<T, SolveError>;
