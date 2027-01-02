//! Exact contraction-tree planning and dense, allocation-free C99/Rust kernel emission.

mod cost;
mod emit;
mod plan;
mod schema;

#[cfg(test)]
mod tests;

pub use cost::{OrbitalPolynomial, OrbitalPowers};
pub use emit::{generate_c99_kernel, generate_rust_kernel};
pub use plan::{ContractionPlan, ContractionTree, plan_contractions};

use super::TensorInput;

/// Bounds the exact search; exceeding a limit returns an error, never a heuristic plan.
#[derive(Clone, Copy, Debug)]
pub struct ContractionLimits {
    max_factors: usize,
    max_axes: usize,
    max_candidates: usize,
}

impl Default for ContractionLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl ContractionLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_factors: usize::MAX,
            max_axes: usize::MAX,
            max_candidates: usize::MAX,
        }
    }

    /// Set the factor bound per term.
    #[must_use]
    pub const fn with_max_factors(mut self, max_factors: usize) -> Self {
        self.max_factors = max_factors;
        self
    }

    /// Set the total output and local dummy axis bound per term.
    #[must_use]
    pub const fn with_max_axes(mut self, max_axes: usize) -> Self {
        self.max_axes = max_axes;
        self
    }

    /// Set the number of ordered child-plan pairs examined across the equation.
    #[must_use]
    pub const fn with_max_candidates(mut self, max_candidates: usize) -> Self {
        self.max_candidates = max_candidates;
        self
    }
}

/// Invalid tensor metadata, exhausted exact-search bounds, or an unsupported emission request.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ContractionError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("contraction subset table cannot represent or allocate {factors} factors")]
    SubsetOverflow { factors: usize },
    #[error("term {term} has {count} factors, exceeding limit {limit}")]
    FactorLimit {
        term: usize,
        count: usize,
        limit: usize,
    },
    #[error("term or equation has more than {limit} axes")]
    AxisLimit { limit: usize },
    #[error("ordered contraction search exceeded the candidate limit {limit}")]
    SearchLimit { limit: usize },
    #[error("term {term}, factor {factor}: invalid rank for {tensor:?}")]
    Rank {
        term: usize,
        factor: usize,
        tensor: TensorInput,
    },
    #[error("term {term}, factor {factor}: axis {axis} is out of range")]
    Axis {
        term: usize,
        factor: usize,
        axis: usize,
    },
    #[error(
        "term {term}, factor {factor}: axis {axis} has the wrong orbital space for slot {slot}"
    )]
    Space {
        term: usize,
        factor: usize,
        axis: usize,
        slot: usize,
    },
    #[error("term {term}: declared dummy axis {axis} does not occur")]
    UnusedDummy { term: usize, axis: usize },
    #[error("term {term}: rational coefficient has a zero denominator")]
    ZeroDenominator { term: usize },
    #[error(
        "term {term}: coefficient numerator or denominator is outside the exact binary64 integer range"
    )]
    CoefficientRange { term: usize },
    #[error("kernel name must be a nonempty ASCII identifier")]
    KernelName,
}
