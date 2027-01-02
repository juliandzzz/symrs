//! Exact seed mutation and bounded enumeration of cluster exchange graphs.
//!
//! The matrix convention is `b[i][k]` in the exchange relation for direction `k`.
//! Each Laurent exponent vector is expressed in the fixed initial variables,
//! with the principal frozen variables (if present) following the mutable ones.

mod graph;
mod laurent;
mod seed;

use thiserror::Error;

pub use graph::{Associahedron, ExchangeGraph, MutationEdge, Triangulation};
pub use laurent::LaurentPolynomial;
pub use seed::{ClusterSeed, ExchangeMatrix};

const MAX_RANK: usize = 64;

/// Input, representation, or computation limits for exact cluster algebra.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum ClusterError {
    /// The active cancellation scope interrupted the computation.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The matrix is not square.
    #[error("exchange matrix must be square")]
    NonSquareMatrix,
    /// No positive diagonal matrix skew-symmetrizes the input.
    #[error("exchange matrix is not skew-symmetrizable")]
    NotSkewSymmetrizable,
    /// Dense exchange data exceed the supported rank.
    #[error("cluster rank {rank} exceeds the supported maximum {MAX_RANK}")]
    RankLimitExceeded { rank: usize },
    /// A mutation refers to a nonexistent mutable coordinate.
    #[error("mutation direction {direction} is outside cluster rank {rank}")]
    InvalidDirection { direction: usize, rank: usize },
    /// An exchange entry or Laurent exponent is outside the `i32` range.
    #[error("cluster arithmetic overflowed the signed 32-bit representation")]
    IntegerOverflow,
    /// The exchange relation did not produce an exact positive Laurent quotient.
    #[error("exchange relation did not yield a positive Laurent polynomial")]
    NonPositiveLaurentQuotient,
    /// An intermediate Laurent polynomial has too many terms.
    #[error("Laurent term limit {limit} exceeded")]
    TermLimitExceeded { limit: usize },
    /// An intermediate Laurent coefficient has too many bits.
    #[error("Laurent coefficient bit limit {limit} exceeded")]
    CoefficientLimitExceeded { limit: u64 },
    /// A mutation exhausted its Laurent term-operation allowance.
    #[error("Laurent mutation work limit {limit} exceeded")]
    WorkLimitExceeded { limit: usize },
    /// The graph did not close within the configured vertex limit.
    #[error("exchange graph did not close within {limit} vertices")]
    VertexLimitExceeded { limit: usize },
}

/// Bounds on each mutation and on the number of vertices in a graph enumeration.
#[derive(Clone, Copy, Debug)]
pub struct ClusterLimits {
    max_terms: usize,
    max_coefficient_bits: u64,
    max_work: usize,
    max_vertices: usize,
}

impl Default for ClusterLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl ClusterLimits {
    /// Removes configured work limits; representation and allocation failures still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_terms: usize::MAX,
            max_coefficient_bits: u64::MAX,
            max_work: usize::MAX,
            max_vertices: usize::MAX,
        }
    }

    /// Sets the maximum number of terms in any intermediate Laurent polynomial.
    #[must_use]
    pub const fn with_max_terms(mut self, max_terms: usize) -> Self {
        self.max_terms = max_terms;
        self
    }

    /// Sets the bit limit on computed Laurent coefficients.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, max_coefficient_bits: u64) -> Self {
        self.max_coefficient_bits = max_coefficient_bits;
        self
    }

    /// Sets the maximum number of sparse Laurent term operations per mutation.
    #[must_use]
    pub const fn with_max_work(mut self, max_work: usize) -> Self {
        self.max_work = max_work;
        self
    }

    /// Sets the maximum number of vertices in a complete enumeration.
    #[must_use]
    pub const fn with_max_vertices(mut self, max_vertices: usize) -> Self {
        self.max_vertices = max_vertices;
        self
    }
}

#[cfg(test)]
mod tests;
