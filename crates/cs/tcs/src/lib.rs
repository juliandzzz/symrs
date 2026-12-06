//! Exact symbolic theoretical computer science and algorithm analysis.
//!
//! The five domain modules work over exact rationals or symbolic polynomials.
//! Enumeration algorithms take [`TcsLimits`]; hitting a budget is not a negative
//! result. Competitive-ratio LPs additionally use the exact simplex pivot and
//! coefficient limits in [`symrs::LinearProgramLimits`].
//!
//! ```
//! use num_rational::BigRational;
//! use symrs_tcs::prelude::*;
//! # fn main() -> Result<()> {
//!
//! // Rent costs one per day; buying costs three. The adversary does not see
//! // the random purchase day. Both LP witnesses attain the same exact ratio.
//! let limits = TcsLimits::default().with_max_states(32);
//! let model = randomized_ski_rental(3, limits)?;
//! let proof = certify_competitive_ratio(&model, Default::default())?;
//! assert_eq!(proof.objective_value, BigRational::new(27.into(), 19.into()));
//! assert_eq!(proof.boundedness.objective_upper_bound, proof.objective_value);
//! # Ok(())
//! # }
//! ```

pub mod algebraic_complexity;
pub mod algorithms;
pub mod boolean;
pub mod graph;
pub mod interactive;
pub mod matroid;
pub mod prelude;
pub mod proof_complexity;
pub mod spectral_geom;
pub mod spectral_graph;

use thiserror::Error;

/// Finite budgets for explicit enumeration, matrix storage and combinatorial work.
/// Algorithms reject a request rather than returning an uncertified partial answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TcsLimits {
    /// Maximum explicit states (assignments, search nodes, or basis elements).
    pub max_states: usize,
    /// Maximum stored scalar entries in a matrix or tableau.
    pub max_matrix_entries: usize,
    /// Maximum work units; each algorithm counts its own basic operations.
    pub max_work: usize,
}

/// Exact computations distinguish malformed inputs, resources, and unsupported domains.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum TcsError {
    #[error("invalid TCS input: {0}")]
    InvalidInput(&'static str),
    #[error("TCS work limit exceeded: {0}")]
    LimitExceeded(&'static str),
    #[error("unsupported TCS domain: {0}")]
    Unsupported(&'static str),
    #[error("invalid TCS certificate: {0}")]
    InvalidCertificate(&'static str),
    #[error(transparent)]
    LinearProgram(#[from] symrs::LinearProgramError),
}

/// The result of a fallible theoretical computer science operation.
pub type Result<T> = std::result::Result<T, TcsError>;

impl Default for TcsLimits {
    fn default() -> Self {
        Self {
            max_states: 1 << 16,
            max_matrix_entries: 1 << 18,
            max_work: 1 << 24,
        }
    }
}

impl TcsLimits {
    #[must_use]
    pub const fn with_max_states(mut self, value: usize) -> Self {
        self.max_states = value;
        self
    }

    #[must_use]
    pub const fn with_max_matrix_entries(mut self, value: usize) -> Self {
        self.max_matrix_entries = value;
        self
    }

    #[must_use]
    pub const fn with_max_work(mut self, value: usize) -> Self {
        self.max_work = value;
        self
    }

    pub(crate) fn require_states(&self, count: usize) -> Result<()> {
        (count <= self.max_states)
            .then_some(())
            .ok_or(TcsError::LimitExceeded("states"))
    }

    pub(crate) fn require_matrix(&self, rows: usize, cols: usize) -> Result<()> {
        rows.checked_mul(cols)
            .filter(|n| *n <= self.max_matrix_entries)
            .map(|_| ())
            .ok_or(TcsError::LimitExceeded("matrix entries"))
    }

    pub(crate) fn require_work(&self, operations: usize) -> Result<()> {
        (operations <= self.max_work)
            .then_some(())
            .ok_or(TcsError::LimitExceeded("operations"))
    }
}
