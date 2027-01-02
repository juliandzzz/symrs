//! Exact graded connected Hopf algebras for rooted trees and words.

pub mod bseries;
pub mod core;
pub mod decorated;
pub mod rooted_trees;
pub mod shuffle;

use thiserror::Error;

/// Resource ceilings for one Hopf-algebra computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HopfLimits {
    max_degree: usize,
    max_terms: usize,
    max_steps: usize,
}

impl HopfLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_degree: usize::MAX,
            max_terms: usize::MAX,
            max_steps: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_degree(mut self, max_degree: usize) -> Self {
        self.max_degree = max_degree;
        self
    }

    #[must_use]
    pub const fn with_max_terms(mut self, max_terms: usize) -> Self {
        self.max_terms = max_terms;
        self
    }

    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }
}

impl Default for HopfLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum HopfError {
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("invalid Hopf algebra input or basis operation: {0}")]
    Invalid(&'static str),
    #[error("Hopf computation exceeded its limit for {0}")]
    LimitExceeded(&'static str),
}

pub type Result<T> = std::result::Result<T, HopfError>;

#[cfg(test)]
mod tests;
