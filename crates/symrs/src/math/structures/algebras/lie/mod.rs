//! Exact Cartan data and finite-dimensional representations of complex simple Lie algebras.

mod representation;
mod root_system;

use thiserror::Error;

pub use representation::{Branch, Irrep, RegularEmbedding, WeightSystem, tensor_product};
pub use root_system::{Root, SimpleLieAlgebra, SimpleLieType};

/// Resource ceilings for Weyl orbits and character operations. A decomposition
/// shares its step ceiling across all of its character computations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LieLimits {
    max_weights: usize,
    remaining_steps: usize,
}

impl LieLimits {
    pub const fn new(max_weights: usize, max_steps: usize) -> Self {
        Self {
            max_weights,
            remaining_steps: max_steps,
        }
    }

    fn check_weights(&self, count: usize) -> Result<(), LieError> {
        if count > self.max_weights {
            return Err(LieError::LimitExceeded("distinct weights"));
        }
        Ok(())
    }

    fn step(&mut self) -> Result<(), LieError> {
        self.remaining_steps = self
            .remaining_steps
            .checked_sub(1)
            .ok_or(LieError::LimitExceeded("steps"))?;
        Ok(())
    }
}

impl Default for LieLimits {
    fn default() -> Self {
        Self::new(100_000, 10_000_000)
    }
}

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum LieError {
    #[error("rank {actual} is below the minimum {minimum} for this Lie family")]
    InvalidRank { actual: usize, minimum: usize },
    #[error("expected {expected} coordinates, got {actual}")]
    CoordinateCount { expected: usize, actual: usize },
    #[error("simple-root index {0} is out of range")]
    InvalidNode(usize),
    #[error("weight arithmetic exceeds the coordinate range")]
    CoordinateOverflow,
    #[error("representations have different source Lie algebras")]
    AlgebraMismatch,
    #[error("invalid regular embedding: {0}")]
    InvalidEmbedding(&'static str),
    #[error("Lie computation exceeded its limit for {0}")]
    LimitExceeded(&'static str),
    #[error("character consistency check failed: {0}")]
    InconsistentCharacter(&'static str),
}

#[cfg(test)]
mod tests;
