//! Exact differential-polynomial elimination and exterior differential systems.

use thiserror::Error;

mod decomposition;
pub mod eds;
mod polynomial;
mod reduction;

#[cfg(test)]
mod tests;

pub use decomposition::{CharacteristicSet, DifferentialComponent, characteristic_set, decompose};
pub use polynomial::{DifferentialRing, Jet, Ranking};
pub use reduction::d_prem;

/// Failure to construct or complete a differential-polynomial calculation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum DiffAlgebraError {
    #[error(transparent)]
    Jet(#[from] super::variational::VariationalError),
    #[error(transparent)]
    Polynomial(#[from] crate::PolynomialError),
    #[error(transparent)]
    Groebner(#[from] symrs_algebra::GroebnerBasisError),
    #[error("the zero polynomial is not a pseudo-divisor")]
    ZeroDivisor,
    #[error("differential elimination exceeded its step limit ({0})")]
    StepLimit(usize),
    #[error("jet order {order} exceeds the differential elimination limit {limit}")]
    OrderLimit { order: usize, limit: usize },
}

pub type Result<T> = std::result::Result<T, DiffAlgebraError>;

/// Bounds for elimination. Exceeding a bound returns an error, not a partial decomposition.
#[derive(Clone, Copy, Debug)]
pub struct DiffAlgebraLimits {
    max_steps: usize,
    max_order: usize,
    groebner: symrs_algebra::GroebnerLimits,
}

impl Default for DiffAlgebraLimits {
    fn default() -> Self {
        Self {
            max_steps: 10_000,
            max_order: 16,
            groebner: symrs_algebra::GroebnerLimits::default(),
        }
    }
}

impl DiffAlgebraLimits {
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    #[must_use]
    pub const fn with_max_order(mut self, max_order: usize) -> Self {
        self.max_order = max_order;
        self
    }

    #[must_use]
    pub const fn with_groebner(mut self, groebner: symrs_algebra::GroebnerLimits) -> Self {
        self.groebner = groebner;
        self
    }
}

struct Work {
    limits: DiffAlgebraLimits,
    remaining: usize,
}

impl Work {
    const fn new(limits: DiffAlgebraLimits) -> Self {
        Self {
            limits,
            remaining: limits.max_steps,
        }
    }

    fn step(&mut self) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(DiffAlgebraError::StepLimit(self.limits.max_steps))?;
        Ok(())
    }

    fn check_order(&self, order: usize) -> Result<()> {
        let limit = self.limits.max_order;
        if order > limit {
            return Err(DiffAlgebraError::OrderLimit { order, limit });
        }
        Ok(())
    }
}
