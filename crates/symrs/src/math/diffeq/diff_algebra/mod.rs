//! Exact differential-polynomial elimination and exterior differential systems.

use thiserror::Error;

mod decomposition;
pub mod eds;
mod fibre;
mod janet;
mod polynomial;
mod reduction;
mod rosenfeld;
mod saturation;

#[cfg(test)]
mod tests;

pub use decomposition::{
    CharacteristicSet, DifferentialComponent, ThomasDecomposition, ThomasNode, characteristic_set,
    decompose, rifsimp,
};
pub use janet::JanetEquation;
pub use polynomial::{DifferentialRing, Jet, Ranking};
pub use reduction::d_prem;
pub use rosenfeld::{RosenfeldGroebner, belongs_to_radical_differential_ideal, rosenfeld_groebner};

/// Failure to construct or complete a differential-polynomial calculation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum DiffAlgebraError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Jet(#[from] super::variational::VariationalError),
    #[error(transparent)]
    Polynomial(#[from] crate::PolynomialError),
    #[error(transparent)]
    Groebner(#[from] symrs_algebra::GroebnerBasisError),
    #[error(transparent)]
    Division(
        #[from] symrs_algebra::parametric::sparse::PseudoRemainderError<std::convert::Infallible>,
    ),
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
        Self::unbounded()
    }
}

impl DiffAlgebraLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_steps: usize::MAX,
            max_order: usize::MAX,
            groebner: symrs_algebra::GroebnerLimits::unbounded(),
        }
    }

    /// Each term pair in a consistency guard product also consumes one step.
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
    steps: symrs_core::WorkGuard,
}

impl Work {
    const fn new(limits: DiffAlgebraLimits) -> Self {
        Self {
            limits,
            steps: symrs_core::WorkGuard::with_limit(Some(limits.max_steps)),
        }
    }

    fn step(&mut self) -> Result<()> {
        self.charge(1)
    }

    fn charge(&mut self, steps: usize) -> Result<()> {
        self.steps
            .charge(steps)
            .map_err(|error| error.into_error(DiffAlgebraError::StepLimit))
    }

    fn check_order(&self, order: usize) -> Result<()> {
        let limit = self.limits.max_order;
        if order > limit {
            return Err(DiffAlgebraError::OrderLimit { order, limit });
        }
        Ok(())
    }
}
