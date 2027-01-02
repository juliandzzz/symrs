//! Exact algebraic statistics over the rationals.
//!
//! Ideals represent scheme-theoretic polynomial constraints. Generic fibers and
//! likelihood degrees are computed over function fields, not from numerical
//! samples or a chosen set of counts.

mod independence;
mod likelihood;
mod parametrization;
mod polynomial;
mod toric;

use symrs::PolynomialError;
use symrs::math::commutative::{CommutativeAlgebraError, PrimaryDecompositionLimits};
use symrs::math::{
    GroebnerBasisError, ModuleIdealError, ModuleIdealLimits, RationalFunctionError,
    SparseMatrixError,
};
use thiserror::Error;

pub use independence::{
    ConditionalIndependence, conditional_independence_ideal,
    conditional_independence_ideals_equivalent, conditional_independence_minors,
    conditional_independence_primary_components,
};
pub use likelihood::maximum_likelihood_degree;
pub use parametrization::{GenericIdentifiability, RationalModel};
pub use toric::{markov_basis, toric_ideal};

/// Errors in exact algebraic statistics computations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum AlgebraicStatisticsError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("invalid algebraic statistics input: {0}")]
    InvalidInput(&'static str),
    #[error("algebraic statistics exceeded {resource} limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        limit: usize,
    },
    #[error("algebraic statistics invariant failed: {0}")]
    Invariant(&'static str),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Groebner(#[from] GroebnerBasisError),
    #[error(transparent)]
    Ideal(#[from] ModuleIdealError),
    #[error(transparent)]
    CommutativeAlgebra(#[from] CommutativeAlgebraError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    SparseMatrix(#[from] SparseMatrixError),
}

/// Result of an exact algebraic statistics computation.
pub type Result<T> = std::result::Result<T, AlgebraicStatisticsError>;

/// Work limits for exact algebraic statistics operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AlgebraicStatisticsLimits {
    pub(super) ideal: ModuleIdealLimits,
    pub(super) primary: PrimaryDecompositionLimits,
    max_fiber_monomials: usize,
}

impl Default for AlgebraicStatisticsLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl AlgebraicStatisticsLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            ideal: ModuleIdealLimits::unbounded(),
            primary: PrimaryDecompositionLimits::unbounded(),
            max_fiber_monomials: usize::MAX,
        }
    }

    /// Sets the limits for ideal operations and rational-function Jacobians.
    #[must_use]
    pub const fn with_ideal_limits(mut self, limits: ModuleIdealLimits) -> Self {
        self.ideal = limits;
        self
    }

    /// Sets the limits for primary decomposition.
    /// Its ideal operations use the common budget set by `with_ideal_limits`.
    #[must_use]
    pub const fn with_primary_limits(mut self, limits: PrimaryDecompositionLimits) -> Self {
        self.primary = limits;
        self
    }

    /// Sets the maximum number of standard monomials counted in a finite generic fiber.
    #[must_use]
    pub const fn with_max_fiber_monomials(mut self, limit: usize) -> Self {
        self.max_fiber_monomials = limit;
        self
    }
}
