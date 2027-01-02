//! Exact left operator algebras over rational functions with algebraic constants.

mod coefficients;
mod ideal;
mod operators;
mod pullback;
mod telescoping;

pub use crate::math::structures::algebraic_field::AlgebraicScalar as OreCoefficient;
pub use coefficients::OreAction;
pub use ideal::{LeftDivision, LeftGroebnerBasis};
pub use operators::{OreAlgebra, OrePolynomial, TermOrder};
pub use telescoping::{
    Elimination, HermiteReduction, Telescoper, TelescopingLimits, creative_telescoping,
    hermite_reduce,
};

use thiserror::Error;

use crate::PolynomialError;
use crate::math::structures::algebraic_field::Error as FieldError;
use crate::math::{AlgebraicScalarImportError, RationalFunctionError, RationalFunctionMatrixError};

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum Error {
    #[error("invalid Ore ring, operator exponent, or coefficient field membership")]
    InvalidRing,
    #[error("operator actions {0} and {1} do not commute")]
    NoncommutingActions(usize, usize),
    #[error("invalid telescoping elimination or certificate basis")]
    InvalidElimination,
    #[error("telescoping requires finite rank over the coefficient field")]
    InfiniteRank,
    #[error("a candidate failed exact Ore-ideal verification")]
    VerificationFailed,
    #[error("operator exponent overflow")]
    ExponentOverflow,
    #[error("Ore computation exhausted its {0} bound")]
    ResourceLimit(&'static str),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Expression(#[from] crate::ExprError),
    #[error(transparent)]
    Extension(#[from] symrs_algebra::extension::ExtensionError),
    #[error(transparent)]
    Radical(#[from] crate::math::AlgebraicExpressionRootError),
    #[error(transparent)]
    Embedding(#[from] crate::math::real_algebraic::AlgebraicPolynomialRootError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Differentiation(#[from] crate::math::calculus::DifferentiationError),
    #[error(transparent)]
    Coefficient(#[from] RationalFunctionError),
    #[error(transparent)]
    Parametric(#[from] symrs_algebra::ParametricPolynomialError),
    #[error(transparent)]
    Factorization(
        #[from] symrs_algebra::multivariate_factorization::MultivariateFactorizationError,
    ),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
}

impl From<std::convert::Infallible> for Error {
    fn from(never: std::convert::Infallible) -> Self {
        match never {}
    }
}

impl From<FieldError> for Error {
    fn from(error: FieldError) -> Self {
        match error {
            FieldError::CoordinateCount { .. } => Self::InvalidRing,
            FieldError::ExponentOverflow => Self::ExponentOverflow,
            FieldError::ResourceLimit(bound) => Self::ResourceLimit(bound),
            FieldError::Cancelled(e) => Self::Cancelled(e),
            FieldError::Expression(e) => Self::Expression(e),
            FieldError::Extension(e) => Self::Extension(e),
            FieldError::Coefficient(e) => Self::Coefficient(e),
            FieldError::Matrix(e) => Self::Matrix(e),
        }
    }
}

impl From<AlgebraicScalarImportError> for Error {
    fn from(error: AlgebraicScalarImportError) -> Self {
        use AlgebraicScalarImportError as Import;
        match error {
            Import::UnsupportedScalar => Self::InvalidRing,
            Import::Field(e) => e.into(),
            Import::Cancelled(e) => Self::Cancelled(e),
            Import::Expression(e) => Self::Expression(e),
            Import::Extension(e) => Self::Extension(e),
            Import::Radical(e) => Self::Radical(e),
            Import::Embedding(e) => Self::Embedding(e),
            Import::Polynomial(e) => Self::Polynomial(e),
            Import::Coefficient(e) => Self::Coefficient(e),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug)]
pub struct OreLimits {
    work: usize,
    terms: usize,
    basis: usize,
}

impl Default for OreLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl OreLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            work: usize::MAX,
            terms: usize::MAX,
            basis: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_work(mut self, work: usize) -> Self {
        self.work = work;
        self
    }

    #[must_use]
    pub const fn with_terms(mut self, terms: usize) -> Self {
        self.terms = terms;
        self
    }

    #[must_use]
    pub const fn with_basis(mut self, basis: usize) -> Self {
        self.basis = basis;
        self
    }
}

struct Budget {
    work: symrs_core::WorkGuard,
    limits: OreLimits,
}

impl Budget {
    const fn new(limits: OreLimits) -> Self {
        Self {
            work: symrs_core::WorkGuard::with_limit(Some(limits.work)),
            limits,
        }
    }

    fn step(&mut self) -> Result<()> {
        self.work
            .tick()
            .map_err(|error| error.into_error(|_| Error::ResourceLimit("work")))
    }

    fn terms(&self, n: usize) -> Result<()> {
        if n > self.limits.terms {
            return Err(Error::ResourceLimit("term count"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
