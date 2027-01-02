use thiserror::Error;

use crate::multivariate_factorization::MultivariateFactorizationError;
use crate::{
    FactorizationError, GroebnerBasisError, PolynomialError, RationalFunctionError,
    ideal::ideals::ModuleIdealError,
};

/// Failure of a bounded exact commutative algebra computation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum CommutativeAlgebraError {
    /// The active cancellation token or deadline stopped the computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Ideal(#[from] ModuleIdealError),
    #[error(transparent)]
    Extension(#[from] crate::ExtensionError),
    #[error(transparent)]
    Elimination(#[from] crate::EliminationError),
    #[error(transparent)]
    Groebner(#[from] GroebnerBasisError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    #[error(transparent)]
    MultivariateFactorization(#[from] MultivariateFactorizationError),
    #[error("operation requires a zero-dimensional quotient")]
    NotZeroDimensional,
    #[error("graded resolution requires homogeneous generators")]
    NonHomogeneous,
    #[error("commutative algebra exceeded {resource} limit {limit}")]
    Limit {
        resource: &'static str,
        limit: usize,
    },
    #[error("commutative algebra invariant failed: {0}")]
    Invariant(&'static str),
}
