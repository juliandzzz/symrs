//! Exact polynomial differential forms, finite-element exterior calculus and DEC.

mod dec;
mod elements;
mod forms;

pub use dec::CircumcentricMesh;
pub use elements::{FeecElement, PolynomialFamily};
pub use forms::{ReferenceForm, barycentric_term, whitney_form};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum FeecError {
    #[error("invalid simplex dimensions, form degree, ordering, or mesh incidence")]
    Parameters,
    #[error("circumcentric Hodge star is singular in the requested degree")]
    SingularHodge,
    #[error(transparent)]
    Polynomial(#[from] symrs_algebra::PolynomialError),
    #[error(transparent)]
    Expression(#[from] symrs_core::ExprError),
    #[error(transparent)]
    Matrix(#[from] symrs_algebra::linear::matrix::RationalFunctionMatrixError),
}
