//! Exact Runge–Kutta and linear finite-difference stability analysis.

mod certificate;
mod fourier;
mod quadratic;
mod tableau;

pub use certificate::StabilityFunction;
pub use fourier::{
    LinearUpdate, ModifiedEquation, StandardDifferenceScheme, VonNeumannAmplification,
    von_neumann_amplification,
};
pub use tableau::{ButcherTableau, RootedTree};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum StabilityError {
    #[error("invalid tableau, stencil, or polynomial parameters")]
    Parameters,
    #[error("the modified equation needs a well-defined constant Fourier mode with G(0)=1")]
    Nonconservative,
    #[error(transparent)]
    Matrix(#[from] symrs_algebra::linear::matrix::RationalFunctionMatrixError),
    #[error(transparent)]
    Expression(#[from] symrs_core::ExprError),
}
