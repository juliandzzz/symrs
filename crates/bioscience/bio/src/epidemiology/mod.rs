//! Exact local analysis of abstract compartmental and ecological dynamics.
//!
//! A net ODE determines the full Jacobian, not how infected flows split into
//! new infections and other transitions. The caller supplies that split; it
//! determines `F`, `V`, and the value of `R₀`. Sign and domain checks
//! certify the threshold theorem for a supplied split, not its biological meaning.
//! `R₀` governs the infected block only; full stability also requires the other
//! modes to be stable. None of these local certificates decides global dynamics.

mod bifurcation;
pub mod compartmental;
mod dynamics;
pub mod ecology;
mod reproduction;

pub use bifurcation::BackwardBifurcation;
pub use dynamics::Equilibrium;
pub use reproduction::{CompartmentalModel, DiseaseFreeLinearization, PerronRoot};

use symrs::real_geometry::GeometryError;
use symrs::{
    CertifiedRealAlgebraicError, DifferentiationError, ExprError, PolynomialConversionError,
    PolynomialError, RationalFunctionError, RationalFunctionMatrixError, RealAlgebraicError,
    Symbol, SymbolicMatrixError,
};
use symrs_control::ControlError;
use thiserror::Error;

/// Failures to construct or evaluate an exact local-dynamics certificate.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DynamicsError {
    /// A coordinate occurs more than once.
    #[error("duplicate coordinate {}", .0.name())]
    DuplicateCoordinate(Symbol),
    /// A coordinate meant to be independent occurs in a supplied expression.
    #[error("coordinate {} occurs in a value that must be independent of it", .0.name())]
    CoordinateDependency(Symbol),
    /// Empty or inconsistent dimensions.
    #[error("inconsistent dimensions for {0}")]
    Shape(&'static str),
    /// The sampled disease-free point fails the next-generation hypotheses.
    #[error("the sample is outside the admissible next-generation domain")]
    InvalidNextGenerationPoint,
    /// A persistent disease-free family is required for the local branch theorem.
    #[error("the supplied disease-free family is not identically an equilibrium")]
    NonpersistentEquilibrium,
    /// An ecological invasion function did not vanish identically on the diagonal.
    #[error("invasion fitness must vanish when candidate and resident coincide")]
    NonzeroInvasionDiagonal,
    /// A guard has no rational semialgebraic interpretation in this module.
    #[error("unsupported domain predicate {0}")]
    UnsupportedPredicate(String),
    /// A validated nonnegative matrix unexpectedly has no real root.
    #[error("no real Perron root was isolated")]
    MissingPerronRoot,
    /// Expression construction or substitution failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Differentiation failed.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    /// Exact rational-function conversion or arithmetic failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// Exact matrix arithmetic over the rational-function field failed.
    #[error(transparent)]
    FieldMatrix(#[from] RationalFunctionMatrixError),
    /// Polynomial arithmetic failed.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// The spectral polynomial could not be represented as univariate.
    #[error("spectral polynomial cannot be represented as univariate: {0:?}")]
    Univariate(PolynomialConversionError),
    /// Exact matrix arithmetic failed.
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    /// Routh or characteristic polynomial analysis failed.
    #[error(transparent)]
    Control(#[from] ControlError),
    /// Semialgebraic formula analysis failed.
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    /// Exact real algebraic arithmetic failed.
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
    /// Exact real-root counting failed.
    #[error(transparent)]
    RootCount(#[from] CertifiedRealAlgebraicError),
}

#[cfg(test)]
mod tests;
