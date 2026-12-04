//! Exact linear and nonlinear control, robust state feedback, and local bifurcations.

mod exact;
pub mod hinf;
pub mod hopf;
pub mod nonlinear;
pub mod riccati;
pub mod routh;
pub mod state_space;

use symrs::{
    ExprError, ExtensionError, FactorizationError, FactorizationResourceLimit, PolynomialError,
    RationalFunctionError, RealAlgebraicError, SymbolicMatrixError, real_geometry::GeometryError,
};
use thiserror::Error;

/// Maximum state dimension or Routh polynomial degree.
pub const MAX_CONTROL_ORDER: usize = 12;

/// Errors from exact symbolic control operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ControlError {
    #[error("state coordinate {0} occurs more than once")]
    DuplicateState(String),
    #[error(transparent)]
    Differentiation(#[from] symrs::DifferentiationError),
    #[error("{0} matrix dimensions do not match the control problem")]
    Shape(&'static str),
    #[error("{0} must be a nonzero polynomial with descending coefficients")]
    InvalidPolynomial(&'static str),
    #[error("control {resource} exceeds limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        limit: usize,
    },
    #[error("the spectral variable {0} occurs in the realization")]
    SpectralVariableConflict(String),
    #[error("Ackermann feedback requires a single input and full controllability")]
    AckermannUncontrollable,
    #[error("the closed-loop characteristic polynomial does not match the requested poles")]
    PolePlacementCertificate,
    #[error(
        "right-half-plane root counting requires a Routh table built from specialized coefficients"
    )]
    ParameterizedRouthCount,
    #[error("right-half-plane root counting requires the Routh coefficient domain to hold")]
    OutsideRouthDomain,
    #[error("the real algebraic certificate cannot represent predicate {0}")]
    UnsupportedPredicate(String),
    #[error("control algebra requires rational functions of real symbols")]
    UnsupportedScalar,
    #[error(
        "closed-form CARE requires one or two states; use a supplied-candidate certificate at higher order"
    )]
    ClosedFormOrder,
    #[error("closed-form CARE requires specialized rational input coefficients")]
    ParameterizedCare,
    #[error("no stabilizing LQR solution satisfies the exact weight, residual, and Hurwitz tests")]
    NoStabilizingLqr,
    #[error("Riccati spectral factorization hit its bound: {0:?}")]
    RiccatiFactorizationLimit(FactorizationResourceLimit),
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    #[error(transparent)]
    Extension(#[from] ExtensionError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Field(#[from] RationalFunctionError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
}

#[cfg(test)]
mod tests;
