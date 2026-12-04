//! Exact diffusion paths, score and flow identities, and generative transport.

use symrs::{DifferentiationError, ExprError, SymbolicMatrixError};
use symrs_sde::SdeError;
use thiserror::Error;

mod diffusion;
pub mod entropic_transport;
mod gaussian;
pub mod gaussian_transport;
mod interpolant;
pub mod langevin;
mod score_matching;

pub use diffusion::DiffusionPath;
pub use gaussian::GaussianKernel;
pub use interpolant::StochasticInterpolant;
pub use score_matching::{
    denoising_score_loss, implicit_score_loss, likelihood_weighted_dsm, sliced_score_loss,
    standard_normal_terminal_kl,
};

/// Invalid inputs or an exact symbolic operation that could not be constructed.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum GenerativeError {
    #[error("{parameter} must be strictly positive")]
    NonPositive { parameter: &'static str },
    #[error("times must be ordered and lie in the schedule domain")]
    TimeRange,
    #[error("coordinates must be distinct and probes independent of spatial coordinates")]
    InvalidCoordinates,
    #[error("expected {expected} spatial components, got {actual}; dimension must be nonzero")]
    Dimension { expected: usize, actual: usize },
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Sde(#[from] SdeError),
}

fn check_dimension(expected: usize, actual: usize) -> Result<(), GenerativeError> {
    if expected == 0 || expected != actual {
        return Err(GenerativeError::Dimension { expected, actual });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
