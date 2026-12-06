//! Exact derivatives of real singular spectral maps and symbolic matrix superoperators.

mod singular;
mod superoperator;

pub use singular::{SpectralCalculusError, hard_clip_frechet, singular_spectral_frechet};
pub use superoperator::{LinearSuperoperator, ProjectionFactorError};

#[cfg(test)]
mod tests;
