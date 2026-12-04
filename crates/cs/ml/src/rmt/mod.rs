//! Exact free probability and random matrix theory.
//!
//! [`NonCrossingPartition`] provides the refinement lattice, Kreweras
//! complement and incidence Möbius function. [`Moments`] handles exact symbolic
//! moment prefixes, R/S-transforms and convolution for free inputs.
//! [`spectral`] gives the algebraic Cauchy-transform equations; [`risk`]
//! states the ensembles for its ridge and random-feature calculations.

mod lattice;
pub mod risk;
pub mod spectral;
mod transforms;

pub use lattice::{NonCrossingPartition, PartitionError};
pub use transforms::{FormalSeries, Moments, STransformError};

#[cfg(test)]
mod tests;
