//! Periodic oriented gauge paths, exact loop actions, and local HMC forces.
//!
//! Links are stored at their forward origins; a backward step reads the adjoint
//! at the neighboring site. Directions in path words are signed and one-based.
//! The action is `S = β Σ c (1 − Re Tr(W)/N)`, with negative gradient under
//! the Lie algebra metric `⟨H,K⟩ = −Re Tr(HK)`.

use thiserror::Error;

mod action;
mod geometry;
mod kernel;
mod matrix;
mod path;

pub use action::{GaugeForce, LoopGaugeAction, LoopWeight, Staple};
pub use geometry::OrientedLink;
pub use matrix::{GaugeField, GaugeMatrix, project_su};
pub use path::{DerivativeTerm, LinkPath, MultiplicationSide, clover_tensor};

/// Invalid geometry, matrix data, or kernel parameters.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum GaugeError {
    #[error("lattice shape must have positive extents and its link count must fit in usize")]
    InvalidShape,
    #[error("expected {expected} coordinates, got {actual}")]
    SiteDimension { expected: usize, actual: usize },
    #[error("axis {axis} is outside a lattice of dimension {dimensions}")]
    InvalidAxis { axis: usize, dimensions: usize },
    #[error(
        "invalid signed direction {0}; directions must be nonzero and representable with either sign"
    )]
    InvalidDirection(i32),
    #[error("a plane requires two distinct lattice axes")]
    DegeneratePlane,
    #[error("plaquette and rectangle actions require at least two lattice axes")]
    MissingPlane,
    #[error("loop template {0} is empty or does not close on the periodic lattice")]
    OpenLoop(usize),
    #[error(
        "the improvement bridge supports plaquettes and rectangles, not chair or parallelogram coefficients"
    )]
    UnsupportedImprovement,
    #[error("the supplied gauge field has a different lattice shape")]
    FieldShape,
    #[error("expected {expected} gauge links, got {actual}")]
    FieldLinkCount { expected: usize, actual: usize },
    #[error("expected a finite square gauge matrix with at least two colors")]
    MatrixData,
    #[error("gauge matrices and generators must have a common color dimension")]
    Colors,
    #[error("the generator must be traceless and anti-Hermitian within floating-point roundoff")]
    Generator,
    #[error("loop coefficient denominator must be nonzero")]
    InvalidCoefficient,
    #[error("loop coefficient cannot be represented in binary64")]
    CoefficientRange,
    #[error("beta must be finite")]
    NonFiniteBeta,
    #[error("numeric gauge operation overflowed binary64")]
    NonFiniteResult,
    #[error("kernel color dimension or buffer size is invalid")]
    KernelSize,
    #[error(
        "invalid kernel name {0:?}; use a non-keyword ASCII identifier beginning with a letter"
    )]
    KernelName(String),
}

#[cfg(test)]
mod tests;
