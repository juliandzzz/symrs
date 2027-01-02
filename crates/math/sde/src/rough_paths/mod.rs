//! Exact piecewise-linear signatures and finite rooted-tree renormalization.

mod regularity;
mod signature;

use symrs::math::hopf::HopfError;
use thiserror::Error;

pub use regularity::{Decoration, RegularityForest, RegularityStructure, RegularityTree};
pub use signature::PathSignature;

/// Error in a finite rough-path or regularity-structure computation.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[non_exhaustive]
pub enum RoughPathError {
    /// A shared Hopf computation could not be completed.
    #[error(transparent)]
    Hopf(#[from] HopfError),
    /// A path has no initial point.
    #[error("a piecewise-linear path requires at least one point")]
    EmptyPath,
    /// The point dimensions do not agree.
    #[error("path point {index} has dimension {actual}, expected {expected}")]
    PointDimension {
        index: usize,
        actual: usize,
        expected: usize,
    },
    /// The compared signatures have different dimensions or truncation orders.
    #[error("Chen comparison requires equal signature dimensions and orders")]
    IncompatibleSignatures,
    /// A queried coordinate does not belong to the signature alphabet.
    #[error("coordinate {coordinate} is outside dimension {dimension}")]
    InvalidCoordinate { coordinate: usize, dimension: usize },
    /// Some requested coefficients are above the signature truncation.
    #[error("requested level {requested} exceeds signature order {order}")]
    AboveTruncation { requested: usize, order: usize },
    /// White-noise homogeneity must use a positive slack parameter.
    #[error("parabolic white-noise homogeneity requires kappa > 0")]
    NonPositiveSlack,
}

/// Result of an exact rough-path or regularity-structure computation.
pub type Result<T> = std::result::Result<T, RoughPathError>;
