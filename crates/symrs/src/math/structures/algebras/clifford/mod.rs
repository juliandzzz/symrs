//! Exact Clifford products and three-dimensional projective and conformal geometry.

mod geometry;
mod multivector;

use thiserror::Error;

pub use geometry::{Cga3d, Pga3d};
pub use multivector::{MetricSignature, Multivector};

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum CliffordError {
    #[error("Clifford dimension exceeds the limit of {0}")]
    DimensionLimit(usize),
    #[error("basis index {0} is outside the metric signature")]
    BasisIndex(usize),
    #[error("blade mask {0:#x} is outside the metric signature")]
    InvalidBlade(u16),
    #[error("the operation requires a common Clifford metric signature")]
    SignatureMismatch,
    #[error("Clifford computation exceeds the {resource} limit of {limit}")]
    LimitExceeded {
        resource: &'static str,
        limit: usize,
    },
    #[error("metric duality requires a nondegenerate pseudoscalar")]
    DegenerateMetric,
    #[error("no inverse of the form reverse divided by a nonzero scalar norm was certified")]
    NoReverseInverse,
    #[error("rotation requires a bivector whose square is a known rational scalar")]
    InvalidRotationPlane,
    #[error("reflection requires an invertible vector")]
    InvalidReflectionVector,
    #[error("expected a finite projective point with nonzero homogeneous weight")]
    InvalidFinitePoint,
    #[error("rational specialization violates a coefficient domain condition")]
    OutsideDomain,
    #[error("coefficient domain is not certified by rational evaluation")]
    UncertifiedRationalDomain,
    #[error("coefficient at blade {0:#x} is not rational")]
    NonRationalCoefficient(u16),
    #[error(transparent)]
    Expression(#[from] symrs_core::ExprError),
    #[error(transparent)]
    Simplification(#[from] crate::math::ElementarySimplifyError),
}

#[cfg(test)]
mod tests;
