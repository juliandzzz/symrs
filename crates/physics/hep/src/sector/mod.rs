//! Projective sector decomposition and Laurent expansion of scalar Feynman integrals.
//!
//! With positive Euclidean `F`, propagator powers `νᵢ`, `ν = Σνᵢ`, and
//! `d = dimension − 2ε`, the convention is
//! `exp(γ_E L ε) Γ(ν − Ld/2) / ΠΓ(νᵢ)` times the simplex integral of
//! `Πxᵢ^(νᵢ−1) U^(ν−(L+1)d/2) F^(Ld/2−ν)`. There is no additional
//! scale, Minkowski sign, or loop-measure factor.
//!
//! A primary chart divides all parameters by their largest member. By
//! homogeneity, integrating the simplex constraint then just sets that
//! member to one; each other coordinate runs over the unit interval.
//! This module targets the real Euclidean region, not contour deformation.

mod decomposition;
mod laurent;
mod numerics;

pub use decomposition::{EndpointExponent, Sector, SectorDecomposition, SectorOptions};
pub use laurent::{SectorIntegrand, SectorLaurent};

use symrs_core::{ExprError, Symbol};
use thiserror::Error;

use crate::graph::GraphError;

/// A chart could not be constructed, Laurent-expanded, or evaluated.
#[derive(Debug, Error)]
pub enum SectorError {
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error("expected {expected} positive propagator powers for the graph, got {actual}")]
    PropagatorCount { expected: usize, actual: usize },
    #[error("propagator {index} has zero power")]
    ZeroPropagatorPower { index: usize },
    #[error("the integral must have at least one propagator and a nonzero homogeneous U")]
    InvalidSymanzik,
    #[error("sector decomposition exceeded maximal blowup depth {0}")]
    DepthLimit(usize),
    #[error("sector arithmetic overflow")]
    Overflow,
    #[error("sector resource limit exceeded: {0}")]
    ResourceLimit(&'static str),
    #[error("dimensional regularization does not regulate an endpoint pole in {}", .0.name())]
    UnregulatedEndpoint(Symbol),
    #[error("missing kinematic value for {}", .0.name())]
    MissingKinematics(Symbol),
    #[error(
        "numerical integration requires nonnegative residual coefficients and a positive constant"
    )]
    NonEuclidean,
    #[error("quadrature order must be between 2 and 256, got {0}")]
    InvalidQuadratureOrder(usize),
    #[error("non-finite numerical sector evaluation")]
    NonFinite,
}

#[cfg(test)]
mod tests;
