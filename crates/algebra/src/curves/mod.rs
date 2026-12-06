//! Algebraic plane curves, Newton polygons, Puiseux series, Riemann-Roch spaces, and projective resultants.

pub mod closed_points;
pub mod genus;
pub mod periods;
pub mod projective;
pub mod puiseux;
pub mod riemann_roch;

#[cfg(test)]
mod tests;

/// Invalid inputs, finite resource limits, or unsupported curve computations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CurveError {
    /// An equation, point, or other input violates the API’s preconditions.
    #[error("invalid curve input: {0}")]
    InvalidInput(&'static str),
    /// A finite degree, precision, or work budget was exceeded.
    #[error("curve computation limit exceeded: {0}")]
    LimitExceeded(&'static str),
    /// The inputs belong to a class this algorithm does not cover.
    #[error("unsupported curve computation: {0}")]
    Unsupported(&'static str),
    /// Exact certification or numerical calculation could not certify a result.
    #[error("curve arithmetic failed: {0}")]
    Arithmetic(&'static str),
}
