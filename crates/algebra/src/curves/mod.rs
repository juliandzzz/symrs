//! Algebraic plane curves, Newton polygons, Puiseux series, Riemann-Roch spaces, and projective resultants.

pub mod closed_points;
pub mod genus;
pub mod periods;
mod plane;
pub mod projective;
pub mod puiseux;
pub mod riemann_roch;

#[cfg(test)]
mod tests;

use plane::Equation;
pub use plane::PlaneCurve;
use symrs_core::Expr;

impl PlaneCurve {
    /// Closed affine singularities over the equation’s coefficient field.
    pub fn singularities(&self) -> Result<Vec<genus::PlaneSingularity<2>>, CurveError> {
        self.singularities_with_limits(genus::GenusLimits::default())
    }

    /// As [`Self::singularities`], with explicit resolution and point-solving budgets.
    pub fn singularities_with_limits(
        &self,
        limits: genus::GenusLimits,
    ) -> Result<Vec<genus::PlaneSingularity<2>>, CurveError> {
        match &self.equation {
            Equation::Rational(p, axes) => {
                genus::affine_singularities_with_limits(p, axes.each_ref(), limits)
            }
            Equation::Algebraic(equation, _) => genus::field_singularities(equation, limits),
        }
    }

    /// Certified branches at a selected exact point, keeping the embeddings of
    /// both the equation and the center fixed in every residue extension.
    pub fn puiseux_branches(
        &self,
        point: [&Expr; 2],
        order: u32,
        limits: puiseux::PuiseuxLimits,
    ) -> Result<Vec<puiseux::PuiseuxBranch>, CurveError> {
        match &self.equation {
            Equation::Rational(p, [x, y]) => {
                puiseux::puiseux_branches_at_expr(p, x, y, point, order, limits)
            }
            Equation::Algebraic(equation, _) => {
                puiseux::field_branches(equation, point, order, limits)
            }
        }
    }
}

/// Invalid inputs, finite resource limits, or unsupported curve computations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CurveError {
    /// The active cancellation token or timeout interrupted the computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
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

fn dense_coefficients<T: Clone>(degree: u32, zero: T) -> Result<Vec<T>, CurveError> {
    let len = (degree as usize)
        .checked_add(1)
        .ok_or(CurveError::LimitExceeded("dense coefficient count"))?;
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(len)
        .map_err(|_| CurveError::LimitExceeded("dense coefficient storage"))?;
    while coefficients.len() < len {
        symrs_core::check_cancelled()?;
        coefficients.resize((coefficients.len() + 4096).min(len), zero.clone());
    }
    Ok(coefficients)
}
