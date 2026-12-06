//! Sharp fixed-step gradient-descent distance factors.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

/// Parameters of a differentiable, `L`-smooth, `μ`-strongly convex objective on
/// all of Euclidean space, where `μ = 0` denotes ordinary convexity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SmoothClass {
    strong_convexity: BigRational,
    smoothness: BigRational,
}

/// Invalid parameters for an exact optimization guarantee.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum ParameterError {
    #[error("smooth function parameters must satisfy 0 <= mu <= L and L > 0")]
    SmoothClass,
    #[error("the step must be a nonnegative rational number")]
    Step,
}

impl SmoothClass {
    pub fn new(
        strong_convexity: BigRational,
        smoothness: BigRational,
    ) -> Result<Self, ParameterError> {
        if strong_convexity.denom().is_zero() || smoothness.denom().is_zero() {
            return Err(ParameterError::SmoothClass);
        }
        let smoothness = smoothness.reduced();
        let strong_convexity = strong_convexity.reduced();
        if !smoothness.is_positive()
            || strong_convexity.is_negative()
            || strong_convexity > smoothness
        {
            return Err(ParameterError::SmoothClass);
        }
        Ok(Self {
            strong_convexity,
            smoothness,
        })
    }

    pub fn strong_convexity(&self) -> &BigRational {
        &self.strong_convexity
    }

    pub fn smoothness(&self) -> &BigRational {
        &self.smoothness
    }

    /// Sharp factor in `||x - h∇f(x) - x*|| <= q ||x - x*||` for any minimizer.
    /// When `μ < L`, interpolation between two points puts the gradient difference
    /// in a ball centered at `(L+μ)(x-y)/2` with radius `(L-μ)||x-y||/2`. The
    /// triangle inequality gives the factor below; an endpoint-curvature quadratic
    /// attains it (use positive curvature `L` if `μ = 0` and `h = 0`). For `μ = 0`
    /// the zero-curvature endpoint is attained by a flat direction and a chosen
    /// minimizer. When `μ = L` the gradient is affine with slope `L`.
    pub fn gradient_distance_factor(
        &self,
        step: &BigRational,
    ) -> Result<BigRational, ParameterError> {
        if step.denom().is_zero() {
            return Err(ParameterError::Step);
        }
        let step = step.reduced();
        if step.is_negative() {
            return Err(ParameterError::Step);
        }
        let low = (BigRational::one() - &step * &self.strong_convexity).abs();
        let high = (BigRational::one() - step * &self.smoothness).abs();
        Ok(low.max(high))
    }

    /// A step minimizing the sharp distance factor, and its factor.
    /// The two endpoint errors balance at `2/(L+μ)`, giving `(L-μ)/(L+μ)`.
    /// The minimizer is unique only when `μ > 0`.
    pub fn optimal_gradient_distance_step(&self) -> (BigRational, BigRational) {
        let sum = &self.smoothness + &self.strong_convexity;
        let step = (BigRational::one() + BigRational::one()) / &sum;
        let factor = (&self.smoothness - &self.strong_convexity) / sum;
        (step, factor)
    }
}
