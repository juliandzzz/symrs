//! Exact reinforcement learning for finite models, sampled trajectories, and continuous control.
//!
//! [`FiniteMdp`] uses exact rationals and supports policy optimization. [`SymbolicFiniteMdp`]
//! instead gives conditional exact policy evaluations over rational functions. [`trajectory`]
//! computes sample contributions rather than asserting unbiasedness or convergence.

pub mod bandit;
pub mod continuous;
mod finite;
pub mod preference;
mod symbolic;
pub mod trajectory;

pub use finite::{Action, FiniteMdp, PolicyEvaluation};
pub use symbolic::{
    SymbolicAction, SymbolicFiniteMdp, SymbolicPolicyEvaluation, SymbolicStateActions,
};

use num_rational::BigRational;
use num_traits::{One, Signed};
use thiserror::Error;

/// Invalid inputs to finite reinforcement-learning calculations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RlError {
    #[error("{0} has dimensions inconsistent with the model")]
    Shape(&'static str),
    #[error("{0} must be a nonnegative vector with unit mass")]
    Distribution(&'static str),
    #[error("each policy derivative row must sum to zero")]
    DerivativeMass,
    #[error("finite softmax logits require strictly positive action probabilities")]
    BoundaryPolicy,
    #[error("the policy-weighted score must have zero mean")]
    UncenteredScore,
    #[error("{0} is outside its permitted interval")]
    Interval(&'static str),
    #[error("behavior policy does not cover the target policy")]
    MissingSupport,
    #[error("trajectory contains an event with zero behavior probability")]
    ImpossibleSample,
    #[error("a suboptimal arm is required")]
    NotSuboptimal,
    #[error(transparent)]
    Matrix(#[from] symrs::SymbolicMatrixError),
}

fn unit_mass(weights: &[BigRational]) -> bool {
    !weights.iter().any(Signed::is_negative) && weights.iter().sum::<BigRational>().is_one()
}

fn in_unit_interval(value: &BigRational) -> bool {
    !value.is_negative() && value <= &BigRational::one()
}

fn discounted(gamma: &BigRational) -> bool {
    !gamma.is_negative() && gamma < &BigRational::one()
}

#[cfg(test)]
mod tests;
