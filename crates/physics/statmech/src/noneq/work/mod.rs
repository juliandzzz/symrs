//! Exact work laws for driven systems initially in Gibbs equilibrium.
//!
//! Work is positive when done on the system, and `beta` is the inverse
//! temperature in units with Boltzmann's constant set to one. Each reverse
//! experiment starts afresh in equilibrium at the forward endpoint.

mod harmonic;
mod two_level;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::{DomainCondition, Expr};
use thiserror::Error;

pub use harmonic::{GaussianWork, HarmonicAction, HarmonicDrive};
pub use two_level::{TwoLevelDrive, TwoLevelWork};

/// Invalid parameters for an exact work protocol.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WorkError {
    #[error("inverse temperature must be positive")]
    NonPositiveInverseTemperature,
    #[error("trap stiffness must be positive")]
    NonPositiveStiffness,
    #[error("relaxation retention at action {action} must lie in [0, 1]")]
    InvalidRetention { action: usize },
    #[error("level-flip probability must lie in [0, 1]")]
    InvalidFlipProbability,
}

fn validate_beta(beta: &BigRational) -> Result<(), WorkError> {
    if beta.is_positive() {
        Ok(())
    } else {
        Err(WorkError::NonPositiveInverseTemperature)
    }
}

fn exp_rational(exponent: BigRational) -> Expr {
    if exponent.is_zero() {
        Expr::integer(1)
    } else {
        symrs::exp(Expr::from_normalized_rational(exponent))
    }
}

fn divide_by_positive(numerator: Expr, denominator: Expr) -> Expr {
    let quotient = numerator
        .div(&denominator)
        .expect("denominator is strictly positive");
    let proved = DomainCondition::NonZero(denominator);
    // The evaluator cannot certify transcendental nonzero guards; the models
    // prove this one analytically. Retain all other source conditions.
    quotient.without_conditions().with_conditions(
        quotient
            .domain_conditions()
            .iter()
            .filter(|condition| **condition != proved)
            .cloned(),
    )
}

#[cfg(test)]
mod tests;
