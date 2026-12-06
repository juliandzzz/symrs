//! Exact symbolic biophysics and abstract, sequence-independent combinatorics.

/// Green functions for the passive cable equation.
pub mod cable;
/// Finite-chain helix and two-state loop partition sums.
pub mod helix;
/// Abstract planar neural models and their local dynamics.
pub mod neural;
/// Freely jointed and worm-like chain models.
pub mod polymer;
/// Noncrossing partial matchings with a minimum arc interior.
pub mod rna;

use num_rational::BigRational;
use symrs::{Expr, ExprError};
use thiserror::Error;

use crate::ScalarDomain;

/// An inadmissible exact input to a polymer or cable model.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PhysicalDomainError {
    /// An exact scalar is outside the physical domain of the named parameter.
    #[error("{0} lies outside the model domain")]
    OutsideDomain(&'static str),
    /// Construction of the exact expression failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

fn square(value: &Expr) -> Expr {
    value * value
}

fn ratio(numerator: Expr, denominator: Expr) -> Result<Expr, ExprError> {
    Ok(numerator * Expr::pow(denominator, -1)?)
}

fn half_power(value: Expr, numerator: i32) -> Result<Expr, ExprError> {
    Expr::pow_rational(value, BigRational::new(numerator.into(), 2.into()))
}

fn restrict(
    value: &Expr,
    parameter: &'static str,
    domain: ScalarDomain,
) -> Result<Expr, PhysicalDomainError> {
    domain
        .restrict(value)
        .ok_or(PhysicalDomainError::OutsideDomain(parameter))
}

#[cfg(test)]
mod tests;
