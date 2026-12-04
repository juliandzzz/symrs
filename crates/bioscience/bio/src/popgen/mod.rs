//! Exact diffusion and coalescent formulas for abstract allele-frequency models.

mod coalescent;
mod demography;
mod diffusion;
mod linkage;

use crate::ScalarDomain as Domain;
use symrs::{
    Expr, ExprError, GammaError, HypergeometricError, PiecewiseError, SymbolicMatrixError,
    hypergeometric_pfq,
};
use symrs_sde::SdeError;
use thiserror::Error;

pub use coalescent::{KingmanMoments, NeutralSpectrum, NeutralityConstants, kingman_moments};
pub use demography::{Epoch, ExponentialDemography, PiecewiseDemography};
pub use diffusion::{FrequencyDiffusion, FrequencyDrift};
pub use linkage::OhtaKimuraMoments;

/// Invalid model inputs or a failure of a downstream symbolic operation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PopulationError {
    #[error("{0}")]
    Domain(&'static str),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Diffusion(#[from] SdeError),
    #[error(transparent)]
    Gamma(#[from] GammaError),
    #[error(transparent)]
    Hypergeometric(#[from] HypergeometricError),
    #[error(transparent)]
    Piecewise(#[from] PiecewiseError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

trait RequireDomain {
    fn require(self, value: &Expr, message: &'static str) -> Result<Expr, PopulationError>;
}

impl RequireDomain for Domain {
    fn require(self, value: &Expr, message: &'static str) -> Result<Expr, PopulationError> {
        self.restrict(value).ok_or(PopulationError::Domain(message))
    }
}

fn sub(lhs: Expr, rhs: Expr) -> Expr {
    Expr::add([lhs, neg(rhs)])
}

fn neg(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn complement(value: Expr) -> Expr {
    sub(Expr::integer(1), value)
}

fn quotient(numerator: Expr, denominator: Expr) -> Result<Expr, PopulationError> {
    Ok(Expr::mul([numerator, Expr::pow(denominator, -1)?]))
}

fn exprel(z: Expr) -> Result<Expr, PopulationError> {
    small_pfq(&[1], &[2], z)
}

fn small_pfq(upper: &[u8], lower: &[u8], z: Expr) -> Result<Expr, PopulationError> {
    if z.is_zero() {
        return Ok(Expr::integer(1).with_conditions(z.domain_conditions().iter().cloned()));
    }
    let upper: Vec<_> = upper.iter().copied().map(Expr::integer).collect();
    let lower: Vec<_> = lower.iter().copied().map(Expr::integer).collect();
    Ok(hypergeometric_pfq(&upper, &lower, z)?)
}

#[cfg(test)]
mod tests;
