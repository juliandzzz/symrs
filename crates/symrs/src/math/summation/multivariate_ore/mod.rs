//! Exact left operator algebras over a rational-function field.

mod coefficients;
mod ideal;
mod operators;
mod telescoping;

pub use coefficients::OreAction;
pub use ideal::{LeftDivision, LeftGroebnerBasis};
pub use operators::{OreAlgebra, OrePolynomial, TermOrder};
pub use telescoping::{Elimination, Telescoper, TelescopingLimits, creative_telescoping};

use thiserror::Error;

use crate::PolynomialError;
use crate::math::{RationalFunctionError, RationalFunctionMatrixError};

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum Error {
    #[error("invalid Ore ring, operator exponent, or coefficient field membership")]
    InvalidRing,
    #[error("operator actions {0} and {1} do not commute")]
    NoncommutingActions(usize, usize),
    #[error("invalid telescoping elimination or certificate basis")]
    InvalidElimination,
    #[error("telescoping requires finite rank over the coefficient field")]
    InfiniteRank,
    #[error("a candidate failed exact Ore-ideal verification")]
    VerificationFailed,
    #[error("operator exponent overflow")]
    ExponentOverflow,
    #[error("Ore computation exhausted its {0} bound")]
    ResourceLimit(&'static str),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Differentiation(#[from] crate::math::calculus::DifferentiationError),
    #[error(transparent)]
    Coefficient(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug)]
pub struct OreLimits {
    work: usize,
    terms: usize,
    basis: usize,
}

impl Default for OreLimits {
    fn default() -> Self {
        Self {
            work: 100_000,
            terms: 4096,
            basis: 256,
        }
    }
}

impl OreLimits {
    #[must_use]
    pub const fn with_work(mut self, work: usize) -> Self {
        self.work = work;
        self
    }

    #[must_use]
    pub const fn with_terms(mut self, terms: usize) -> Self {
        self.terms = terms;
        self
    }

    #[must_use]
    pub const fn with_basis(mut self, basis: usize) -> Self {
        self.basis = basis;
        self
    }
}

struct Budget {
    left: usize,
    limits: OreLimits,
}

impl Budget {
    const fn new(limits: OreLimits) -> Self {
        Self {
            left: limits.work,
            limits,
        }
    }

    fn step(&mut self) -> Result<()> {
        self.left = self
            .left
            .checked_sub(1)
            .ok_or(Error::ResourceLimit("work"))?;
        Ok(())
    }

    fn terms(&self, n: usize) -> Result<()> {
        if n > self.limits.terms {
            return Err(Error::ResourceLimit("term count"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
