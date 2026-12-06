//! Exact equilibrium binding and dose-additivity models for generic ligands.

mod binding;
mod combination;
mod competition;
mod response;

pub use binding::{BindingCertificate, BindingPolynomial, HillCertificate};
pub use combination::{BlissCertificate, LoeweCertificate, LoeweIsobole, bliss_independence};
pub use competition::{CompetitiveLigand, CompetitiveOccupancy, competitive_occupancy};
pub use response::{DoseInversionCertificate, DoseResponse};

use num_rational::BigRational;
use symrs::math::{RealAlgebraicError, RealAlgebraicLimits};
use symrs::{Expr, ExprError};
use thiserror::Error;

use crate::ScalarDomain;

/// Work limits for polynomial construction and exact algebraic operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AllosteryLimits {
    max_degree: usize,
    algebraic: RealAlgebraicLimits,
}

impl Default for AllosteryLimits {
    fn default() -> Self {
        Self {
            max_degree: 64,
            algebraic: RealAlgebraicLimits::default(),
        }
    }
}

impl AllosteryLimits {
    /// Sets the maximum site count or integer Hill exponent at construction.
    #[must_use]
    pub const fn with_max_degree(mut self, max_degree: usize) -> Self {
        self.max_degree = max_degree;
        self
    }

    /// Sets the per-operation budgets for inversion and algebraic arithmetic.
    #[must_use]
    pub const fn with_algebraic_limits(mut self, algebraic: RealAlgebraicLimits) -> Self {
        self.algebraic = algebraic;
        self
    }

    fn check_degree(self, degree: usize) -> Result<()> {
        if degree == 0 {
            return Err(AllosteryError::OutsideDomain("site count or Hill exponent"));
        }
        let maximum = self.max_degree.min(u32::MAX as usize - 1);
        if degree > maximum {
            return Err(AllosteryError::DegreeLimit { degree, maximum });
        }
        Ok(())
    }
}

/// Why an exact binding, response, or combination calculation could not be certified.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum AllosteryError {
    /// A named input is outside the domain declared by the model.
    #[error("{0} lies outside the model domain")]
    OutsideDomain(&'static str),
    /// Constructing the requested polynomial would exceed its degree limit.
    #[error("polynomial degree {degree} exceeds construction limit {maximum}")]
    DegreeLimit { degree: usize, maximum: usize },
    /// Evidence does not certify the requested model or result.
    #[error("certificate does not establish {0}")]
    InvalidCertificate(&'static str),
    /// An exact expression could not be constructed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Root isolation or algebraic arithmetic could not be completed.
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
}

/// A result from an allosteric binding or combination calculation.
pub type Result<T> = std::result::Result<T, AllosteryError>;

fn restrict_expr(value: &Expr, name: &'static str, domain: ScalarDomain) -> Result<Expr> {
    domain
        .restrict(value)
        .ok_or(AllosteryError::OutsideDomain(name))
}

fn require(value: &BigRational, name: &'static str, domain: ScalarDomain) -> Result<()> {
    restrict_expr(&Expr::from_rational(value.clone())?, name, domain).map(|_| ())
}

#[cfg(test)]
mod tests;
