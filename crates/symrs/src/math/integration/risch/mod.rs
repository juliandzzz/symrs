//! Exact elementary integration in certified primitive and hyperexponential towers.
//!
//! Equalities are differential-field identities, valid locally on the common domain
//! of the input and output. A negative decision is only returned after verifying
//! the hypotheses of its residue or differential-equation obstruction.

mod hermite;
mod polynomial;
mod rde;
mod reduction;
mod tower;

use symrs_algebra::{
    EliminationError, FactorizationError, ParametricPolynomialError, SparseMatrixError,
};
use thiserror::Error;

use crate::{Expr, ExprError, RationalFunction, RationalFunctionError, Symbol};

pub use rde::{RdeObstruction, RdeOutcome};
pub use tower::{DifferentialTower, ExtensionKind, TowerExtension};

use super::rational::IntegrationError;

/// Bounds on exact tower construction and coefficient calculations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RischLimits {
    /// Maximum number of transcendental extensions.
    pub max_extensions: usize,
    /// Maximum degree in each tower variable, including the base variable.
    pub max_degree: usize,
    /// Maximum degree of a prospective RDE numerator after clearing poles.
    pub max_rde_degree: usize,
}

impl Default for RischLimits {
    fn default() -> Self {
        Self {
            max_extensions: 8,
            max_degree: 64,
            max_rde_degree: 128,
        }
    }
}

impl RischLimits {
    #[must_use]
    pub const fn with_max_extensions(mut self, count: usize) -> Self {
        self.max_extensions = count;
        self
    }

    #[must_use]
    pub const fn with_max_degree(mut self, degree: usize) -> Self {
        self.max_degree = degree;
        self
    }

    #[must_use]
    pub const fn with_max_rde_degree(mut self, degree: usize) -> Self {
        self.max_rde_degree = degree;
        self
    }
}

/// A supported computation could not be established for this input and budget.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RischUnsupported {
    #[error("expression is outside the rational log/exp tower fragment")]
    Expression,
    #[error("could not establish a regular transcendental extension for {0}")]
    Extension(Symbol),
    #[error("algebraic residues require a constant extension")]
    AlgebraicResidues,
    #[error("this coupled tower differential equation is not supported")]
    CoupledEquation,
    #[error("the base rational integrator does not support this denominator")]
    RationalDenominator,
    #[error("exact computation exceeded the {0} limit")]
    Limit(&'static str),
}

/// Errors in the construction or exact verification of a Risch calculation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RischError {
    #[error(transparent)]
    Unsupported(#[from] RischUnsupported),
    #[error("symbol {0} is not in this tower")]
    UnknownSymbol(Symbol),
    #[error("symbol {0} already belongs to this tower")]
    DuplicateSymbol(Symbol),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Polynomial(#[from] ParametricPolynomialError),
    #[error(transparent)]
    Elimination(#[from] EliminationError),
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    #[error(transparent)]
    Matrix(#[from] SparseMatrixError),
    #[error(transparent)]
    BaseIntegration(#[from] IntegrationError),
    #[error("exact Risch invariant failed: {0}")]
    Invariant(&'static str),
}

pub type Result<T> = std::result::Result<T, RischError>;

/// Integrates a rational expression in logarithms and exponentials of tower elements.
pub fn integrate_risch(expression: &Expr, variable: &Symbol) -> Result<RischOutcome> {
    integrate_risch_with_limits(expression, variable, RischLimits::default())
}

/// Like [`integrate_risch`], with explicit finite work limits.
pub fn integrate_risch_with_limits(
    expression: &Expr,
    variable: &Symbol,
    limits: RischLimits,
) -> Result<RischOutcome> {
    with_unsupported(|| {
        let (tower, integrand) = DifferentialTower::from_expression(expression, variable, limits)?;
        Ok(match integrate_in_tower(&tower, &integrand)? {
            RischOutcome::Elementary(value) => RischOutcome::Elementary(
                value.with_conditions(expression.domain_conditions().iter().cloned()),
            ),
            other => other,
        })
    })
}

/// A successful decision or an explicit limitation, never a heuristic negative.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RischOutcome {
    Elementary(Expr),
    ProvablyNonElementary(Box<NonElementaryCertificate>),
    Unsupported(RischUnsupported),
}

/// The exact obstruction used by a non-elementarity certificate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NonElementaryReason {
    /// A monic Rothstein–Trager residue polynomial has a nonconstant coefficient.
    NonConstantResidues {
        generator: Symbol,
        residue_variable: Symbol,
        polynomial: RationalFunction,
    },
    /// A nonzero Laurent mode has no rational coefficient solving its RDE.
    HyperexponentialRde {
        generator: Symbol,
        exponent: i64,
        obstruction: RdeObstruction,
    },
    /// A primitive polynomial coefficient is not a derivative modulo the primitive growth.
    PrimitivePolynomial { generator: Symbol, degree: usize },
}

/// Replayable proof of a residue or rational-differential-equation obstruction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NonElementaryCertificate {
    tower: DifferentialTower,
    integrand: RationalFunction,
    reason: NonElementaryReason,
}

impl NonElementaryCertificate {
    pub fn tower(&self) -> &DifferentialTower {
        &self.tower
    }

    pub fn integrand(&self) -> &RationalFunction {
        &self.integrand
    }

    pub fn reason(&self) -> &NonElementaryReason {
        &self.reason
    }

    /// Rebuilds the verified tower and checks the same obstruction in exact arithmetic.
    pub fn verify(&self) -> Result<bool> {
        let mut tower =
            DifferentialTower::with_limits(self.tower.base_variable().clone(), self.tower.limits());
        for extension in self.tower.extensions() {
            tower.adjoin(
                extension.generator().clone(),
                extension.kind(),
                extension.argument().clone(),
            )?;
        }
        self.verify_for(&tower, &self.integrand)
    }

    /// Checks that this proof applies to the supplied tower and exact integrand.
    pub fn verify_for(
        &self,
        tower: &DifferentialTower,
        integrand: &RationalFunction,
    ) -> Result<bool> {
        if tower != &self.tower || integrand != &self.integrand {
            return Ok(false);
        }
        Ok(matches!(reduction::integrate(tower, integrand.clone())?,
            reduction::Decision::NonElementary(reason) if reason == self.reason))
    }
}

/// Solves D(y) + f y = g in the given differential field.
///
/// The base rational equation is solved using finite pole and infinity bounds.
/// Higher levels support a multiplier from the lower field; some coupled
/// primitive equations return [`RischError::Unsupported`].
pub fn solve_rde(
    tower: &DifferentialTower,
    f: &RationalFunction,
    g: &RationalFunction,
) -> Result<RdeOutcome> {
    tower.validate(f)?;
    tower.validate(g)?;
    rde::solve(tower, tower.extensions().len(), f, g)
}

/// Integrates an element expressed in the verified tower coordinates.
pub fn integrate_in_tower(
    tower: &DifferentialTower,
    integrand: &RationalFunction,
) -> Result<RischOutcome> {
    with_unsupported(|| {
        tower.validate(integrand)?;
        Ok(match reduction::integrate(tower, integrand.clone())? {
            reduction::Decision::Elementary(witness) => {
                if witness.derivative(tower)? != *integrand {
                    return Err(RischError::Invariant("elementary derivative mismatch"));
                }
                RischOutcome::Elementary(tower.render(&witness.to_expr()?)?)
            }
            reduction::Decision::NonElementary(reason) => {
                RischOutcome::ProvablyNonElementary(Box::new(NonElementaryCertificate {
                    tower: tower.clone(),
                    integrand: integrand.clone(),
                    reason,
                }))
            }
        })
    })
}

fn with_unsupported(operation: impl FnOnce() -> Result<RischOutcome>) -> Result<RischOutcome> {
    match operation() {
        Err(RischError::Unsupported(reason)) => Ok(RischOutcome::Unsupported(reason)),
        Err(RischError::Elimination(EliminationError::ResourceLimit { .. })) => Ok(
            RischOutcome::Unsupported(RischUnsupported::Limit("resultant")),
        ),
        Err(RischError::Matrix(SparseMatrixError::ResourceLimit { .. })) => Ok(
            RischOutcome::Unsupported(RischUnsupported::Limit("coefficient system")),
        ),
        result => result,
    }
}

#[cfg(test)]
mod tests;
