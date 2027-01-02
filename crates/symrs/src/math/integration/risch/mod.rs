//! Exact elementary integration in certified primitive and hyperexponential towers.
//!
//! Equalities are differential-field identities, valid locally on the common domain
//! of the input and output. A negative decision is only returned after verifying
//! the hypotheses of its residue or differential-equation obstruction.

#[cfg(test)]
mod charlwood;
mod elliptic;
mod hermite;
mod liouvillian;
mod mixed;
mod polynomial;
mod radical;
mod rde;
mod reduction;
mod residues;
mod tower;

use symrs_algebra::{
    EliminationError, FactorizationError, ParametricPolynomialError, SparseMatrixError,
};
use thiserror::Error;

use crate::math::RationalFunctionError;
use crate::{DomainCondition, Expr, ExprError, RationalFunction, Symbol};

pub use elliptic::hyperelliptic::{
    HyperellipticObstruction, NonTorsionCertificate, OrderMismatch, TorsionFilterOutcome,
    certify_hyperelliptic_expression, certify_mumford_non_torsion, verify_mumford_certificate,
};
pub use rde::{RdeObstruction, RdeOutcome, limited_integrate, parametric_log_derivative};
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
        Self::unbounded()
    }
}

impl RischLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_extensions: usize::MAX,
            max_degree: usize::MAX,
            max_rde_degree: usize::MAX,
        }
    }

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
    Cancelled(#[from] symrs_core::Cancelled),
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

/// Integrates elementary towers and simple radicals, including elliptic reductions.
/// For additional special functions, use [`integrate_liouvillian`].
pub fn integrate_risch(expression: &Expr, variable: &Symbol) -> Result<RischOutcome> {
    integrate_risch_with_limits(expression, variable, RischLimits::default())
}

/// Like [`integrate_risch`], with explicit finite work limits.
pub fn integrate_risch_with_limits(
    expression: &Expr,
    variable: &Symbol,
    limits: RischLimits,
) -> Result<RischOutcome> {
    symrs_core::check_cancelled_now()?;
    let normalized = super::structure::normalize(expression, variable)?;
    integrate_prepared(&normalized, expression, variable, limits)
}

// The tower needs independent generators. Algebraic reductions instead verify
// against the source atoms (e.g. sqrt(q) inside a logarithm is not a new atom q^(1/2)).
pub(super) fn integrate_prepared(
    normalized: &Expr,
    expression: &Expr,
    variable: &Symbol,
    limits: RischLimits,
) -> Result<RischOutcome> {
    let decision = with_unsupported(|| {
        let (tower, integrand) = DifferentialTower::from_expression(normalized, variable, limits)?;
        integrate_in_tower(&tower, &integrand)
    })?;
    if matches!(
        decision,
        RischOutcome::Unsupported(RischUnsupported::Expression)
    ) {
        with_unsupported(|| {
            if let Some(value) = radical::integrate(expression, variable, limits)? {
                return Ok(RischOutcome::Elementary(value));
            }
            if let Some(value) = mixed::integrate(expression, variable, limits)? {
                return Ok(value);
            }
            Ok(elliptic::integrate(expression, variable, limits)?.unwrap_or(decision))
        })
        .map(|outcome| outcome.with_domain(expression))
    } else {
        Ok(decision.with_domain(normalized))
    }
}

/// Try local elementary rules, then the differential tower. If the elementary
/// decision is negative or inconclusive, try a special-function primitive
/// without discarding the original obstruction on a miss.
pub fn integrate_liouvillian(expression: &Expr, variable: &Symbol) -> Result<RischOutcome> {
    integrate_liouvillian_with_limits(expression, variable, RischLimits::default())
}

/// Like [`integrate_liouvillian`], with explicit finite work limits.
pub fn integrate_liouvillian_with_limits(
    expression: &Expr,
    variable: &Symbol,
    limits: RischLimits,
) -> Result<RischOutcome> {
    let decision = local_or_tower(expression, variable, limits)?;
    match decision {
        RischOutcome::Elementary(_)
        | RischOutcome::Special(_)
        | RischOutcome::Unsupported(RischUnsupported::Limit(_)) => Ok(decision),
        _ => with_unsupported(|| {
            Ok(
                match liouvillian::integrate(expression, variable, limits)? {
                    Some(value) => RischOutcome::Special(value).with_domain(expression),
                    None => decision,
                },
            )
        }),
    }
}

// Local rules do not account for tower work. Explicit budgets must use
// the bounded reductions, even for summands of a special-function primitive.
fn local_or_tower(
    expression: &Expr,
    variable: &Symbol,
    limits: RischLimits,
) -> Result<RischOutcome> {
    if limits == RischLimits::unbounded() {
        symrs_core::check_cancelled_now()?;
        if let Some(value) = super::fast_path::derive(expression, variable) {
            return Ok(RischOutcome::Elementary(value).with_domain(expression));
        }
    }
    integrate_risch_with_limits(expression, variable, limits)
}

/// A successful decision or an explicit limitation, never a heuristic negative.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RischOutcome {
    Elementary(Expr),
    /// A primitive expressed using special functions, not an elementary decision.
    Special(Expr),
    ProvablyNonElementary(Box<NonElementaryCertificate>),
    Unsupported(RischUnsupported),
}

impl RischOutcome {
    fn with_domain(self, input: &Expr) -> Self {
        let attach = |value: Expr| value.with_conditions(input.domain_conditions().iter().cloned());
        match self {
            Self::Elementary(value) => Self::Elementary(attach(value)),
            Self::Special(value) => Self::Special(attach(value)),
            Self::ProvablyNonElementary(mut proof) => {
                proof.conditions = input.domain_conditions().to_vec();
                Self::ProvablyNonElementary(proof)
            }
            other => other,
        }
    }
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
    conditions: Vec<DomainCondition>,
}

impl NonElementaryCertificate {
    pub fn tower(&self) -> &DifferentialTower {
        &self.tower
    }

    pub fn integrand(&self) -> &RationalFunction {
        &self.integrand
    }

    /// Domain on which the source reduces to this tower element.
    pub fn validity_conditions(&self) -> &[DomainCondition] {
        &self.conditions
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
/// Higher levels clear normal poles, bound Laurent support at special places,
/// and reduce the resulting polynomial equation to lower coefficient fields.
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
                    conditions: Vec::new(),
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
