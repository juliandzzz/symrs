//! Exact standard-form optimization over rational-function fields.
//!
//! The one-parameter solver lifts a rational simplex witness, then isolates only
//! the roots needed to certify that witness. Singleton cells are evaluated in
//! their own ordered field; in particular a singular minor is never continued
//! by canceling a pole. The basis certifier also works over several parameters.

use std::collections::HashSet;

use num_rational::BigRational;
use thiserror::Error;

use super::{
    linear_program::{LinearProgramError, LinearProgramLimits},
    real_algebraic::{RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits},
    real_geometry::{
        CadLimits, GeometryError,
        formula::{RealFormula, RelationOp},
    },
};
use crate::math::{
    RationalFunctionError, RationalFunctionMatrixError, SparseMatrixError, SparseMatrixLimits,
};
use crate::{
    DomainCondition, Expr, Polynomial, RationalFunction as F, SparseRationalFunctionMatrix, Symbol,
};

mod algebraic;
mod basis;
mod limits;
mod partition;
mod sampling;

#[cfg(test)]
mod physics_tests;
#[cfg(test)]
mod tests;

pub use limits::ParametricLpLimits;

/// Standard form: maximize `objectiveᵀ x`, subject to `matrix x = rhs`, `x ≥ 0`.
#[derive(Clone, Debug)]
pub struct ParametricLp {
    pub matrix: Vec<Vec<F>>,
    pub rhs: Vec<F>,
    pub objective: Vec<F>,
    /// Additional polynomials required to be nonzero, e.g. removable input holes.
    pub excluded: Vec<Polynomial>,
}

/// Rational interval, with `None` denoting the corresponding infinity.
/// The default is the entire real line.
#[derive(Clone, Debug, Default)]
pub struct ParametricLpDomain {
    pub lower: Option<BigRational>,
    pub upper: Option<BigRational>,
    pub lower_closed: bool,
    pub upper_closed: bool,
}

/// Complete sorted partition of the domain minus undefined inputs.
#[derive(Clone, Debug)]
pub struct ParametricLpSolution {
    pub parameter: Symbol,
    pub chambers: Vec<ParametricLpChamber>,
    /// Distinct poles or removable holes within the requested domain.
    pub poles: Vec<RealAlgebraic>,
}

/// An open interval or a singleton (then both bounds are the same finite root).
/// Witnesses are rational functions restricted to this cell, including at a singleton.
#[derive(Clone, Debug)]
pub struct ParametricLpChamber {
    pub lower: Option<RealAlgebraic>,
    pub upper: Option<RealAlgebraic>,
    pub is_point: bool,
    pub outcome: ParametricLpOutcome,
}

/// Exact certificates in the original coordinates and row orientation.
#[derive(Clone, Debug)]
pub enum ParametricLpOutcome {
    Optimal(Box<ParametricBasisCertificate>),
    /// `Aᵀ y ≥ 0`, `bᵀ y < 0`.
    Infeasible {
        multipliers: Vec<F>,
    },
    /// A feasible point and a direction with `A d = 0`, `d ≥ 0`, `cᵀ d > 0`.
    Unbounded {
        feasible_point: Vec<F>,
        improving_ray: Vec<F>,
    },
}

/// An exact basis and its necessary and sufficient pointwise sign conditions.
/// All indices are zero-based. At a rank drop, `rows` names the independent
/// equations; residual conditions still check every omitted equation.
#[derive(Clone, Debug)]
pub struct ParametricBasisCertificate {
    pub basis: Vec<usize>,
    pub rows: Vec<usize>,
    pub determinant: F,
    pub primal: Vec<F>,
    pub dual: Vec<F>,
    pub reduced_costs: Vec<F>,
    pub objective: F,
    /// Each pair means that the denominator is nonzero and the indicated
    /// comparison of the fraction with zero holds.
    pub conditions: Vec<(F, RelationOp)>,
    /// Validity on the chamber or on the supplied semialgebraic domain.
    /// `None` means no domain was given to the stand-alone basis certifier.
    pub certified: Option<bool>,
}

/// Malformed inputs, finite budgets, and failures of underlying exact operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ParametricLpError {
    /// The caller requested cancellation or a deadline expired.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("invalid parametric LP: {0}")]
    Invalid(&'static str),
    #[error("parametric LP exceeded the {0} limit")]
    Limit(&'static str),
    #[error("parametric LP certificate invariant failed: {0}")]
    Invariant(&'static str),
    #[error(transparent)]
    LinearProgram(#[from] LinearProgramError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    #[error(transparent)]
    RowReduction(#[from] SparseMatrixError),
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
}

/// Result of a parametric LP operation.
pub type Result<T> = std::result::Result<T, ParametricLpError>;

/// Partitions one interval into certified optimal, infeasible and unbounded cells.
///
/// # Errors
/// Rejects extra symbols, invalid dimensions or bounds, and returns a typed error
/// rather than a partial solution if an exact operation exceeds its budget.
pub fn solve_parametric_lp(
    problem: &ParametricLp,
    parameter: &Symbol,
    domain: ParametricLpDomain,
    limits: ParametricLpLimits,
) -> Result<ParametricLpSolution> {
    problem.validate(Some(parameter), limits)?;
    partition::solve(problem, parameter, domain, limits)
}

/// Lifts a column basis of size `rank(matrix)` over any number of parameters.
/// Independent rows define its square minor; all original equations, including
/// the right-hand sides of dependent rows, remain certificate conditions.
/// With a domain, decides whether the domain implies **all** conditions,
/// including definedness. One free parameter uses a certified univariate sign
/// sweep; multiple parameters use joint real quantifier elimination.
///
/// # Errors
/// Rejects malformed or identically singular bases and propagates algebra,
/// resource and real-geometry errors.
pub fn certify_parametric_basis(
    problem: &ParametricLp,
    basis: &[usize],
    domain: Option<&RealFormula>,
    limits: ParametricLpLimits,
) -> Result<ParametricBasisCertificate> {
    problem.validate(None, limits)?;
    if basis.len() > problem.rhs.len()
        || basis.iter().any(|&j| j >= problem.objective.len())
        || basis.iter().collect::<HashSet<_>>().len() != basis.len()
    {
        return Err(ParametricLpError::Invalid(
            "expected distinct valid basis columns, one per independent row",
        ));
    }
    let rows = problem.basis_rows(basis.len())?;
    let minor = basis::Minor::new(problem, rows, basis.to_vec(), limits)?;
    let mut certificate = minor.certificate(problem, limits)?;
    if let Some(domain) = domain {
        certificate.certified = Some(basis::decide(&certificate.conditions, domain, limits)?);
    } else if certificate.conditions.iter().any(|(value, relation)| {
        *relation == RelationOp::Eq && !value.is_zero() && value.as_rational().is_some()
    }) {
        // Even without a requested domain, a constant contradiction rules out every fiber.
        certificate.certified = Some(false);
    }
    Ok(certificate)
}

impl ParametricLp {
    /// Constructs a model with field semantics. Both public operations check dimensions.
    pub fn new(matrix: Vec<Vec<F>>, rhs: Vec<F>, objective: Vec<F>) -> Self {
        Self {
            matrix,
            rhs,
            objective,
            excluded: Vec::new(),
        }
    }

    /// Converts expressions while retaining source nonzero guards even after cancellation.
    ///
    /// # Errors
    /// Rejects nonrational expressions and unsupported domain predicates.
    pub fn from_expressions(
        matrix: &[Vec<Expr>],
        rhs: &[Expr],
        objective: &[Expr],
    ) -> Result<Self> {
        crate::check_cancelled()?;
        let mut excluded = Vec::new();
        let mut convert = |row: &[Expr]| -> Result<Vec<F>> {
            row.iter()
                .map(|value| {
                    crate::check_cancelled()?;
                    for condition in value.domain_conditions() {
                        let DomainCondition::NonZero(guard) = condition else {
                            return Err(ParametricLpError::Invalid(
                                "unsupported expression predicate",
                            ));
                        };
                        let g = F::from_expr_algebraic(guard)?;
                        excluded.push(g.numerator().clone());
                        excluded.push(g.denominator().clone());
                    }
                    Ok(F::from_expr_algebraic(value)?)
                })
                .collect()
        };
        Ok(Self {
            matrix: matrix
                .iter()
                .map(|row| convert(row))
                .collect::<Result<_>>()?,
            rhs: convert(rhs)?,
            objective: convert(objective)?,
            excluded,
        })
    }

    fn basis_rows(&self, basis_size: usize) -> Result<Vec<usize>> {
        if basis_size == self.matrix.len() {
            // The minor determinant already checks independence for a full row basis.
            return Ok((0..basis_size).collect());
        }

        // Pivot columns of Aᵀ name original equations, so the lifted dual needs
        // only zero extension, not a reconstruction of row operations.
        let entries = self.matrix.iter().enumerate().flat_map(|(i, row)| {
            row.iter()
                .enumerate()
                .filter(|(_, value)| !value.is_zero())
                .map(move |(j, value)| (j, i, value.clone()))
        });
        let limits = SparseMatrixLimits::unbounded();
        let transpose = SparseRationalFunctionMatrix::from_triplets_with_limits(
            self.objective.len(),
            self.matrix.len(),
            entries,
            limits,
        )?;
        let (_, rows, _) = transpose.echelon_form_with_limits(limits)?;
        if rows.len() != basis_size {
            return Err(ParametricLpError::Invalid(
                "expected one basis column per independent row",
            ));
        }
        Ok(rows)
    }

    fn coefficients(&self) -> impl Iterator<Item = &F> {
        self.matrix
            .iter()
            .flatten()
            .chain(&self.rhs)
            .chain(&self.objective)
    }

    fn guards(&self) -> impl Iterator<Item = &Polynomial> {
        let mut seen = HashSet::new();
        self.coefficients()
            .map(F::denominator)
            .chain(&self.excluded)
            .filter(move |g| !g.variables().is_empty() && seen.insert(*g))
    }

    fn validate(&self, parameter: Option<&Symbol>, limits: ParametricLpLimits) -> Result<()> {
        crate::check_cancelled()?;
        let (m, n) = (self.rhs.len(), self.objective.len());
        if m > limits.max_constraints {
            return Err(ParametricLpError::Limit("constraints"));
        }
        if n > limits.max_variables {
            return Err(ParametricLpError::Limit("variables"));
        }
        if m != self.matrix.len() || self.matrix.iter().any(|row| row.len() != n) {
            return Err(ParametricLpError::Invalid(
                "inconsistent matrix, RHS or objective dimensions",
            ));
        }
        if self.excluded.iter().any(Polynomial::is_zero) {
            return Err(ParametricLpError::Invalid("identically zero domain guard"));
        }
        let polynomials = self
            .coefficients()
            .flat_map(|f| [f.numerator(), f.denominator()]);
        for polynomial in polynomials.chain(&self.excluded) {
            limits.check_polynomial(polynomial)?;
            if let Some(t) = parameter
                && polynomial.variables().iter().any(|v| v != t)
            {
                return Err(ParametricLpError::Invalid(
                    "unexpected symbol in one-parameter model",
                ));
            }
        }
        Ok(())
    }
}
