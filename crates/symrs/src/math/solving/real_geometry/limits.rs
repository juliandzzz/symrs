use symrs_algebra::elimination::{EliminationError, EliminationLimits};
use symrs_algebra::{
    PolynomialConversionError, RationalFunctionError, SquareFreeError, SubresultantError,
};
use thiserror::Error;

use super::super::linear_program::LinearProgramLimits;
use crate::math::solving::real_algebraic::{RealAlgebraicError, RealAlgebraicLimits};
use crate::{Polynomial, PolynomialError, Symbol};

/// Optional bounds shared by exact real-geometry operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CadLimits {
    max_cells: usize,
    max_variables: usize,
    max_steps: usize,
    sos_search: (usize, u32),
    max_sos_tableau_cells: usize,
    elimination: EliminationLimits,
    algebraic: RealAlgebraicLimits,
}

impl Default for CadLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl CadLimits {
    /// Removes work limits on CAD, SOS, elimination and real-root isolation.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_cells: usize::MAX,
            max_variables: usize::MAX,
            max_steps: usize::MAX,
            sos_search: (usize::MAX, u32::MAX),
            max_sos_tableau_cells: usize::MAX,
            elimination: EliminationLimits::unbounded(),
            algebraic: RealAlgebraicLimits::unbounded(),
        }
    }

    /// Bounds the total number of nonroot cells retained by CAD.
    #[must_use]
    pub const fn with_max_cells(mut self, maximum: usize) -> Self {
        self.max_cells = maximum;
        self
    }

    /// Bounds the number of ordered variables (including quantifier binders).
    #[must_use]
    pub const fn with_max_variables(mut self, maximum: usize) -> Self {
        self.max_variables = maximum;
        self
    }

    /// Returns the configured variable-count limit.
    #[must_use]
    pub const fn max_variables(&self) -> usize {
        self.max_variables
    }

    /// Returns the configured cell-count limit.
    #[must_use]
    pub const fn max_cells(&self) -> usize {
        self.max_cells
    }

    /// Returns the configured symbolic-step limit.
    #[must_use]
    pub const fn max_steps(&self) -> usize {
        self.max_steps
    }

    /// Bounds cumulative symbolic steps, including projection and candidate search.
    #[must_use]
    pub const fn with_max_steps(mut self, maximum: usize) -> Self {
        self.max_steps = maximum;
        self
    }

    /// Bounds both simplex pivots and rational-grid candidates; height controls the grid.
    #[must_use]
    pub const fn with_sos_search(mut self, candidates: usize, height: u32) -> Self {
        self.sos_search = (candidates, height);
        self
    }

    /// Bounds dense tableau storage in the binomial SOS feasibility search.
    #[must_use]
    pub const fn with_max_sos_tableau_cells(mut self, cells: usize) -> Self {
        self.max_sos_tableau_cells = cells;
        self
    }

    /// Limits governing projection matrices and intermediate polynomial size.
    #[must_use]
    pub const fn elimination_limits(&self) -> EliminationLimits {
        self.elimination
    }

    /// Limits governing degree, coefficient growth and real-root isolation.
    #[must_use]
    pub const fn real_algebraic_limits(&self) -> RealAlgebraicLimits {
        self.algebraic
    }

    /// Sets the limits for elimination matrices and sparse products.
    #[must_use]
    pub const fn with_elimination_limits(mut self, limits: EliminationLimits) -> Self {
        self.elimination = limits;
        self
    }

    /// Bounds the maximum Sylvester matrix dimension used during projection.
    #[must_use]
    pub const fn with_max_sylvester_dimension(mut self, maximum: usize) -> Self {
        self.elimination.max_sylvester_dimension = maximum;
        self
    }

    /// Sets the limits for individual real-algebraic operations.
    #[must_use]
    pub const fn with_real_algebraic_limits(mut self, limits: RealAlgebraicLimits) -> Self {
        self.algebraic = limits;
        self
    }
}

/// A deterministic bound reached by a real-geometry computation.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum GeometryResource {
    #[error("cell count")]
    Cells,
    #[error("variable count")]
    Variables,
    #[error("symbolic step count")]
    Steps,
    #[error("sparse term count")]
    Terms,
    #[error("polynomial degree")]
    Degree,
    #[error("coefficient bit length")]
    CoefficientBits,
    #[error("matrix dimension")]
    MatrixDimension,
    #[error("interval refinements")]
    Refinements,
    #[error("formula depth")]
    FormulaDepth,
}

/// An invalid input, exact-algebra failure or exhausted work bound.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum GeometryError {
    /// The active cancellation scope was interrupted or timed out.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("real geometry exceeded the {resource} limit ({limit})")]
    ResourceLimit {
        resource: GeometryResource,
        limit: u64,
    },
    #[error("variable {0:?} occurs more than once in an order or sample")]
    DuplicateVariable(Symbol),
    #[error("variable {0:?} is missing from an order or sample")]
    MissingVariable(Symbol),
    #[error("operation requires a quantifier-free real formula")]
    QuantifiedFormula,
    #[error("deciding a real sentence requires no free variables")]
    OpenFormula,
    #[error("a nonzero polynomial is required")]
    ZeroPolynomial,
    #[error("expected a rational univariate polynomial in {0:?}")]
    NotUnivariate(Symbol),
    #[error("invalid SOS monomial basis or Gram matrix dimensions")]
    InvalidGramShape,
    #[error("a Gram matrix coefficient has zero denominator")]
    InvalidGramCoefficient,
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error("univariate polynomial conversion failed: {0:?}")]
    Univariate(PolynomialConversionError),
    #[error(transparent)]
    LinearProgram(#[from] super::super::linear_program::LinearProgramError),
    #[error(transparent)]
    SquareFree(#[from] SquareFreeError),
    #[error(transparent)]
    Subresultant(#[from] SubresultantError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Elimination(#[from] EliminationError),
    #[error(transparent)]
    Factorization(#[from] symrs_algebra::FactorizationError),
    #[error("fiber factorization exceeded the {0:?} bound")]
    FactorizationLimit(symrs_algebra::FactorizationResourceLimit),
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    #[error("real-geometry invariant violated: {0}")]
    Invariant(&'static str),
}

pub(super) struct Work {
    limits: CadLimits,
    steps_left: usize,
    cells_left: usize,
    nullifications: usize,
}

impl Work {
    pub(super) fn new(limits: CadLimits) -> Self {
        Self {
            limits,
            steps_left: limits.max_steps,
            cells_left: limits.max_cells,
            nullifications: 0,
        }
    }

    pub(super) fn step(&mut self, count: usize) -> Result<(), GeometryError> {
        crate::check_cancelled()?;
        self.steps_left = self
            .steps_left
            .checked_sub(count)
            .ok_or_else(|| exceeded(GeometryResource::Steps, self.limits.max_steps))?;
        Ok(())
    }

    pub(super) fn add_cells(&mut self, count: usize) -> Result<(), GeometryError> {
        crate::check_cancelled()?;
        self.cells_left = self
            .cells_left
            .checked_sub(count)
            .ok_or_else(|| exceeded(GeometryResource::Cells, self.limits.max_cells))?;
        Ok(())
    }

    pub(super) fn note_nullification(&mut self) {
        self.nullifications = self.nullifications.saturating_add(1);
    }

    pub(super) fn cad_counts(&self) -> (usize, usize) {
        (self.limits.max_cells - self.cells_left, self.nullifications)
    }

    pub(super) fn validate_variables(&self, count: usize) -> Result<(), GeometryError> {
        check(
            count,
            self.limits.max_variables,
            GeometryResource::Variables,
        )
    }

    pub(super) fn validate_matrix(&self, size: usize) -> Result<(), GeometryError> {
        check(
            size,
            self.limits.elimination.max_sylvester_dimension,
            GeometryResource::MatrixDimension,
        )
    }

    pub(super) fn validate_terms(&self, count: usize) -> Result<(), GeometryError> {
        check(
            count,
            self.limits.elimination.max_intermediate_terms,
            GeometryResource::Terms,
        )
    }

    pub(super) fn validate_polynomial(&self, polynomial: &Polynomial) -> Result<(), GeometryError> {
        self.validate_terms(polynomial.term_count())?;
        for (powers, coefficient) in polynomial.terms() {
            for &power in powers {
                check(
                    power as usize,
                    self.limits.algebraic.max_degree,
                    GeometryResource::Degree,
                )?;
            }
            self.validate_bits(coefficient.numer().bits().max(coefficient.denom().bits()))?;
        }
        Ok(())
    }

    pub(super) fn validate_bits(&self, bits: u64) -> Result<(), GeometryError> {
        let limit = self.limits.algebraic.max_coefficient_bits;
        if bits > limit {
            return Err(GeometryError::ResourceLimit {
                resource: GeometryResource::CoefficientBits,
                limit,
            });
        }
        Ok(())
    }

    pub(super) fn algebraic(&self) -> RealAlgebraicLimits {
        self.limits.algebraic
    }

    pub(super) fn sos_search(&self) -> (usize, u32) {
        self.limits.sos_search
    }

    pub(super) fn sos_lp_limits(&self) -> LinearProgramLimits {
        LinearProgramLimits::unbounded()
            .with_max_pivots(self.limits.sos_search.0)
            .with_max_tableau_cells(self.limits.max_sos_tableau_cells)
            .with_max_coefficient_bits(self.algebraic().max_coefficient_bits)
    }

    pub(super) fn elimination(&self) -> &EliminationLimits {
        &self.limits.elimination
    }
}

pub(super) fn check(
    count: usize,
    limit: usize,
    resource: GeometryResource,
) -> Result<(), GeometryError> {
    crate::check_cancelled()?;
    if count > limit {
        return Err(exceeded(resource, limit));
    }
    Ok(())
}

pub(super) fn exceeded(resource: GeometryResource, limit: usize) -> GeometryError {
    GeometryError::ResourceLimit {
        resource,
        limit: limit as u64,
    }
}
