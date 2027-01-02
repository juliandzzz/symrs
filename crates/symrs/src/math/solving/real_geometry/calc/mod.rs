//! Cylindrical algebraic coverings for real arithmetic (arXiv:2411.03070).
//! Quantified fibers need a single witness or a complete counter-cover.
//! Parameter fibers retain both truth values until the whole line is covered.
//! Unlike global CAD, only the supports of retained local proofs project.

pub mod cover;
mod plan;
mod search;

#[cfg(test)]
mod benchmarks;

use super::formula::{Matrix, Quantifier, RealFormula};
use super::limits::{CadLimits, GeometryError, Work};
use crate::Symbol;
use crate::math::solving::real_algebraic::RealAlgebraic;
use plan::Plan;
use search::{Scope, Search};

type Point = [(Symbol, RealAlgebraic)];

/// Budgets for one search, including exact operations and description refinement.
#[derive(Default, Clone, Copy, Debug)]
pub struct CalcLimits {
    cad: CadLimits,
}

impl CalcLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            cad: CadLimits::unbounded(),
        }
    }

    /// Install all budgets, including algebraic isolation and resultant limits.
    #[must_use]
    pub const fn with_cad_limits(mut self, limits: CadLimits) -> Self {
        self.cad = limits;
        self
    }

    #[must_use]
    pub const fn with_max_cells(mut self, value: usize) -> Self {
        self.cad = self.cad.with_max_cells(value);
        self
    }

    #[must_use]
    pub const fn with_max_steps(mut self, value: usize) -> Self {
        self.cad = self.cad.with_max_steps(value);
        self
    }

    #[must_use]
    pub const fn with_max_variables(mut self, value: usize) -> Self {
        self.cad = self.cad.with_max_variables(value);
        self
    }

    pub(super) fn work(self) -> Work {
        Work::new(self.cad)
    }
}

/// Find a complete exact model of a quantifier-free formula. `None` means
/// that the search proved infeasibility by covering the real fibers.
pub fn solve(
    formula: &RealFormula,
    limits: CalcLimits,
) -> Result<Option<Vec<(Symbol, RealAlgebraic)>>, GeometryError> {
    let mut work = limits.work();
    let (prefix, matrix) = prepare(formula, &mut work)?;
    if !prefix.is_empty() {
        return Err(GeometryError::QuantifiedFormula);
    }
    let variables: Vec<_> = formula.free_variables().into_iter().collect();
    let plan = Plan::compile(prefix, matrix, &mut work)?;
    let mut search = Search::new(&mut work);
    if search.run(&plan, Scope::Model, &variables)? == Matrix::Constant(false) {
        return Ok(None);
    }
    let model = search.complete_model(&variables)?;
    if !formula.evaluate_with_work(&model, &mut work)? {
        return Err(GeometryError::Invariant("invalid covering witness"));
    }
    Ok(Some(model))
}

/// Decide a closed, possibly non-prenex, first-order real sentence.
pub fn decide(formula: &RealFormula, limits: CalcLimits) -> Result<bool, GeometryError> {
    let mut work = limits.work();
    let (prefix, matrix) = prepare(formula, &mut work)?;
    if !formula.free_variables().is_empty() {
        return Err(GeometryError::OpenFormula);
    }
    match eliminate(prefix, matrix, &mut work)? {
        Matrix::Constant(truth) => Ok(truth),
        _ => Err(GeometryError::Invariant(
            "closed covering retained free parameters",
        )),
    }
}

/// Eliminate quantified coordinates, retaining the mixed parameter covering
/// as a quantifier-free Boolean combination of polynomial comparisons.
pub fn eliminate_quantifiers(
    formula: &RealFormula,
    limits: CalcLimits,
) -> Result<RealFormula, GeometryError> {
    let mut work = limits.work();
    let (prefix, matrix) = prepare(formula, &mut work)?;
    eliminate(prefix, matrix, &mut work).map(RealFormula::from_matrix)
}

pub(super) fn prepare(
    formula: &RealFormula,
    work: &mut Work,
) -> Result<(Vec<Quantifier>, Matrix), GeometryError> {
    formula.validate(work, 0)?;
    let (prefix, matrix) = formula.prenex()?;
    work.validate_variables(formula.free_variables().len().saturating_add(prefix.len()))?;
    Ok((prefix, matrix))
}

pub(super) fn eliminate(
    mut prefix: Vec<Quantifier>,
    matrix: Matrix,
    work: &mut Work,
) -> Result<Matrix, GeometryError> {
    let mut free = matrix.free_variables();
    prefix.retain(|q| free.remove(q.variable()));
    if prefix.is_empty() {
        return Ok(matrix);
    }
    let plan = Plan::compile(prefix, matrix, work)?;
    let parameters: Vec<_> = free.into_iter().collect();
    Search::new(work).run(&plan, Scope::Parameter, &parameters)
}
