//! Lazy CDCL(T) over exact rational polynomials with CAD, NLSAT or CAlC.

mod affine;
mod projection;
mod query;
mod theory;

use symrs::math::real_geometry::calc::CalcLimits;
use symrs::math::real_geometry::formula::RealFormula;
use symrs::math::real_geometry::{CadLimits, GeometryError, qe};
use symrs_algebra::ideal::ideals::ModuleIdealLimits;
use thiserror::Error;

pub use symrs::math::real_geometry::formula::RelationOp;

use crate::nlsat::{NlsatConflict, NlsatLimits};
use crate::virtual_sub::VsLimits;

use self::query::search;
pub use self::query::{Formula, Model, ModelError, SmtResult};

/// Quantifier-free SMT formula over the reals and independent propositions.
pub use Formula as SmtFormula;

/// Bounds Boolean and theory search.
/// The skeleton size and total number of theory queries are capped separately.
/// CAD and CAlC share geometry limits unless the covering cell budget is overridden.
/// NLSAT and the optional CAD prechecks have independent budgets.
#[derive(Clone, Copy, Debug)]
pub struct SmtLimits {
    max_formula_nodes: usize,
    max_theory_checks: usize,
    cad: CadLimits,
    max_calc_cells: Option<usize>,
    nlsat: NlsatLimits,
    ideal: ModuleIdealLimits,
    virtual_substitution: Option<VsLimits>,
}

impl SmtLimits {
    /// Removes work budgets; representational limits and cancellation still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_formula_nodes: usize::MAX,
            max_theory_checks: usize::MAX,
            cad: CadLimits::unbounded(),
            max_calc_cells: None,
            nlsat: NlsatLimits::unbounded(),
            ideal: crate::polynomial::UNBOUNDED_IDEAL,
            virtual_substitution: Some(VsLimits::unbounded()),
        }
    }

    pub fn new(max_formula_nodes: usize, max_theory_checks: usize, cad: CadLimits) -> Self {
        Self {
            max_formula_nodes,
            max_theory_checks,
            cad,
            ..Self::unbounded()
        }
    }

    #[must_use]
    pub const fn max_formula_nodes(&self) -> usize {
        self.max_formula_nodes
    }

    #[must_use]
    pub const fn max_theory_checks(&self) -> usize {
        self.max_theory_checks
    }

    #[must_use]
    pub const fn with_max_formula_nodes(mut self, value: usize) -> Self {
        self.max_formula_nodes = value;
        self
    }

    #[must_use]
    pub const fn with_max_theory_checks(mut self, value: usize) -> Self {
        self.max_theory_checks = value;
        self
    }

    #[must_use]
    pub const fn with_cad_limits(mut self, value: CadLimits) -> Self {
        self.cad = value;
        self
    }

    /// Overrides the CAD cell budget for CAlC and hybrid QE only.
    #[must_use]
    pub const fn with_max_calc_cells(mut self, value: usize) -> Self {
        self.max_calc_cells = Some(value);
        self
    }

    #[must_use]
    pub const fn with_nlsat_limits(mut self, value: NlsatLimits) -> Self {
        self.nlsat = value;
        self
    }

    #[must_use]
    pub const fn with_ideal_limits(mut self, value: ModuleIdealLimits) -> Self {
        self.ideal = value;
        self
    }

    /// Use these budgets for the univariate virtual-substitution precheck before CAD.
    #[must_use]
    pub const fn with_virtual_substitution_limits(mut self, value: VsLimits) -> Self {
        self.virtual_substitution = Some(value);
        self
    }

    /// Use CAD (and its ideal precheck) without virtual substitution.
    #[must_use]
    pub const fn without_virtual_substitution(mut self) -> Self {
        self.virtual_substitution = None;
        self
    }

    /// Certificate replay uses the same algebraic precision budget as native validation.
    pub(crate) fn model_limits(&self) -> symrs::math::solving::real_algebraic::RealAlgebraicLimits {
        self.cad.real_algebraic_limits()
    }

    fn calc_limits(&self) -> CalcLimits {
        let limits = CalcLimits::unbounded().with_cad_limits(self.cad);
        match self.max_calc_cells {
            Some(maximum) => limits.with_max_cells(maximum),
            None => limits,
        }
    }

    fn charge_theory_check(&mut self) -> Result<(), SmtUnknown> {
        symrs_core::check_cancelled()?;
        self.max_theory_checks = self
            .max_theory_checks
            .checked_sub(1)
            .ok_or(SmtUnknown::TheoryChecks)?;
        Ok(())
    }
}

impl Default for SmtLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// Selects the exact real-arithmetic theory backend; CAD remains the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SmtBackend {
    #[default]
    Cad,
    Nlsat,
    /// Cylindrical algebraic coverings, learning one clause per infeasible cube.
    Calc,
}

#[cfg(test)]
pub(crate) const BACKENDS: [SmtBackend; 3] = [SmtBackend::Cad, SmtBackend::Nlsat, SmtBackend::Calc];

/// Configurable SMT solver. Existing formula and free-function entrypoints
/// retain their CAD behavior.
#[derive(Clone, Copy, Debug, Default)]
pub struct SmtSolver {
    pub(crate) limits: SmtLimits,
    backend: SmtBackend,
}

impl SmtSolver {
    pub fn new(limits: SmtLimits) -> Self {
        Self {
            limits,
            ..Self::default()
        }
    }

    pub fn with_backend(mut self, backend: SmtBackend) -> Self {
        self.backend = backend;
        self
    }

    pub fn solve(&self, formula: &SmtFormula) -> Result<SmtResult, SmtUnknown> {
        self.solve_iter([formula])
    }

    pub fn solve_all(&self, formulas: &[SmtFormula]) -> Result<SmtResult, SmtUnknown> {
        self.solve_iter(formulas)
    }

    /// Eliminates real quantifiers by hybrid QE and searches for a model of
    /// the free variables with the selected backend. A true sentence has an empty model.
    ///
    /// The node limit applies to both the input and the resulting Boolean skeleton.
    /// QE consumes one theory check only when the input contains a quantifier.
    ///
    /// # Errors
    /// Returns an error on cancellation, exhausted limits or an inconclusive theory decision.
    pub fn solve_quantified(&self, formula: &RealFormula) -> Result<SmtResult, SmtUnknown> {
        if !query::has_quantifiers(formula, self.limits.max_formula_nodes)? {
            return self.solve(&SmtFormula::from_real_formula(formula)?);
        }
        let mut solver = *self;
        solver.limits.charge_theory_check()?;
        let reduced = qe::eliminate_quantifiers_hybrid(formula, solver.limits.calc_limits())?;
        let mut result = solver.solve(&SmtFormula::from_real_formula(&reduced)?)?;
        if let SmtResult::Sat(model) = &mut result {
            // Projection can remove a free coordinate whose value is unconstrained.
            let free = formula.free_variables();
            model.complete_constants(free.iter().map(symrs::Symbol::name), std::iter::empty())?;
            symrs_core::check_cancelled()?;
        }
        Ok(result)
    }

    fn solve_iter<'a>(
        &self,
        formulas: impl IntoIterator<Item = &'a SmtFormula>,
    ) -> Result<SmtResult, SmtUnknown> {
        search(formulas, self.limits, self.backend, |_| {}).map(SmtResult::from_model)
    }
}

/// Exact nonlinear SMT using conflict-driven real-algebraic search.
#[derive(Clone, Copy, Debug, Default)]
pub struct NlsatSolver {
    limits: SmtLimits,
}

impl NlsatSolver {
    pub fn new(limits: SmtLimits) -> Self {
        Self { limits }
    }

    pub fn solve(&self, formula: &SmtFormula) -> Result<NlsatResult, SmtUnknown> {
        self.solve_iter([formula])
    }

    pub fn solve_all(&self, formulas: &[SmtFormula]) -> Result<NlsatResult, SmtUnknown> {
        self.solve_iter(formulas)
    }

    fn solve_iter<'a>(
        &self,
        formulas: impl IntoIterator<Item = &'a SmtFormula>,
    ) -> Result<NlsatResult, SmtUnknown> {
        let mut conflicts = Vec::new();
        let model = search(formulas, self.limits, SmtBackend::Nlsat, |conflict| {
            conflicts.push(conflict)
        })?;
        Ok(match model {
            Some(model) => NlsatResult::Sat(model),
            None => NlsatResult::Unsat(conflicts),
        })
    }
}

/// An exact model, or the real-theory clauses that made the Boolean
/// skeleton unsatisfiable. A purely Boolean contradiction needs no clauses.
#[derive(Debug)]
pub enum NlsatResult {
    Sat(Model),
    Unsat(Vec<NlsatConflict>),
}

/// A resource limit or inability to certify the outcome, never an UNSAT proof.
#[derive(Debug, Error)]
pub enum SmtUnknown {
    #[error("SMT formula exceeds its node limit")]
    FormulaSize,
    #[error("SMT theory-check budget exhausted")]
    TheoryChecks,
    #[error("exact real theory decision failed: {0}")]
    Theory(#[from] GeometryError),
    #[error("the real theory did not return a satisfying exact sample")]
    InvalidWitness,
}

impl From<symrs_core::Cancelled> for SmtUnknown {
    fn from(error: symrs_core::Cancelled) -> Self {
        Self::Theory(GeometryError::Cancelled(error))
    }
}

/// Searches the Boolean skeleton with CDCL, learning only conflicts proved in
/// the real theory. A returned model satisfies every theory literal selected
/// by the Boolean model, including the complements of false atoms.
pub fn solve(formula: &Formula, limits: SmtLimits) -> SmtResult {
    formula
        .solve_with_limits(limits)
        .unwrap_or_else(SmtResult::Unknown)
}

/// Solves a conjunction with the default SMT limits, returning one shared model.
/// An empty slice represents the true formula.
///
/// # Errors
///
/// Returns an error if the solver cannot certify an outcome.
pub fn smt_solve_all(formulas: &[SmtFormula]) -> Result<SmtResult, SmtUnknown> {
    smt_solve_all_with_limits(formulas, SmtLimits::default())
}

/// Solves a conjunction within one shared set of SMT limits.
///
/// # Errors
///
/// Returns an error when the limits are exhausted or exact theory search fails.
pub fn smt_solve_all_with_limits(
    formulas: &[SmtFormula],
    limits: SmtLimits,
) -> Result<SmtResult, SmtUnknown> {
    search(formulas, limits, SmtBackend::Cad, |_| {}).map(SmtResult::from_model)
}

pub(crate) fn solve_under(context: &Formula, violation: &Formula, limits: SmtLimits) -> SmtResult {
    search([context, violation], limits, SmtBackend::Cad, |_| {})
        .map_or_else(SmtResult::Unknown, SmtResult::from_model)
}

#[cfg(test)]
mod tests;
