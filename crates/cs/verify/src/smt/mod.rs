//! Lazy CDCL(T) over exact rational polynomials, with CAD or NLSAT theory search.

mod query;
mod theory;

use symrs::math::real_geometry::GeometryError;
use symrs::math::solving::real_geometry::CadLimits;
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
/// CAD (including its optional VS and ideal prechecks) and NLSAT have independent per-query budgets.
#[derive(Clone, Copy, Debug)]
pub struct SmtLimits {
    max_formula_nodes: usize,
    max_theory_checks: usize,
    cad: CadLimits,
    nlsat: NlsatLimits,
    ideal: ModuleIdealLimits,
    virtual_substitution: Option<VsLimits>,
}

impl SmtLimits {
    pub fn new(max_formula_nodes: usize, max_theory_checks: usize, cad: CadLimits) -> Self {
        Self {
            max_formula_nodes,
            max_theory_checks,
            cad,
            nlsat: NlsatLimits::default(),
            ideal: ModuleIdealLimits::default(),
            virtual_substitution: Some(VsLimits::default()),
        }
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
}

impl Default for SmtLimits {
    fn default() -> Self {
        Self::new(2048, 256, CadLimits::default())
    }
}

/// Selects the exact real-arithmetic theory backend; CAD remains the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SmtBackend {
    #[default]
    Cad,
    Nlsat,
}

/// Configurable SMT solver. Existing formula and free-function entrypoints
/// retain their CAD behavior.
#[derive(Clone, Copy, Debug, Default)]
pub struct SmtSolver {
    limits: SmtLimits,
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
    #[error("SMT formula exceeds its node or nesting limit")]
    FormulaSize,
    #[error("SMT theory-check budget exhausted")]
    TheoryChecks,
    #[error("exact real theory decision failed: {0}")]
    Theory(#[from] GeometryError),
    #[error("the real theory did not return a satisfying exact sample")]
    InvalidWitness,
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
