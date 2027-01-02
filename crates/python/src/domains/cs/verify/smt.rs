//! Formula construction, exact DPLL(T) solving, and algebraic witnesses.

use std::collections::BTreeMap;

use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use symrs::real_geometry::GeometryError;
use symrs::{Expr, RealAlgebraic};
use symrs_verify::smt::{self, Formula, Model, RelationOp, SmtLimits, SmtResult as Outcome};
use symrs_verify::{
    NlsatConflict as NativeConflict, NlsatLimits as NativeNlsatLimits, NlsatResult,
    NlsatSolver as NativeNlsatSolver, SmtBackend, SmtLib2Script as NativeSmtLib2Script,
    SmtSolver as NativeSmtSolver, SmtUnknown, export_smtlib2 as native_export_smtlib2,
    parse_smtlib2 as native_parse_smtlib2,
};

use crate::coerce::{Scalar, Variable};
use crate::core::PyExpr;
use crate::core::latex::{escape_latex_text, inline_math, latex, rational_latex};
use crate::display::html;
use crate::math::real_geometry::{PyRealFormula, RealGeometryLimits};
use crate::support::{symrs_error, type_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SmtFormula>()?;
    module.add_class::<SmtResult>()?;
    module.add_class::<SmtLib2Script>()?;
    module.add_class::<SmtModel>()?;
    module.add_class::<AlgebraicWitness>()?;
    module.add_class::<SmtSolver>()?;
    module.add_class::<PySmtLimits>()?;
    module.add_class::<NlsatSolver>()?;
    module.add_class::<NlsatLimits>()?;
    module.add_class::<NlsatConflict>()?;
    module.add_function(wrap_pyfunction!(smt_solve, module)?)?;
    module.add_function(wrap_pyfunction!(smt_solve_all, module)?)?;
    module.add_function(wrap_pyfunction!(export_smtlib2, module)?)?;
    module.add_function(wrap_pyfunction!(parse_smtlib2, module)?)?;
    Ok(())
}

/// Quantifier-free real-polynomial and Boolean formula.
#[pyclass(frozen, module = "symrs.verify")]
#[derive(Clone)]
pub(super) struct SmtFormula(pub(super) Formula);

#[pymethods]
impl SmtFormula {
    #[staticmethod]
    fn truth(value: bool) -> Self {
        Self(if value { Formula::True } else { Formula::False })
    }

    #[staticmethod]
    fn proposition(name: String) -> Self {
        Self(Formula::Prop(name))
    }

    #[staticmethod]
    #[pyo3(signature = (left, relation, right=None))]
    fn compare(
        py: Python<'_>,
        left: Scalar,
        relation: &str,
        right: Option<Scalar>,
    ) -> PyResult<Self> {
        let op = relation_operator(relation)?;
        py.detach(|| {
            let rhs = right.map_or_else(|| Expr::integer(0), |value| value.0);
            symrs::real_geometry::formula::PolyConstraint::between_expr(&left.0, &rhs, op)
                .map(|constraint| {
                    let (poly, rel) = constraint.into_parts();
                    Self(Formula::atom(poly, rel))
                })
                .map_err(symrs_error)
        })
    }

    /// Construct the exact polynomial comparison `lhs == rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Scalar(Expr::integer(0))), text_signature = "(lhs, rhs=0)")]
    fn eq(py: Python<'_>, lhs: Scalar, rhs: Scalar) -> PyResult<Self> {
        Self::compare_expr(py, lhs, rhs, Formula::expr_eq)
    }

    /// Construct the exact polynomial comparison `lhs != rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Scalar(Expr::integer(0))), text_signature = "(lhs, rhs=0)")]
    fn ne(py: Python<'_>, lhs: Scalar, rhs: Scalar) -> PyResult<Self> {
        Self::compare_expr(py, lhs, rhs, Formula::expr_ne)
    }

    /// Construct the exact polynomial comparison `lhs < rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Scalar(Expr::integer(0))), text_signature = "(lhs, rhs=0)")]
    fn lt(py: Python<'_>, lhs: Scalar, rhs: Scalar) -> PyResult<Self> {
        Self::compare_expr(py, lhs, rhs, Formula::expr_lt)
    }

    /// Construct the exact polynomial comparison `lhs <= rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Scalar(Expr::integer(0))), text_signature = "(lhs, rhs=0)")]
    fn le(py: Python<'_>, lhs: Scalar, rhs: Scalar) -> PyResult<Self> {
        Self::compare_expr(py, lhs, rhs, Formula::expr_le)
    }

    /// Construct the exact polynomial comparison `lhs > rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Scalar(Expr::integer(0))), text_signature = "(lhs, rhs=0)")]
    fn gt(py: Python<'_>, lhs: Scalar, rhs: Scalar) -> PyResult<Self> {
        Self::compare_expr(py, lhs, rhs, Formula::expr_gt)
    }

    /// Construct the exact polynomial comparison `lhs >= rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Scalar(Expr::integer(0))), text_signature = "(lhs, rhs=0)")]
    fn ge(py: Python<'_>, lhs: Scalar, rhs: Scalar) -> PyResult<Self> {
        Self::compare_expr(py, lhs, rhs, Formula::expr_ge)
    }

    #[staticmethod]
    fn all(py: Python<'_>, formulas: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        Self::formula_children(py, formulas)
            .map(Formula::And)
            .map(Self)
    }

    fn __and__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.junction(py, other, Formula::And)
    }

    #[staticmethod]
    fn any(py: Python<'_>, formulas: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        Self::formula_children(py, formulas)
            .map(Formula::Or)
            .map(Self)
    }

    fn __or__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.junction(py, other, Formula::Or)
    }

    fn __invert__(&self) -> PyResult<Self> {
        check_formula_forest([&self.0])?;
        Ok(Self(!self.0.clone()))
    }

    fn implies(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.combine(Self::resolve(py, other)?, Formula::implies)
    }

    fn iff(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.combine(Self::resolve(py, other)?, |left, right| {
            Formula::Iff(Box::new(left), Box::new(right))
        })
    }

    /// Convert a quantifier-free real formula without eliminating quantifiers.
    #[staticmethod]
    fn from_real_formula(py: Python<'_>, formula: &PyRealFormula) -> PyResult<Self> {
        convert_real_formula(py, formula).map(Self)
    }

    /// Solve this formula, returning an exact witness when satisfiable.
    #[pyo3(signature = (*, max_theory_checks=SmtLimits::default().max_theory_checks()))]
    fn solve(&self, py: Python<'_>, max_theory_checks: usize) -> PyResult<SmtResult> {
        solve_formula(py, &self.0, max_theory_checks)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&formula_latex(&self.0))
    }

    fn __bool__(&self) -> PyResult<bool> {
        Err(PyTypeError::new_err(
            "use &, |, ~, or smt_solve for symbolic formulas",
        ))
    }
}

impl SmtFormula {
    fn compare_expr(
        py: Python<'_>,
        lhs: Scalar,
        rhs: Scalar,
        compare: fn(&Expr, &Expr) -> Result<Formula, GeometryError>,
    ) -> PyResult<Self> {
        py.detach(|| compare(&lhs.0, &rhs.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn junction(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        join: impl FnOnce(Vec<Formula>) -> Formula,
    ) -> PyResult<Py<PyAny>> {
        let Some(other) = Self::try_resolve(py, other)? else {
            return Ok(py.NotImplemented());
        };
        let combined = self.combine(other, |left, right| join(vec![left, right]))?;
        Ok(Py::new(py, combined)?.into_any())
    }

    fn combine(
        &self,
        other: ResolvedFormula,
        combine: impl FnOnce(Formula, Formula) -> Formula,
    ) -> PyResult<Self> {
        check_formula_forest([&self.0, other.as_formula()])?;
        Ok(Self(combine(self.0.clone(), other.into_formula())))
    }

    pub(super) fn resolve(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<ResolvedFormula> {
        Self::try_resolve(py, value)?.ok_or_else(|| {
            type_error(
                value,
                "an SmtFormula, a RealFormula, or an object with to_smt_formula()",
            )
        })
    }

    fn try_resolve(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Option<ResolvedFormula>> {
        if let Ok(formula) = value.cast::<Self>() {
            return Ok(Some(ResolvedFormula::Native(formula.clone().unbind())));
        }
        if let Ok(formula) = value.cast::<PyRealFormula>() {
            return convert_real_formula(py, formula.get())
                .map(ResolvedFormula::Converted)
                .map(Some);
        }
        let convert = match value.getattr("to_smt_formula") {
            Ok(convert) => convert,
            Err(error) if error.is_instance_of::<PyAttributeError>(py) => return Ok(None),
            Err(error) => return Err(error),
        };
        let formula = convert.call0()?;
        let formula = formula
            .cast_into::<Self>()
            .map_err(|_| PyTypeError::new_err("to_smt_formula() must return an SmtFormula"))?;
        Ok(Some(ResolvedFormula::Native(formula.unbind())))
    }

    fn formula_children(py: Python<'_>, formulas: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<Formula>> {
        let mut nodes = 1;
        let mut children = Vec::new();
        for formula in &formulas {
            let formula = Self::resolve(py, formula)?;
            check_formula_budget(formula.as_formula(), &mut nodes)?;
            children.push(formula);
        }
        Ok(children
            .into_iter()
            .map(ResolvedFormula::into_formula)
            .collect())
    }
}

#[pyfunction]
#[pyo3(signature = (formula, *, max_theory_checks=SmtLimits::default().max_theory_checks()))]
fn smt_solve(
    py: Python<'_>,
    formula: &Bound<'_, PyAny>,
    max_theory_checks: usize,
) -> PyResult<SmtResult> {
    let formula = SmtFormula::resolve(py, formula)?;
    solve_formula(py, formula.as_formula(), max_theory_checks)
}

/// Decide a conjunction using one shared model and theory-check budget.
#[pyfunction]
#[pyo3(signature = (formulas, *, max_theory_checks=SmtLimits::default().max_theory_checks()))]
fn smt_solve_all(
    py: Python<'_>,
    formulas: &Bound<'_, PyAny>,
    max_theory_checks: usize,
) -> PyResult<SmtResult> {
    let formulas = ResolvedFormula::many(py, formulas)?;
    py.detach(|| {
        let formulas = into_formulas(formulas);
        SmtResult::from_smt(smt::smt_solve_all_with_limits(
            &formulas,
            solver_limits(max_theory_checks),
        ))
    })
}

/// Emit a non-incremental SMT-LIB 2 script for a conjunction.
#[pyfunction]
#[pyo3(signature = (formulas, *, logic="QF_NRA", include_get_model=false))]
fn export_smtlib2(
    py: Python<'_>,
    formulas: &Bound<'_, PyAny>,
    logic: &str,
    include_get_model: bool,
) -> PyResult<String> {
    let formulas = ResolvedFormula::many(py, formulas)?;
    py.detach(|| native_export_smtlib2(&into_formulas(formulas), logic, include_get_model))
        .map_err(symrs_error)
}

/// Parse a non-incremental SMT-LIB 2 script into declarations and formulas.
#[pyfunction]
fn parse_smtlib2(py: Python<'_>, script: &str) -> PyResult<SmtLib2Script> {
    py.detach(|| native_parse_smtlib2(script))
        .map(SmtLib2Script)
        .map_err(symrs_error)
}

/// Declarations and assertions of a parsed SMT-LIB 2 script.
#[pyclass(frozen, module = "symrs.verify")]
struct SmtLib2Script(NativeSmtLib2Script);

#[pymethods]
impl SmtLib2Script {
    #[getter]
    fn logic(&self) -> Option<&'static str> {
        self.0.logic()
    }

    #[getter]
    fn declarations(&self) -> BTreeMap<String, String> {
        self.0
            .declarations()
            .iter()
            .map(|(name, sort)| (name.clone(), sort.to_string()))
            .collect()
    }

    #[getter]
    fn assertions(&self, py: Python<'_>) -> Vec<SmtFormula> {
        py.detach(|| {
            self.0
                .assertions()
                .iter()
                .cloned()
                .map(SmtFormula)
                .collect()
        })
    }

    #[getter]
    fn check_sat(&self) -> bool {
        self.0.check_sat()
    }

    #[getter]
    fn include_get_model(&self) -> bool {
        self.0.include_get_model()
    }
}

/// Boolean and backend-specific budgets for an exact SMT query.
#[pyclass(frozen, name = "SmtLimits", module = "symrs.verify")]
pub(crate) struct PySmtLimits(pub(crate) SmtLimits);

crate::support::py_limits! {
    PySmtLimits(SmtLimits);
    keywords {
        max_formula_nodes: Option<usize> = None,
        max_theory_checks: Option<usize> = None,
        cad_limits: Option<&RealGeometryLimits> = None,
        nlsat_limits: Option<&NlsatLimits> = None,
        virtual_substitution: bool = true,
    } => {
        let mut limits = Self::resolve(None, max_theory_checks, cad_limits, nlsat_limits);
        if let Some(nodes) = max_formula_nodes {
            limits = limits.with_max_formula_nodes(nodes);
        }
        if !virtual_substitution {
            limits = limits.without_virtual_substitution();
        }
        Self(limits)
    }
    html("SmtLimits", "Exact SMT query budgets") |limits| {
        "Formula nodes" => limits.max_formula_nodes(),
        "Theory checks" => limits.max_theory_checks(),
    }
}

impl PySmtLimits {
    fn resolve(
        limits: Option<&Self>,
        max_theory_checks: Option<usize>,
        cad_limits: Option<&RealGeometryLimits>,
        nlsat_limits: Option<&NlsatLimits>,
    ) -> SmtLimits {
        let mut limits = PySmtLimits::native(limits);
        if let Some(count) = max_theory_checks {
            limits = limits.with_max_theory_checks(count);
        }
        if let Some(cad) = cad_limits {
            limits = limits.with_cad_limits(cad.0);
        }
        if let Some(nlsat) = nlsat_limits {
            limits = limits.with_nlsat_limits(nlsat.0);
        }
        limits
    }
}

/// Exact nonlinear SMT with a selectable real-arithmetic backend.
/// Explicit budget keywords override the corresponding entries of `limits`.
#[pyclass(frozen, module = "symrs.verify")]
struct SmtSolver(NativeSmtSolver);

#[pymethods]
impl SmtSolver {
    #[new]
    #[pyo3(signature = (*, backend="cad", max_theory_checks=None, nlsat_limits=None, cad_limits=None, limits=None))]
    fn new(
        backend: &str,
        max_theory_checks: Option<usize>,
        nlsat_limits: Option<&NlsatLimits>,
        cad_limits: Option<&RealGeometryLimits>,
        limits: Option<&PySmtLimits>,
    ) -> PyResult<Self> {
        let backend = match backend {
            "cad" => SmtBackend::Cad,
            "nlsat" => SmtBackend::Nlsat,
            _ => return Err(PyValueError::new_err("backend must be 'cad' or 'nlsat'")),
        };
        let limits = PySmtLimits::resolve(limits, max_theory_checks, cad_limits, nlsat_limits);
        Ok(Self(NativeSmtSolver::new(limits).with_backend(backend)))
    }

    fn solve(&self, py: Python<'_>, formula: &Bound<'_, PyAny>) -> PyResult<SmtResult> {
        let formula = SmtFormula::resolve(py, formula)?;
        py.detach(|| SmtResult::from_smt(self.0.solve(formula.as_formula())))
    }

    fn solve_all(&self, py: Python<'_>, formulas: &Bound<'_, PyAny>) -> PyResult<SmtResult> {
        let formulas = ResolvedFormula::many(py, formulas)?;
        py.detach(|| SmtResult::from_smt(self.0.solve_all(&into_formulas(formulas))))
    }

    /// Solve the script's assertions with this solver's backend and limits.
    fn solve_smtlib2(&self, py: Python<'_>, script: &str) -> PyResult<SmtResult> {
        let outcome = py
            .detach(|| self.0.solve_smtlib2(script))
            .map_err(symrs_error)?;
        SmtResult::from_smt(Ok(outcome))
    }
}

/// Conflict-driven exact nonlinear SMT which reports learned clauses on UNSAT.
#[pyclass(frozen, module = "symrs.verify")]
struct NlsatSolver(NativeNlsatSolver);

#[pymethods]
impl NlsatSolver {
    #[new]
    #[pyo3(signature = (*, limits=None, max_theory_checks=SmtLimits::default().max_theory_checks()))]
    fn new(limits: Option<&NlsatLimits>, max_theory_checks: usize) -> Self {
        let limits =
            solver_limits(max_theory_checks).with_nlsat_limits(NlsatLimits::native(limits));
        Self(NativeNlsatSolver::new(limits))
    }

    fn solve(&self, py: Python<'_>, formula: &Bound<'_, PyAny>) -> PyResult<SmtResult> {
        let formula = SmtFormula::resolve(py, formula)?;
        py.detach(|| SmtResult::from_nlsat(self.0.solve(formula.as_formula())))
    }

    fn solve_all(&self, py: Python<'_>, formulas: &Bound<'_, PyAny>) -> PyResult<SmtResult> {
        let formulas = ResolvedFormula::many(py, formulas)?;
        py.detach(|| SmtResult::from_nlsat(self.0.solve_all(&into_formulas(formulas))))
    }
}

/// Variable, cell, and work limits for one NLSAT theory check.
#[pyclass(frozen, module = "symrs.verify")]
struct NlsatLimits(NativeNlsatLimits);

crate::support::py_limits! {
    NlsatLimits(NativeNlsatLimits);
    keywords {
        max_variables: Option<usize> = None,
        max_cells: Option<usize> = None,
        max_steps: Option<usize> = None,
        geometry: Option<&RealGeometryLimits> = None,
    } => {
        let mut limits = geometry.map_or_else(NativeNlsatLimits::default, |geometry| {
            let cad = geometry.0;
            NativeNlsatLimits::new(cad.max_variables(), cad.max_cells(), cad.max_steps())
                .with_elimination_limits(cad.elimination_limits())
                .with_real_algebraic_limits(cad.real_algebraic_limits())
        });
        if let Some(count) = max_variables {
            limits = limits.with_max_variables(count);
        }
        if let Some(count) = max_cells {
            limits = limits.with_max_cells(count);
        }
        if let Some(count) = max_steps {
            limits = limits.with_max_steps(count);
        }
        Self(limits)
    }
}

/// A learned theory clause represented by the signed atoms it rules out jointly.
#[pyclass(frozen, module = "symrs.verify")]
#[derive(Clone)]
struct NlsatConflict(NativeConflict);

#[pymethods]
impl NlsatConflict {
    #[getter]
    fn constraints(&self, py: Python<'_>) -> Vec<SmtFormula> {
        py.detach(|| {
            self.0
                .constraints()
                .iter()
                .cloned()
                .map(|constraint| {
                    let (polynomial, relation) = constraint.into_parts();
                    SmtFormula(Formula::Atom(polynomial, relation))
                })
                .collect()
        })
    }

    #[getter]
    fn learned_cells(&self) -> usize {
        self.0.learned_cells()
    }

    #[getter]
    fn skipped_stages(&self) -> usize {
        self.0.skipped_stages()
    }
}

/// Exact solver status. Unknown is never an unsatisfiability proof.
#[pyclass(frozen, module = "symrs.verify")]
struct SmtResult {
    outcome: Outcome,
    conflicts: Vec<NlsatConflict>,
}

impl SmtResult {
    fn from_smt(result: Result<Outcome, SmtUnknown>) -> PyResult<Self> {
        let outcome = result.unwrap_or_else(Outcome::Unknown);
        if let Outcome::Unknown(SmtUnknown::Theory(GeometryError::Cancelled(error))) = &outcome {
            return Err(symrs_error(error));
        }
        Ok(Self {
            outcome,
            conflicts: Vec::new(),
        })
    }

    fn from_nlsat(result: Result<NlsatResult, SmtUnknown>) -> PyResult<Self> {
        match result {
            Ok(NlsatResult::Sat(model)) => Self::from_smt(Ok(Outcome::Sat(model))),
            Ok(NlsatResult::Unsat(conflicts)) => Ok(Self {
                outcome: Outcome::Unsat,
                conflicts: conflicts.into_iter().map(NlsatConflict).collect(),
            }),
            Err(reason) => Self::from_smt(Err(reason)),
        }
    }
}

#[pymethods]
impl SmtResult {
    #[getter]
    fn status(&self) -> &'static str {
        match &self.outcome {
            Outcome::Sat(_) => "sat",
            Outcome::Unsat => "unsat",
            Outcome::Unknown(_) => "unknown",
        }
    }

    #[getter]
    fn is_sat(&self) -> bool {
        self.outcome.is_sat()
    }

    #[getter]
    fn is_unsat(&self) -> bool {
        self.outcome.is_unsat()
    }

    #[getter]
    fn is_unknown(&self) -> bool {
        self.outcome.is_unknown()
    }

    #[getter]
    fn model(&self) -> Option<SmtModel> {
        self.outcome.model().cloned().map(SmtModel)
    }

    #[getter]
    fn reason(&self) -> Option<String> {
        match &self.outcome {
            Outcome::Unknown(reason) => Some(reason.to_string()),
            _ => None,
        }
    }

    /// Learned theory clauses, populated only for NlsatSolver UNSAT results.
    #[getter]
    fn conflicts(&self, py: Python<'_>) -> Vec<NlsatConflict> {
        py.detach(|| self.conflicts.clone())
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let mut rows = vec![("Status", self.status().to_owned())];
            if let Some(reason) = self.reason() {
                rows.push(("Reason", reason));
            }
            if !self.conflicts.is_empty() {
                rows.push(("Learned theory clauses", self.conflicts.len().to_string()));
            }
            let mut output = html::card("SmtResult", "Exact SMT decision", &rows);
            if let Outcome::Sat(model) = &self.outcome {
                output.push_str(&model_html(model));
            }
            output
        })
    }
}

/// Exact real and propositional assignments to an SMT witness or counterexample.
#[pyclass(frozen, module = "symrs.verify")]
pub(super) struct SmtModel(pub(super) Model);

#[pymethods]
impl SmtModel {
    fn real(&self, variable: Variable) -> Option<AlgebraicWitness> {
        self.0.real(&variable.0).cloned().map(AlgebraicWitness)
    }

    fn proposition(&self, name: &str) -> Option<bool> {
        self.0.proposition(name)
    }

    fn satisfies(&self, py: Python<'_>, formula: &Bound<'_, PyAny>) -> PyResult<bool> {
        let formula = SmtFormula::resolve(py, formula)?;
        let formula = formula.as_formula();
        py.detach(|| {
            self.0
                .satisfies(formula, SmtLimits::default())
                .map_err(symrs_error)
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| model_html(&self.0))
    }
}

/// An exact real root, certified by a defining polynomial and rational isolating interval.
#[pyclass(frozen, module = "symrs.verify")]
struct AlgebraicWitness(RealAlgebraic);

#[pymethods]
impl AlgebraicWitness {
    #[getter]
    fn polynomial(&self) -> PyExpr {
        PyExpr::from_expr(self.0.defining_polynomial().to_expr())
    }

    #[getter]
    fn isolating_interval(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let interval = self.0.isolating_interval();
        Ok((
            crate::coerce::fraction(py, interval.lower())?,
            crate::coerce::fraction(py, interval.upper())?,
        ))
    }

    fn verify_certificate(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.0.verify_certificate().map_err(symrs_error))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&witness_latex(&self.0))
    }

    fn __repr__(&self) -> String {
        self.0.to_root_of().to_string()
    }
}

pub(crate) fn coerce_smt_formula(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Formula> {
    Ok(SmtFormula::resolve(py, value)?.into_formula())
}

// Keep native formulas borrowed until construction has passed its size check.
pub(super) enum ResolvedFormula {
    Native(Py<SmtFormula>),
    Converted(Formula),
}

impl ResolvedFormula {
    fn many(py: Python<'_>, formulas: &Bound<'_, PyAny>) -> PyResult<Vec<Self>> {
        formulas
            .try_iter()?
            .map(|formula| {
                symrs::check_cancelled().map_err(symrs_error)?;
                SmtFormula::resolve(py, &formula?)
            })
            .collect()
    }

    pub(super) fn as_formula(&self) -> &Formula {
        match self {
            Self::Native(formula) => &formula.get().0,
            Self::Converted(formula) => formula,
        }
    }

    fn into_formula(self) -> Formula {
        match self {
            Self::Native(formula) => formula.get().0.clone(),
            Self::Converted(formula) => formula,
        }
    }
}

fn into_formulas(formulas: Vec<ResolvedFormula>) -> Vec<Formula> {
    formulas
        .into_iter()
        .map(ResolvedFormula::into_formula)
        .collect()
}

fn convert_real_formula(py: Python<'_>, formula: &PyRealFormula) -> PyResult<Formula> {
    py.detach(|| formula.to_smt_formula()).map_err(symrs_error)
}

fn solve_formula(
    py: Python<'_>,
    formula: &Formula,
    max_theory_checks: usize,
) -> PyResult<SmtResult> {
    py.detach(|| SmtResult::from_smt(formula.solve_with_limits(solver_limits(max_theory_checks))))
}

fn solver_limits(max_theory_checks: usize) -> SmtLimits {
    SmtLimits::default().with_max_theory_checks(max_theory_checks)
}

pub(in crate::domains::cs) fn relation_operator(relation: &str) -> PyResult<RelationOp> {
    match relation {
        "==" => Ok(RelationOp::Eq),
        "!=" => Ok(RelationOp::Ne),
        "<" => Ok(RelationOp::Lt),
        "<=" => Ok(RelationOp::Le),
        ">" => Ok(RelationOp::Gt),
        ">=" => Ok(RelationOp::Ge),
        _ => Err(PyValueError::new_err(
            "relation must be ==, !=, <, <=, >, or >=",
        )),
    }
}

pub(super) fn formula_latex(formula: &Formula) -> String {
    let mut output = String::new();
    write_formula_latex(&mut output, formula, false);
    output
}

fn write_formula_latex(output: &mut String, formula: &Formula, nested: bool) {
    use std::fmt::Write;

    let grouped = nested
        && matches!(
            formula,
            Formula::And(_) | Formula::Or(_) | Formula::Implies(..) | Formula::Iff(..)
        );
    if grouped {
        output.push_str(r"\left(");
    }

    match formula {
        Formula::True => output.push_str(r"\top"),
        Formula::False => output.push_str(r"\bot"),
        Formula::Prop(name) => write!(output, r"\text{{{}}}", escape_latex_text(name)).unwrap(),
        Formula::Atom(polynomial, relation) => {
            let op = match relation {
                RelationOp::Eq => "=",
                RelationOp::Ne => r"\ne",
                RelationOp::Lt => "<",
                RelationOp::Le => r"\leq",
                RelationOp::Gt => ">",
                RelationOp::Ge => r"\geq",
            };
            write!(output, "{} {op} 0", latex(&polynomial.to_expr())).unwrap();
        }
        Formula::Not(child) => {
            output.push_str(r"\neg ");
            if matches!(child.as_ref(), Formula::Atom(..)) {
                output.push_str(r"\left(");
                write_formula_latex(output, child, false);
                output.push_str(r"\right)");
            } else {
                write_formula_latex(output, child, true);
            }
        }
        Formula::And(children) | Formula::Or(children) => {
            let (op, identity) = if matches!(formula, Formula::And(_)) {
                (r" \land ", r"\top")
            } else {
                (r" \lor ", r"\bot")
            };
            if let Some((first, rest)) = children.split_first() {
                write_formula_latex(output, first, true);
                for child in rest {
                    output.push_str(op);
                    write_formula_latex(output, child, true);
                }
            } else {
                output.push_str(identity);
            }
        }
        Formula::Implies(left, right) | Formula::Iff(left, right) => {
            write_formula_latex(output, left, true);
            output.push_str(if matches!(formula, Formula::Implies(..)) {
                r" \implies "
            } else {
                r" \iff "
            });
            write_formula_latex(output, right, true);
        }
    }

    if grouped {
        output.push_str(r"\right)");
    }
}

pub(super) fn model_html(model: &Model) -> String {
    const PREVIEW_ROWS: usize = 16;
    let reals = model.real_assignments();
    let propositions = model.proposition_assignments();
    let total = reals.len() + propositions.len();
    if total == 0 {
        return html::card("SmtModel", "No variable assignments", &[]);
    }
    let rows: Vec<_> = reals
        .map(|(variable, value)| {
            vec![
                variable.name().to_owned(),
                "Real".to_owned(),
                inline_math(&witness_latex(value)),
            ]
        })
        .chain(propositions.map(|(variable, value)| {
            vec![
                variable.to_owned(),
                "Proposition".to_owned(),
                value.to_string(),
            ]
        }))
        .take(PREVIEW_ROWS)
        .collect();
    let card = html::card(
        "SmtModel",
        "Exact witness assignments",
        &[("Assignments", total.to_string())],
    );
    let table = html::table(&["Variable", "Sort", "Value"], &rows);
    let label = format!("Witness assignments (showing {} of {total})", rows.len());
    format!("{card}{}", html::details(&label, &table))
}

fn witness_latex(value: &RealAlgebraic) -> String {
    let interval = value.isolating_interval();
    format!(
        r"\operatorname{{RootOf}}\left({},\left({}, {}\right)\right)",
        latex(&value.defining_polynomial().to_expr()),
        rational_latex(interval.lower()),
        rational_latex(interval.upper()),
    )
}

fn check_formula_forest<'a>(formulas: impl IntoIterator<Item = &'a Formula>) -> PyResult<()> {
    let mut nodes = 1;
    for formula in formulas {
        check_formula_budget(formula, &mut nodes)?;
    }
    Ok(())
}

fn check_formula_budget(formula: &Formula, nodes: &mut usize) -> PyResult<()> {
    // Guard Python tree-copying constructors against exponential `f & f` OOMs;
    // solver limits (`SmtLimits::default()`) remain unbounded.
    const MAX_CONSTRUCTED_FORMULA_NODES: usize = 1_000_000;
    let max_nodes = SmtLimits::default()
        .max_formula_nodes()
        .min(MAX_CONSTRUCTED_FORMULA_NODES);
    let mut pending = vec![formula];
    while let Some(formula) = pending.pop() {
        symrs::check_cancelled().map_err(symrs_error)?;
        if *nodes >= max_nodes {
            return Err(PyValueError::new_err(
                "constructed formula exceeds its node budget",
            ));
        }
        *nodes += 1;
        match formula {
            Formula::And(children) | Formula::Or(children) => {
                if children.len().saturating_add(pending.len()) > max_nodes - *nodes {
                    return Err(PyValueError::new_err(
                        "constructed formula exceeds its node budget",
                    ));
                }
                pending.extend(children.iter());
            }
            Formula::Not(child) => pending.push(child),
            Formula::Implies(left, right) | Formula::Iff(left, right) => {
                pending.push(left);
                pending.push(right);
            }
            Formula::True | Formula::False | Formula::Prop(_) | Formula::Atom(..) => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_formulas_reach_the_native_budget_and_honor_explicit_overrides() {
        let formula = Formula::And(vec![Formula::True; 4096]);
        check_formula_forest([&formula]).unwrap();
        let limits = PySmtLimits::resolve(None, Some(0), None, None);
        assert_eq!(limits.max_theory_checks(), 0);
        let limits = PySmtLimits::resolve(None, Some(usize::MAX), None, None);
        assert_eq!(limits.max_theory_checks(), usize::MAX);
        let mut nodes = limits.max_formula_nodes();
        assert!(check_formula_budget(&Formula::True, &mut nodes).is_err());
    }

    #[test]
    fn interruption_is_not_an_unknown_decision() {
        let token = symrs::CancellationToken::new();
        token.cancel();
        symrs::with_cancellation(&token, || {
            assert!(check_formula_forest([&Formula::True]).is_err());
            assert!(
                SmtResult::from_smt(Formula::True.solve_with_limits(SmtLimits::default())).is_err()
            );
        });
        assert!(
            SmtResult::from_smt(Err(SmtUnknown::TheoryChecks))
                .unwrap()
                .is_unknown()
        );
    }
}
