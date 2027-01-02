//! First-order terms, normal forms, and bounded proof and model search.

use std::collections::BTreeSet;

use pyo3::prelude::*;
use symrs_logic::fol;

use crate::core::latex::{escape_latex_text, inline_math};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<FolTerm>()?;
    module.add_class::<FolFormula>()?;
    module.add_class::<FolClause>()?;
    module.add_class::<FolProof>()?;
    module.add_class::<FiniteModel>()?;
    module.add_function(wrap_pyfunction!(prove_by_resolution, module)?)?;
    module.add_function(wrap_pyfunction!(prove_by_tableau, module)?)?;
    module.add_function(wrap_pyfunction!(herbrand_universe, module)?)?;
    module.add_function(wrap_pyfunction!(herbrand_expansion, module)?)?;
    module.add_function(wrap_pyfunction!(paramodulate, module)?)?;
    module.add_function(wrap_pyfunction!(find_finite_model, module)?)?;
    Ok(())
}

#[pyclass(frozen, module = "symrs.logic.fol")]
struct FolTerm(fol::FolTerm);

#[pymethods]
impl FolTerm {
    #[staticmethod]
    fn variable(name: String) -> Self {
        Self(fol::FolTerm::Var(name))
    }
    #[staticmethod]
    fn constant(name: String) -> Self {
        Self(fol::FolTerm::constant(name))
    }
    #[staticmethod]
    fn function(name: String, arguments: Vec<PyRef<'_, Self>>) -> Self {
        Self(fol::FolTerm::Func(
            name,
            arguments.iter().map(|arg| arg.0.clone()).collect(),
        ))
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&term_latex(&self.0))
    }
}

#[pyclass(frozen, module = "symrs.logic.fol")]
struct FolFormula(fol::FolFormula);

#[pymethods]
impl FolFormula {
    #[staticmethod]
    fn predicate(name: String, arguments: Vec<PyRef<'_, FolTerm>>) -> Self {
        Self(fol::FolFormula::Pred(
            name,
            arguments.iter().map(|arg| arg.0.clone()).collect(),
        ))
    }
    #[staticmethod]
    fn equality(left: &FolTerm, right: &FolTerm) -> Self {
        Self(fol::FolFormula::Eq(left.0.clone(), right.0.clone()))
    }
    #[staticmethod]
    fn negate(child: &Self) -> Self {
        Self(fol::FolFormula::Not(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn conjunction(left: &Self, right: &Self) -> Self {
        Self(fol::FolFormula::And(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn disjunction(left: &Self, right: &Self) -> Self {
        Self(fol::FolFormula::Or(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn implies(left: &Self, right: &Self) -> Self {
        Self(fol::FolFormula::Implies(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn iff(left: &Self, right: &Self) -> Self {
        Self(fol::FolFormula::Iff(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn forall(name: String, body: &Self) -> Self {
        Self(fol::FolFormula::ForAll(name, Box::new(body.0.clone())))
    }
    #[staticmethod]
    fn exists(name: String, body: &Self) -> Self {
        Self(fol::FolFormula::Exists(name, Box::new(body.0.clone())))
    }
    fn to_pnf(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.to_pnf()).map(Self).map_err(symrs_error)
    }
    fn to_nnf(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.to_nnf()).map(Self).map_err(symrs_error)
    }
    fn skolemize(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.skolemize())
            .map(Self)
            .map_err(symrs_error)
    }
    fn free_variables(&self) -> BTreeSet<String> {
        self.0.free_variables()
    }
    #[pyo3(signature = (*, max_work=20_000))]
    fn clauses(&self, py: Python<'_>, max_work: usize) -> PyResult<Vec<FolClause>> {
        py.detach(|| fol::clausal_form(&self.0, max_work))
            .map(|clauses| clauses.into_iter().map(FolClause).collect())
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&formula_latex(&self.0))
    }
}

#[pyclass(frozen, module = "symrs.logic.fol")]
struct FolClause(fol::FolClause);

#[pymethods]
impl FolClause {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&clause_latex(&self.0))
    }
}

#[pyclass(frozen, module = "symrs.logic.fol")]
struct FolProof {
    status: &'static str,
    steps: Vec<(String, String)>,
}

#[pymethods]
impl FolProof {
    #[getter]
    fn status(&self) -> &'static str {
        self.status
    }
    #[getter]
    fn steps(&self) -> Vec<(String, String)> {
        self.steps.clone()
    }
    fn _repr_html_(&self) -> String {
        let rows = self
            .steps
            .iter()
            .take(128)
            .map(|(rule, statement)| vec![rule.clone(), statement.clone()])
            .collect::<Vec<_>>();
        let header = html::card(
            "First-order proof search",
            self.status,
            &[("Steps", self.steps.len().to_string())],
        );
        format!("{header}{}", html::table(&["Rule", "Statement"], &rows))
    }
}
#[pyclass(frozen, module = "symrs.logic.fol")]
struct FiniteModel(fol::FiniteModel);

#[pymethods]
impl FiniteModel {
    #[getter]
    fn domain_size(&self) -> usize {
        self.0.domain_size()
    }
    fn satisfies(&self, py: Python<'_>, formula: &FolFormula) -> PyResult<bool> {
        py.detach(|| self.0.satisfies(&formula.0))
            .map_err(symrs_error)
    }
    fn function_value(&self, name: &str, arguments: Vec<usize>) -> Option<usize> {
        self.0.function_value(name, &arguments)
    }
    fn predicate_value(&self, name: &str, arguments: Vec<usize>) -> Option<bool> {
        self.0.predicate_value(name, &arguments)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Finite first-order model",
            "Witness interpretation",
            &[("Domain size", self.0.domain_size().to_string())],
        )
    }
}

#[pyfunction]
fn prove_by_resolution(
    py: Python<'_>,
    premises: Vec<PyRef<'_, FolFormula>>,
    goal: &FolFormula,
) -> PyResult<FolProof> {
    let premises = premises.iter().map(|p| p.0.clone()).collect::<Vec<_>>();
    let proof = py
        .detach(|| fol::prove_by_resolution(&premises, &goal.0, fol::ResolutionLimits::default()))
        .map_err(symrs_error)?;
    let (status, steps) = match proof {
        fol::ResolutionProof::Refuted(steps) => ("refuted", steps),
        fol::ResolutionProof::Saturated(steps) => ("saturated", steps),
    };
    Ok(FolProof {
        status,
        steps: steps
            .iter()
            .map(|s| (format!("{:?}", s.rule), clause_latex(&s.clause)))
            .collect(),
    })
}

#[pyfunction]
fn prove_by_tableau(
    py: Python<'_>,
    premises: Vec<PyRef<'_, FolFormula>>,
    goal: &FolFormula,
) -> PyResult<FolProof> {
    let premises = premises.iter().map(|p| p.0.clone()).collect::<Vec<_>>();
    let proof = py
        .detach(|| fol::prove_by_tableau(&premises, &goal.0, fol::TableauLimits::default()))
        .map_err(symrs_error)?;
    let (status, steps) = match proof {
        fol::TableauProof::Closed(steps) => ("closed", steps),
        fol::TableauProof::Open { steps, .. } => ("open", steps),
    };
    Ok(FolProof {
        status,
        steps: steps
            .iter()
            .map(|s| {
                (
                    format!("{}: {:?}", s.branch, s.rule),
                    formula_latex(&s.formula),
                )
            })
            .collect(),
    })
}

#[pyfunction(signature = (clauses, *, max_depth=4))]
fn herbrand_universe(
    py: Python<'_>,
    clauses: Vec<PyRef<'_, FolClause>>,
    max_depth: usize,
) -> PyResult<Vec<FolTerm>> {
    let clauses = clauses.iter().map(|c| c.0.clone()).collect::<Vec<_>>();
    let limits = fol::HerbrandLimits::default().with_max_depth(max_depth);
    py.detach(|| fol::herbrand_universe(&clauses, limits))
        .map(|result| result.into_iter().map(FolTerm).collect())
        .map_err(symrs_error)
}

#[pyfunction(signature = (clauses, *, max_depth=4))]
fn herbrand_expansion(
    py: Python<'_>,
    clauses: Vec<PyRef<'_, FolClause>>,
    max_depth: usize,
) -> PyResult<Vec<FolClause>> {
    let clauses = clauses.iter().map(|c| c.0.clone()).collect::<Vec<_>>();
    let limits = fol::HerbrandLimits::default().with_max_depth(max_depth);
    py.detach(|| fol::herbrand_expansion(&clauses, limits))
        .map(|result| result.into_iter().map(FolClause).collect())
        .map_err(symrs_error)
}

#[pyfunction]
fn paramodulate(
    py: Python<'_>,
    source: &FolClause,
    target: &FolClause,
) -> PyResult<Vec<FolClause>> {
    py.detach(|| fol::paramodulate(&source.0, &target.0, &symrs_logic::LogicLimits::default()))
        .map(|result| result.into_iter().map(FolClause).collect())
        .map_err(symrs_error)
}

#[pyfunction(signature = (formula, *, max_domain_size=3))]
fn find_finite_model(
    py: Python<'_>,
    formula: &FolFormula,
    max_domain_size: usize,
) -> PyResult<Option<FiniteModel>> {
    let limits = fol::ModelLimits::default().with_max_domain_size(max_domain_size);
    py.detach(|| fol::find_finite_model(&formula.0, limits))
        .map(|model| model.map(FiniteModel))
        .map_err(symrs_error)
}

fn application_latex(name: &str, arguments: &[fol::FolTerm]) -> String {
    let name = escape_latex_text(name);
    if arguments.is_empty() {
        return format!(r"\mathrm{{{name}}}");
    }
    let args = arguments
        .iter()
        .map(term_latex)
        .collect::<Vec<_>>()
        .join(", ");
    format!(r"\mathrm{{{name}}}\left({args}\right)")
}

fn term_latex(term: &fol::FolTerm) -> String {
    match term {
        fol::FolTerm::Var(name) => escape_latex_text(name),
        fol::FolTerm::Func(name, args) => application_latex(name, args),
    }
}

fn formula_latex(formula: &fol::FolFormula) -> String {
    use fol::FolFormula as F;
    let binary = |lhs: &F, op: &str, rhs: &F| {
        format!(
            r"\left({} {op} {}\right)",
            formula_latex(lhs),
            formula_latex(rhs)
        )
    };
    match formula {
        F::Pred(name, args) => application_latex(name, args),
        F::Eq(left, right) => format!("{} = {}", term_latex(left), term_latex(right)),
        F::Not(f) => format!(r"\neg\left({}\right)", formula_latex(f)),
        F::And(a, b) => binary(a, r"\land", b),
        F::Or(a, b) => binary(a, r"\lor", b),
        F::Implies(a, b) => binary(a, r"\to", b),
        F::Iff(a, b) => binary(a, r"\leftrightarrow", b),
        F::ForAll(name, body) | F::Exists(name, body) => {
            let quantifier = if matches!(formula, F::ForAll(..)) {
                r"\forall"
            } else {
                r"\exists"
            };
            format!(
                r"{quantifier} {}\,\left({}\right)",
                escape_latex_text(name),
                formula_latex(body)
            )
        }
    }
}

fn clause_latex(clause: &fol::FolClause) -> String {
    if clause.is_empty() {
        return r"\bot".to_owned();
    }
    clause
        .literals()
        .iter()
        .map(|literal| {
            let prefix = if literal.is_positive() { "" } else { r"\neg " };
            let atom = match literal.atom() {
                fol::FolAtom::Pred(name, args) => application_latex(name, args),
                fol::FolAtom::Eq(left, right) => {
                    format!("{} = {}", term_latex(left), term_latex(right))
                }
            };
            format!("{prefix}{atom}")
        })
        .collect::<Vec<_>>()
        .join(r" \lor ")
}
