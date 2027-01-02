//! Exact integer and propositional reasoning for verification conditions.

use pyo3::prelude::*;
use symrs::Symbol;
use symrs_verify::logic_bridge::{self as bridge, QuantifierKind};

use super::loops::Transition;
use super::smt::SmtFormula;
use crate::coerce::Variable;
use crate::display::html;
use crate::domains::cs::logic::{PyLogicLimits, PyPresburgerFormula};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PresburgerInductiveReport>()?;
    module.add_function(wrap_pyfunction!(decide_presburger_lia, module)?)?;
    module.add_function(wrap_pyfunction!(eliminate_presburger_lia, module)?)?;
    module.add_function(wrap_pyfunction!(check_integer_inductive, module)?)?;
    module.add_function(wrap_pyfunction!(craig_interpolant_smt, module)?)?;
    Ok(())
}

#[pyclass(frozen, module = "symrs.verify")]
struct PresburgerInductiveReport(bridge::PresburgerInductiveReport);

#[pymethods]
impl PresburgerInductiveReport {
    #[getter]
    fn initiation(&self) -> bool {
        self.0.initiation
    }

    #[getter]
    fn consecution(&self) -> bool {
        self.0.consecution
    }

    fn is_inductive(&self) -> bool {
        self.0.is_inductive()
    }

    fn _repr_html_(&self) -> String {
        let status = if self.is_inductive() {
            "inductive"
        } else {
            "not inductive"
        };
        let rows = [
            ("Initiation", self.initiation().to_string()),
            ("Consecution", self.consecution().to_string()),
        ];
        html::card("PresburgerInductiveReport", status, &rows)
    }
}

#[pyfunction(signature = (formula, quantified, *, limits=None))]
fn decide_presburger_lia(
    py: Python<'_>,
    formula: &Bound<'_, PyAny>,
    quantified: Vec<(String, Variable)>,
    limits: Option<&PyLogicLimits>,
) -> PyResult<bool> {
    let formula = SmtFormula::resolve(py, formula)?;
    let prefix = quantifier_prefix(quantified)?;
    let limits = PyLogicLimits::native(limits);
    py.detach(|| bridge::decide_presburger_formula(formula.as_formula(), &prefix, &limits))
        .map_err(symrs_error)
}

#[pyfunction(signature = (formula, quantified, *, limits=None))]
fn eliminate_presburger_lia(
    py: Python<'_>,
    formula: &Bound<'_, PyAny>,
    quantified: Vec<(String, Variable)>,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyPresburgerFormula> {
    let formula = SmtFormula::resolve(py, formula)?;
    let prefix = quantifier_prefix(quantified)?;
    let limits = PyLogicLimits::native(limits);
    py.detach(|| bridge::eliminate_presburger_quantifiers(formula.as_formula(), &prefix, &limits))
        .map(PyPresburgerFormula::from_native)
        .map_err(symrs_error)
}

#[pyfunction(signature = (transition, init, invariant, *, limits=None))]
fn check_integer_inductive(
    py: Python<'_>,
    transition: &Transition,
    init: &Bound<'_, PyAny>,
    invariant: &Bound<'_, PyAny>,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PresburgerInductiveReport> {
    let init = SmtFormula::resolve(py, init)?;
    let invariant = SmtFormula::resolve(py, invariant)?;
    let limits = PyLogicLimits::native(limits);
    py.detach(|| {
        bridge::check_integer_transition_inductive(
            transition.as_native(),
            init.as_formula(),
            invariant.as_formula(),
            &limits,
        )
    })
    .map(PresburgerInductiveReport)
    .map_err(symrs_error)
}

#[pyfunction(signature = (premise, conclusion, *, unsat_conjunction=false, limits=None))]
fn craig_interpolant_smt(
    py: Python<'_>,
    premise: &Bound<'_, PyAny>,
    conclusion: &Bound<'_, PyAny>,
    unsat_conjunction: bool,
    limits: Option<&PyLogicLimits>,
) -> PyResult<SmtFormula> {
    let premise = SmtFormula::resolve(py, premise)?;
    let conclusion = SmtFormula::resolve(py, conclusion)?;
    let limits = PyLogicLimits::native(limits);
    let interpolate = if unsat_conjunction {
        bridge::craig_interpolant_unsat_conjunction
    } else {
        bridge::craig_interpolant_formula
    };
    py.detach(|| interpolate(premise.as_formula(), conclusion.as_formula(), &limits))
        .map(SmtFormula)
        .map_err(symrs_error)
}

fn quantifier_prefix(prefix: Vec<(String, Variable)>) -> PyResult<Vec<(QuantifierKind, Symbol)>> {
    prefix
        .into_iter()
        .map(|(kind, variable)| {
            let kind = match kind.as_str() {
                "exists" => QuantifierKind::Exists,
                "forall" => QuantifierKind::ForAll,
                _ => {
                    return Err(symrs_error(format!(
                        "expected quantifier exists or forall, got {kind:?}"
                    )));
                }
            };
            Ok((kind, variable.0))
        })
        .collect()
}
