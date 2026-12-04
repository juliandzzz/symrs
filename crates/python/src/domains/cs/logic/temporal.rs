//! Temporal formulas and model checking over finite transition systems.

mod formula;

use std::collections::BTreeSet;

use pyo3::prelude::*;
use symrs_logic::temporal;

use self::formula::{CtlFormula, LtlFormula, MuFormula};

use crate::display::{html, svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<KripkeStructure>()?;
    formula::register(module)?;
    module.add_class::<Lasso>()?;
    module.add_class::<CtlResult>()?;
    module.add_class::<BuchiAutomaton>()?;
    module.add_function(wrap_pyfunction!(check_ctl, module)?)?;
    module.add_function(wrap_pyfunction!(check_ltl, module)?)?;
    module.add_function(wrap_pyfunction!(eval_mu_calculus, module)?)?;
    Ok(())
}

type CtlDiagnostic = (usize, Vec<usize>, Option<Lasso>);

#[pyclass(frozen, module = "symrs.logic.temporal")]
struct KripkeStructure(temporal::KripkeStructure);

#[pymethods]
impl KripkeStructure {
    #[new]
    fn new(
        py: Python<'_>,
        propositions: Vec<Vec<String>>,
        initial: Vec<usize>,
        edges: Vec<(usize, usize)>,
    ) -> PyResult<Self> {
        py.detach(|| {
            temporal::KripkeStructure::from_edges(
                propositions
                    .into_iter()
                    .map(|names| names.into_iter().collect())
                    .collect(),
                initial.into_iter().collect(),
                edges,
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }
    #[getter]
    fn initial_states(&self) -> Vec<usize> {
        self.0.initial_states().iter().copied().collect()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Kripke structure",
            "Finite total transition system",
            &[
                ("States", self.0.len().to_string()),
                ("Transitions", self.0.transitions().len().to_string()),
            ],
        )
    }
    fn _repr_svg_(&self) -> Option<String> {
        let n = self.0.len();
        if n > 24 {
            return None;
        }
        let nodes = (0..n)
            .map(|state| {
                let labels = self
                    .0
                    .propositions(state)
                    .expect("state is in bounds")
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ");
                if labels.is_empty() {
                    state.to_string()
                } else {
                    format!("{state}: {labels}")
                }
            })
            .collect::<Vec<_>>();
        let edges = self
            .0
            .transitions()
            .iter()
            .map(|edge| {
                (
                    edge.from,
                    edge.to,
                    edge.label.clone().unwrap_or_default(),
                    svg::Arrow::Directed,
                )
            })
            .collect::<Vec<_>>();
        Some(svg::directed_graph_svg(
            "Kripke structure",
            &nodes,
            &edges,
            &self.initial_states(),
        ))
    }
}

#[pyclass(frozen, module = "symrs.logic.temporal")]
struct Lasso(temporal::Lasso);

#[pymethods]
impl Lasso {
    #[getter]
    fn prefix(&self) -> Vec<usize> {
        self.0.prefix.clone()
    }
    #[getter]
    fn cycle(&self) -> Vec<usize> {
        self.0.cycle.clone()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Counterexample lasso",
            "An infinite path that repeats its cycle",
            &[
                ("Prefix", format!("{:?}", self.0.prefix)),
                ("Cycle", format!("{:?}", self.0.cycle)),
            ],
        )
    }
}

#[pyclass(frozen, module = "symrs.logic.temporal")]
struct CtlResult(temporal::CtlResult);

#[pymethods]
impl CtlResult {
    #[getter]
    fn satisfying(&self) -> Vec<usize> {
        self.0.satisfying.iter().copied().collect()
    }
    #[getter]
    fn counterexamples(&self) -> Vec<CtlDiagnostic> {
        self.0
            .counterexamples
            .iter()
            .map(|d| (d.initial, d.trace.clone(), d.lasso.clone().map(Lasso)))
            .collect()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "CTL model check",
            "Satisfaction across the state space",
            &[
                ("Satisfying states", format!("{:?}", self.0.satisfying)),
                (
                    "Failing initial states",
                    self.0.counterexamples.len().to_string(),
                ),
            ],
        )
    }
}

#[pyclass(frozen, module = "symrs.logic.temporal")]
struct BuchiAutomaton(temporal::BuchiAutomaton);

#[pymethods]
impl BuchiAutomaton {
    #[staticmethod]
    fn from_ltl(py: Python<'_>, formula: &LtlFormula) -> PyResult<Self> {
        py.detach(|| temporal::BuchiAutomaton::from_ltl(&formula.0, temporal::LtlLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn initial_states(&self) -> Vec<usize> {
        self.0.initial_states().iter().copied().collect()
    }
    #[getter]
    fn accepting_sets(&self) -> Vec<Vec<usize>> {
        self.0
            .accepting_sets()
            .iter()
            .map(|states| states.iter().copied().collect())
            .collect()
    }
    fn successors(&self, state: usize) -> Option<Vec<usize>> {
        self.0
            .successors(state)
            .map(|states| states.iter().copied().collect())
    }
    fn matches(&self, state: usize, propositions: Vec<String>) -> bool {
        self.0.matches(state, &propositions.into_iter().collect())
    }
    fn _repr_svg_(&self) -> Option<String> {
        let states = (0..=24)
            .map_while(|id| self.0.successors(id))
            .collect::<Vec<_>>();
        if states.len() > 24 {
            return None;
        }
        let nodes = (0..states.len())
            .map(|id| id.to_string())
            .collect::<Vec<_>>();
        let edges = states
            .iter()
            .enumerate()
            .flat_map(|(id, targets)| {
                targets
                    .iter()
                    .map(move |&next| (id, next, String::new(), svg::Arrow::Directed))
            })
            .collect::<Vec<_>>();
        let accepting = self
            .0
            .accepting_sets()
            .iter()
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        Some(svg::directed_graph_svg(
            "Generalized Büchi automaton",
            &nodes,
            &edges,
            &accepting,
        ))
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Generalized Büchi automaton",
            "Each acceptance set must recur infinitely often",
            &[
                ("Initial states", format!("{:?}", self.0.initial_states())),
                ("Acceptance sets", self.0.accepting_sets().len().to_string()),
            ],
        )
    }
}

#[pyfunction]
fn check_ltl(
    py: Python<'_>,
    model: &KripkeStructure,
    formula: &LtlFormula,
) -> PyResult<Option<Lasso>> {
    py.detach(|| temporal::check_ltl(&model.0, &formula.0, temporal::LtlLimits::default()))
        .map(|result| result.map(Lasso))
        .map_err(symrs_error)
}

#[pyfunction]
fn eval_mu_calculus(
    py: Python<'_>,
    model: &KripkeStructure,
    formula: &MuFormula,
) -> PyResult<Vec<usize>> {
    py.detach(|| temporal::eval_mu_calculus(&model.0, &formula.0))
        .map(|set| set.into_iter().collect())
        .map_err(symrs_error)
}

#[pyfunction]
fn check_ctl(py: Python<'_>, model: &KripkeStructure, formula: &CtlFormula) -> CtlResult {
    CtlResult(py.detach(|| temporal::check_ctl(&model.0, &formula.0)))
}
