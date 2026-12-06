//! Acyclic directed mixed graphs and exact evaluation of identified estimands.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use symrs_ml::causal::{
    self, Admg, Estimand, Hedge, IdentificationError, Kernel, ObservationalLaw,
};

use crate::coerce::{fraction, rational};
use crate::display::svg::{Arrow, directed_graph_svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAdmg>()?;
    module.add_class::<PyHedge>()?;
    module.add_class::<PyObservationalLaw>()?;
    module.add_class::<PyEstimand>()?;
    module.add_class::<PyKernel>()?;
    module.add_function(wrap_pyfunction!(identify, module)?)
}

/// An acyclic directed mixed graph, with optional bidirected edges.
#[pyclass(eq, frozen, name = "Admg", module = "symrs.ml.causal")]
#[derive(PartialEq)]
struct PyAdmg(Admg);

#[pymethods]
impl PyAdmg {
    #[new]
    #[pyo3(signature = (vertices, directed=Vec::new(), bidirected=Vec::new()))]
    fn new(
        py: Python<'_>,
        vertices: Vec<String>,
        directed: Vec<(String, String)>,
        bidirected: Vec<(String, String)>,
    ) -> PyResult<Self> {
        py.detach(|| {
            Admg::new(
                &labels(&vertices),
                &edge_refs(&directed),
                &edge_refs(&bidirected),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn vertices(&self) -> Vec<String> {
        self.0.vertices().map(str::to_owned).collect()
    }

    #[getter]
    fn directed_edges(&self) -> Vec<(String, String)> {
        self.0.directed_edges().map(owned_edge).collect()
    }

    #[getter]
    fn bidirected_edges(&self) -> Vec<(String, String)> {
        self.0.bidirected_edges().map(owned_edge).collect()
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let ids: BTreeMap<_, _> = self
                .0
                .vertices()
                .enumerate()
                .map(|(i, label)| (label, i))
                .collect();
            let edges: Vec<_> = self
                .0
                .directed_edges()
                .map(|(from, to)| (from, to, Arrow::Directed))
                .chain(
                    self.0
                        .bidirected_edges()
                        .map(|(from, to)| (from, to, Arrow::Bidirected)),
                )
                .map(|(from, to, arrow)| (ids[from], ids[to], String::new(), arrow))
                .collect();
            directed_graph_svg("ADMG", &self.vertices(), &edges, &[])
        })
    }

    /// Tests d-separation among disjoint vertex sets in a DAG.
    #[pyo3(signature = (x, y, given=Vec::new()))]
    fn d_separated(
        &self,
        py: Python<'_>,
        x: Vec<String>,
        y: Vec<String>,
        given: Vec<String>,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.0
                .d_separated(&labels(&x), &labels(&y), &labels(&given))
        })
        .map_err(symrs_error)
    }

    /// Tests m-separation among disjoint vertex sets in a mixed graph.
    #[pyo3(signature = (x, y, given=Vec::new()))]
    fn m_separated(
        &self,
        py: Python<'_>,
        x: Vec<String>,
        y: Vec<String>,
        given: Vec<String>,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.0
                .m_separated(&labels(&x), &labels(&y), &labels(&given))
        })
        .map_err(symrs_error)
    }
}

/// Identifies a joint or conditional interventional query, or returns a hedge.
#[pyfunction(signature = (graph, outcomes, interventions, *, given = Vec::new()))]
fn identify<'py>(
    py: Python<'py>,
    graph: &PyAdmg,
    outcomes: Vec<String>,
    interventions: Vec<String>,
    given: Vec<String>,
) -> PyResult<Bound<'py, PyAny>> {
    match py.detach(|| {
        causal::identify_conditional(
            &graph.0,
            &labels(&outcomes),
            &labels(&interventions),
            &labels(&given),
        )
    }) {
        Ok(estimand) => Ok(Bound::new(py, PyEstimand(estimand))?.into_any()),
        Err(IdentificationError::NotIdentified(hedge)) => {
            Ok(Bound::new(py, PyHedge(*hedge))?.into_any())
        }
        Err(error) => Err(symrs_error(error)),
    }
}

/// Nested, equally rooted C-forests certifying non-identification.
#[pyclass(eq, frozen, name = "Hedge", module = "symrs.ml.causal")]
#[derive(PartialEq)]
struct PyHedge(Hedge);

#[pymethods]
impl PyHedge {
    #[getter]
    fn larger(&self) -> PyAdmg {
        PyAdmg(self.0.larger().clone())
    }

    #[getter]
    fn smaller(&self) -> PyAdmg {
        PyAdmg(self.0.smaller().clone())
    }

    #[getter]
    fn roots(&self) -> Vec<String> {
        self.0.roots().to_vec()
    }
}

/// An exact joint observational table with strictly positive, normalized masses.
#[pyclass(frozen, name = "ObservationalLaw", module = "symrs.ml.causal")]
struct PyObservationalLaw(ObservationalLaw);

#[pymethods]
impl PyObservationalLaw {
    /// The last listed axis varies fastest.
    #[new]
    fn new(
        py: Python<'_>,
        axes: Vec<(String, usize)>,
        masses: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let masses = masses.iter().map(rational).collect::<PyResult<_>>()?;
        py.detach(|| ObservationalLaw::new(&named_states(&axes), masses))
            .map(Self)
            .map_err(symrs_error)
    }
}

/// An observational estimand for a joint or conditional interventional query.
#[pyclass(eq, frozen, name = "Estimand", module = "symrs.ml.causal")]
#[derive(PartialEq)]
struct PyEstimand(Estimand);

#[pymethods]
impl PyEstimand {
    #[getter]
    fn outcomes(&self) -> Vec<String> {
        self.0.outcomes().to_vec()
    }

    #[getter]
    fn interventions(&self) -> Vec<String> {
        self.0.interventions().to_vec()
    }

    #[getter]
    fn given(&self) -> Vec<String> {
        self.0.given().to_vec()
    }

    #[getter]
    fn kernel(&self) -> PyKernel {
        PyKernel(self.0.kernel().clone())
    }

    /// Evaluates one zero-based state per outcome, intervention, and conditioning variable.
    fn evaluate(
        &self,
        py: Python<'_>,
        law: &PyObservationalLaw,
        states: Vec<(String, usize)>,
    ) -> PyResult<Py<PyAny>> {
        let result = py
            .detach(|| self.0.evaluate(&law.0, &named_states(&states)))
            .map_err(symrs_error)?;
        fraction(py, &result)
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }
}

/// A marginal, sum, product or ratio in the observational law.
#[pyclass(eq, frozen, name = "Kernel", module = "symrs.ml.causal")]
#[derive(PartialEq)]
struct PyKernel(Kernel);

#[pymethods]
impl PyKernel {
    /// Variables retained by a marginal, or bound by a sum.
    #[getter]
    fn variables(&self) -> Option<Vec<String>> {
        match &self.0 {
            Kernel::Marginal(variables) | Kernel::Sum { variables, .. } => Some(variables.clone()),
            _ => None,
        }
    }

    #[getter]
    fn integrand(&self) -> Option<Self> {
        match &self.0 {
            Kernel::Sum { integrand, .. } => Some(Self(integrand.as_ref().clone())),
            _ => None,
        }
    }

    #[getter]
    fn factors(&self) -> Option<Vec<Self>> {
        match &self.0 {
            Kernel::Product(factors) => Some(
                factors
                    .iter()
                    .map(|factor| Self(factor.as_ref().clone()))
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Numerator and denominator of a ratio.
    #[getter]
    fn ratio(&self) -> Option<(Self, Self)> {
        match &self.0 {
            Kernel::Ratio {
                numerator,
                denominator,
            } => Some((
                Self(numerator.as_ref().clone()),
                Self(denominator.as_ref().clone()),
            )),
            _ => None,
        }
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }
}

fn labels(labels: &[String]) -> Vec<&str> {
    labels.iter().map(String::as_str).collect()
}

fn edge_refs(edges: &[(String, String)]) -> Vec<(&str, &str)> {
    edges
        .iter()
        .map(|(from, to)| (from.as_str(), to.as_str()))
        .collect()
}

fn owned_edge((from, to): (&str, &str)) -> (String, String) {
    (from.to_owned(), to.to_owned())
}

fn named_states(states: &[(String, usize)]) -> Vec<(&str, usize)> {
    states
        .iter()
        .map(|(name, state)| (name.as_str(), *state))
        .collect()
}
