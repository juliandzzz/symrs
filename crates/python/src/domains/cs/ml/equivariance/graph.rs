//! Rational weighted graph filtering and oversmoothing certificates.

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_ml::equivariance::graph::{GraphError, WeightedGraph};

use super::{fractions, rationals};
use crate::coerce::{fraction, items, rational};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyWeightedGraph>()?;
    module.add_class::<PySmoothingEvaluation>()
}

/// An undirected loopless weighted graph with nonnegative rational edge weights.
#[pyclass(frozen, name = "WeightedGraph", module = "symrs.ml.equivariance")]
struct PyWeightedGraph(WeightedGraph);

#[pymethods]
impl PyWeightedGraph {
    /// Build a graph from zero-based (source, target, weight) triples.
    #[staticmethod]
    fn from_edges(py: Python<'_>, vertex_count: usize, edges: &Bound<'_, PyAny>) -> PyResult<Self> {
        let edges = items(edges)?
            .map(|edge| {
                let (source, target, weight): (usize, usize, Bound<'_, PyAny>) = edge?.extract()?;
                Ok((source, target, rational(&weight)?))
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| WeightedGraph::from_edges(vertex_count, &edges))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.0.vertex_count()
    }

    /// Apply a polynomial in the graph Laplacian, with coefficients in ascending degree.
    fn apply_filter(
        &self,
        py: Python<'_>,
        coefficients: &Bound<'_, PyAny>,
        signal: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let (coefficients, signal) = (rationals(coefficients)?, rationals(signal)?);
        let result = py
            .detach(|| self.0.apply_filter(&coefficients, &signal))
            .map_err(symrs_error)?;
        fractions(py, &result)
    }

    /// Project to the mean on each positive-weight connected component.
    fn project_onto_kernel(
        &self,
        py: Python<'_>,
        signal: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let signal = rationals(signal)?;
        let result = py
            .detach(|| self.0.project_onto_kernel(&signal))
            .map_err(symrs_error)?;
        fractions(py, &result)
    }

    /// Verify that the fixed filter contracts on the Laplacian kernel complement,
    /// then return its `steps`-fold action and the squared error bound for `signal`.
    fn certify_oversmoothing(
        &self,
        py: Python<'_>,
        coefficients: &Bound<'_, PyAny>,
        rho: &Bound<'_, PyAny>,
        signal: &Bound<'_, PyAny>,
        steps: usize,
    ) -> PyResult<PySmoothingEvaluation> {
        let (coefficients, signal, rho) =
            (rationals(coefficients)?, rationals(signal)?, rational(rho)?);
        py.detach(|| -> Result<_, GraphError> {
            let certificate = self.0.certify_oversmoothing(&coefficients, rho)?;
            Ok(PySmoothingEvaluation {
                radius: certificate.contraction_radius().clone(),
                signal: certificate.apply_repeated(&signal, steps)?,
                squared_error_bound: certificate.squared_error_bound(&signal, steps)?,
            })
        })
        .map_err(symrs_error)
    }
}

/// An exact evaluation of one certified smoothing filter at a signal and step count.
#[pyclass(frozen, name = "SmoothingEvaluation", module = "symrs.ml.equivariance")]
struct PySmoothingEvaluation {
    radius: BigRational,
    signal: Vec<BigRational>,
    squared_error_bound: BigRational,
}

#[pymethods]
impl PySmoothingEvaluation {
    #[getter]
    fn contraction_radius(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.radius)
    }

    #[getter]
    fn signal(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.signal)
    }

    #[getter]
    fn squared_error_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.squared_error_bound)
    }
}
