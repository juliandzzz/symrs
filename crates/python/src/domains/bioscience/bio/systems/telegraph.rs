//! Exact stationary moments of a telegraph count law.

use pyo3::prelude::*;
use symrs_bio::systems::telegraph::{Telegraph, VarianceSplit};

use crate::coerce::Scalar;
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTelegraph>()?;
    module.add_class::<PyVarianceSplit>()
}

/// A stationary telegraph count law with exact rates.
#[pyclass(frozen, name = "Telegraph", module = "symrs.bio.systems")]
struct PyTelegraph(Telegraph);

#[pymethods]
impl PyTelegraph {
    /// Uses switch-on `p`, switch-off `q`, immigration `lambda_`, and removal `delta`.
    #[new]
    fn new(py: Python<'_>, p: Scalar, q: Scalar, lambda_: Scalar, delta: Scalar) -> PyResult<Self> {
        py.detach(|| Telegraph::new(p.0, q.0, lambda_.0, delta.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Returns the probability generating function at `z`.
    fn pgf(&self, py: Python<'_>, z: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.pgf(&z.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn pmf(&self, py: Python<'_>, count: usize) -> PyResult<PyExpr> {
        py.detach(|| self.0.pmf(count))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn factorial_moment(&self, py: Python<'_>, order: usize) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.factorial_moment(order)))
    }

    fn raw_moment(&self, py: Python<'_>, order: usize) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.raw_moment(order)))
    }

    fn variance_split(&self, py: Python<'_>) -> PyVarianceSplit {
        PyVarianceSplit(py.detach(|| self.0.variance_split()))
    }

    fn fano_factor(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.fano_factor())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
}

/// Contributions to the stationary variance from conditional Poisson sampling.
#[pyclass(frozen, name = "VarianceSplit", module = "symrs.bio.systems")]
struct PyVarianceSplit(VarianceSplit);

#[pymethods]
impl PyVarianceSplit {
    #[getter]
    fn mean_conditional_variance(&self) -> PyExpr {
        PyExpr::from_expr(self.0.mean_conditional_variance().clone())
    }

    #[getter]
    fn variance_conditional_mean(&self) -> PyExpr {
        PyExpr::from_expr(self.0.variance_conditional_mean().clone())
    }

    fn total(&self) -> PyExpr {
        PyExpr::from_expr(self.0.total())
    }
}
