//! Bures–Wasserstein Gaussian transport and finite entropic transport.

use std::sync::Arc;

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_ml::generative::entropic_transport::{
    EntropicTransport, MarginalResiduals, TransportScaling,
};
use symrs_ml::generative::gaussian_transport::{Gaussian, GaussianTransport};

use super::super::fractions;
use crate::coerce::{Rows, Scalar, expressions, guarded_matrix_rows, matrix, rational, scalars};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGaussian>()?;
    module.add_class::<PyGaussianTransport>()?;
    module.add_class::<PyEntropicTransport>()?;
    module.add_class::<PyTransportScaling>()?;
    module.add_class::<PyMarginalResiduals>()
}

/// A Gaussian with symbolic mean and positive definite rational covariance.
#[pyclass(frozen, name = "Gaussian", module = "symrs.ml.generative")]
struct PyGaussian(Gaussian);

#[pymethods]
impl PyGaussian {
    #[new]
    fn new(py: Python<'_>, mean: Vec<Scalar>, covariance: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| {
            Gaussian::new(scalars(mean), matrix(covariance)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Constructs the exact quadratic-cost affine Monge transport.
    fn transport_to(&self, py: Python<'_>, target: &Self) -> PyResult<PyGaussianTransport> {
        py.detach(|| self.0.transport_to(&target.0))
            .map(PyGaussianTransport)
            .map_err(symrs_error)
    }

    /// Certifies a rational positive definite candidate for the linear Monge map.
    fn transport_to_with_witness(
        &self,
        py: Python<'_>,
        target: &Self,
        linear: Vec<Vec<Scalar>>,
    ) -> PyResult<PyGaussianTransport> {
        py.detach(|| {
            self.0
                .transport_to_with_witness(&target.0, matrix(linear)?)
                .map(PyGaussianTransport)
                .map_err(symrs_error)
        })
    }
}

/// An affine Gaussian Monge map and its exact squared transport cost.
#[pyclass(frozen, name = "GaussianTransport", module = "symrs.ml.generative")]
struct PyGaussianTransport(GaussianTransport);

#[pymethods]
impl PyGaussianTransport {
    #[getter]
    fn linear(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.linear()))
    }

    #[getter]
    fn offset(&self) -> Vec<PyExpr> {
        expressions(self.0.offset().iter().cloned())
    }

    #[getter]
    fn squared_cost(&self) -> PyExpr {
        PyExpr::from_expr(self.0.squared_cost().clone())
    }

    fn apply(&self, py: Python<'_>, point: Vec<Scalar>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.apply(&scalars(point)).map(expressions))
            .map_err(symrs_error)
    }
}

/// A positive rational reference table and positive marginals of equal mass.
#[pyclass(frozen, name = "EntropicTransport", module = "symrs.ml.generative")]
struct PyEntropicTransport(Arc<EntropicTransport>);

#[pymethods]
impl PyEntropicTransport {
    #[new]
    fn new(
        py: Python<'_>,
        reference: Vec<Vec<Bound<'_, PyAny>>>,
        rows: Vec<Bound<'_, PyAny>>,
        columns: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let reference = reference
            .iter()
            .map(|row| rationals(row))
            .collect::<PyResult<_>>()?;
        let (rows, columns) = (rationals(&rows)?, rationals(&columns)?);
        py.detach(|| EntropicTransport::new(reference, rows, columns))
            .map(|problem| Self(Arc::new(problem)))
            .map_err(symrs_error)
    }

    /// Constructs a scaling from positive row and column factors, without enforcing feasibility.
    fn scaling(
        &self,
        py: Python<'_>,
        row_scales: Vec<Bound<'_, PyAny>>,
        column_scales: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<PyTransportScaling> {
        let (rows, columns) = (rationals(&row_scales)?, rationals(&column_scales)?);
        py.detach(|| {
            self.0
                .scaling(rows, columns)
                .map(|view| self.freeze_scaling(&view))
        })
        .map_err(symrs_error)
    }

    /// Performs exactly this many row-then-column sweeps, starting from unit factors.
    fn sinkhorn(&self, py: Python<'_>, sweeps: usize) -> PyTransportScaling {
        py.detach(|| self.freeze_scaling(&self.0.sinkhorn(sweeps)))
    }
}

impl PyEntropicTransport {
    fn freeze_scaling(&self, scaling: &TransportScaling<'_>) -> PyTransportScaling {
        let (rows, columns) = scaling.scales();
        PyTransportScaling {
            problem: Arc::clone(&self.0),
            rows: rows.to_vec(),
            columns: columns.to_vec(),
        }
    }
}

/// Positive exact diagonal factors defining a scaled reference table.
#[pyclass(frozen, name = "TransportScaling", module = "symrs.ml.generative")]
struct PyTransportScaling {
    problem: Arc<EntropicTransport>,
    rows: Vec<BigRational>,
    columns: Vec<BigRational>,
}

type Fractions = Vec<Py<PyAny>>;

#[pymethods]
impl PyTransportScaling {
    /// Returns row and column factors, respectively.
    fn scales(&self, py: Python<'_>) -> PyResult<(Fractions, Fractions)> {
        Ok((fractions(py, &self.rows)?, fractions(py, &self.columns)?))
    }

    fn coupling(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(&self.native()?.coupling().map_err(symrs_error)?))
    }

    fn marginal_residuals(&self, py: Python<'_>) -> PyResult<PyMarginalResiduals> {
        py.detach(|| Ok(PyMarginalResiduals(self.native()?.marginal_residuals())))
    }

    /// Returns an exact dual lower bound, including for infeasible factors.
    fn dual_objective(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| Ok(PyExpr::from_expr(self.native()?.dual_objective())))
    }

    /// Returns the optimal KL value if both marginal constraints hold exactly.
    fn certify_optimality(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.native()?
                .certify_optimality()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }
}

impl PyTransportScaling {
    fn native(&self) -> PyResult<TransportScaling<'_>> {
        // The native view borrows the problem; the Python result must own its lifetime.
        self.problem
            .scaling(self.rows.clone(), self.columns.clone())
            .map_err(symrs_error)
    }
}

/// Scaled row and column sums minus the prescribed marginals.
#[pyclass(eq, frozen, name = "MarginalResiduals", module = "symrs.ml.generative")]
#[derive(PartialEq)]
struct PyMarginalResiduals(MarginalResiduals);

#[pymethods]
impl PyMarginalResiduals {
    #[getter]
    fn rows(&self, py: Python<'_>) -> PyResult<Fractions> {
        fractions(py, self.0.rows())
    }

    #[getter]
    fn columns(&self, py: Python<'_>) -> PyResult<Fractions> {
        fractions(py, self.0.columns())
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
}

fn rationals(values: &[Bound<'_, PyAny>]) -> PyResult<Vec<BigRational>> {
    values.iter().map(rational).collect()
}
