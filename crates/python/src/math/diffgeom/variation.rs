//! Metric field equations and covariant conservation identities.

use pyo3::prelude::*;
use symrs_diffgeom::{BransDickeEquations, variation};

use super::{PyCoordinateTensor, PyMetricTensor};
use crate::coerce::{Scalar, Variable};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html;
use crate::support::PyErrorMapping;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBransDickeEquations>()?;
    module.add_function(wrap_pyfunction!(einstein_hilbert, module)?)?;
    module.add_function(wrap_pyfunction!(f_r, module)?)?;
    module.add_function(wrap_pyfunction!(brans_dicke, module)?)?;
    module.add_function(wrap_pyfunction!(covariant_divergence, module)?)
}

/// The covariant metric and scalar left-hand sides of the vacuum Brans–Dicke equations.
#[pyclass(frozen, name = "BransDickeEquations", module = "symrs.diffgeom")]
struct PyBransDickeEquations(BransDickeEquations);

#[pymethods]
impl PyBransDickeEquations {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\text{{Brans--Dicke scalar equation}}\colon\quad {} = 0",
            latex(self.0.scalar_lhs())
        ))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Vacuum Brans–Dicke equations",
            "Metric and scalar Euler–Lagrange equations",
            &[
                (
                    "Metric left-hand side is zero",
                    if self.0.metric_lhs().is_zero() {
                        "Yes"
                    } else {
                        "No"
                    }
                    .to_owned(),
                ),
                ("Scalar left-hand side", self.0.scalar_lhs().to_string()),
            ],
        )
    }

    /// The covariant metric left-hand side Eμν.
    #[getter]
    fn metric_lhs(&self) -> PyCoordinateTensor {
        PyCoordinateTensor(self.0.metric_lhs().clone())
    }

    /// The scalar left-hand side Eφ, without using the trace of the metric equation.
    #[getter]
    fn scalar_lhs(&self) -> PyExpr {
        PyExpr::from_expr(self.0.scalar_lhs().clone())
    }

    /// Compute the covariant divergence of Eμν; it need not vanish off shell.
    fn metric_divergence(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.metric_divergence())
            .map(PyCoordinateTensor)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the off-shell Noether residual ∇^μ Eμν + Eφ ∂νφ/2.
    fn noether_residual(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.noether_residual())
            .map(PyCoordinateTensor)
            .map_err(PyErrorMapping::into_py_err)
    }
}

/// Return Gμν + Λgμν for a chart-independent cosmological constant lambda_.
#[pyfunction]
fn einstein_hilbert(
    py: Python<'_>,
    metric: &PyMetricTensor,
    lambda_: Scalar,
) -> PyResult<PyCoordinateTensor> {
    py.detach(|| variation::einstein_hilbert(&metric.0, &lambda_.0))
        .map(PyCoordinateTensor)
        .map_err(PyErrorMapping::into_py_err)
}

/// Return the metric left-hand side for the Lagrangian f(R).
/// curvature_symbol is the formal argument of f; other parameters are chart-independent.
#[pyfunction]
fn f_r(
    py: Python<'_>,
    metric: &PyMetricTensor,
    f: Scalar,
    curvature_symbol: Variable,
) -> PyResult<PyCoordinateTensor> {
    py.detach(|| variation::f_r(&metric.0, &f.0, &curvature_symbol.0))
        .map(PyCoordinateTensor)
        .map_err(PyErrorMapping::into_py_err)
}

/// Return the vacuum Brans–Dicke equations with constant omega and nonzero phi.
/// field_symbol is the formal argument of the potential V(phi).
#[pyfunction]
fn brans_dicke(
    py: Python<'_>,
    metric: &PyMetricTensor,
    phi: Scalar,
    omega: Scalar,
    potential: Scalar,
    field_symbol: Variable,
) -> PyResult<PyBransDickeEquations> {
    py.detach(|| variation::brans_dicke(&metric.0, &phi.0, &omega.0, &potential.0, &field_symbol.0))
        .map(PyBransDickeEquations)
        .map_err(PyErrorMapping::into_py_err)
}

/// Compute ∇^μ Tμν using the metric's Levi–Civita connection.
/// The tensor must be covariant of rank two on the metric's chart.
#[pyfunction]
fn covariant_divergence(
    py: Python<'_>,
    metric: &PyMetricTensor,
    tensor: &PyCoordinateTensor,
) -> PyResult<PyCoordinateTensor> {
    py.detach(|| variation::covariant_divergence(&metric.0, &tensor.0))
        .map(PyCoordinateTensor)
        .map_err(PyErrorMapping::into_py_err)
}
