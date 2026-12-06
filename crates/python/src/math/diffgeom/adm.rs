//! Python access to Arnowitt–Deser–Misner foliation data and constraints.

use pyo3::prelude::*;
use symrs_diffgeom::{AdmDecomposition, AdmError};

use super::{PyCoordinateTensor, PyMetricTensor, geometry_error};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAdmDecomposition>()
}

/// Decompose a Lorentzian metric along spacelike coordinate slices.
/// The time index is zero-based; the remaining axes keep their chart order.
#[pyclass(frozen, name = "AdmDecomposition", module = "symrs.diffgeom")]
struct PyAdmDecomposition(AdmDecomposition);

#[pymethods]
impl PyAdmDecomposition {
    fn _repr_latex_(&self) -> String {
        let shift = self.0.shift();
        let entries = (0..shift.chart().dimension()).map(|i| {
            [latex(
                shift
                    .component(&[i])
                    .expect("index is within the shift dimension"),
            )]
        });
        inline_math(&format!(
            r"N = {} \qquad \beta = {}",
            latex(self.0.lapse()),
            bmatrix(entries)
        ))
    }

    #[new]
    fn new(py: Python<'_>, metric: &PyMetricTensor, time_index: usize) -> PyResult<Self> {
        py.detach(|| AdmDecomposition::new(&metric.0, time_index))
            .map(Self)
            .map_err(adm_error)
    }

    /// Lapse oriented toward increasing time coordinate.
    #[getter]
    fn lapse(&self) -> PyExpr {
        PyExpr::from_expr(self.0.lapse().clone())
    }

    /// Contravariant shift on the spatial chart.
    #[getter]
    fn shift(&self) -> PyCoordinateTensor {
        PyCoordinateTensor(self.0.shift().clone())
    }

    /// Positive-definite metric on the spatial chart.
    #[getter]
    fn spatial_metric(&self) -> PyMetricTensor {
        PyMetricTensor(self.0.spatial_metric().clone())
    }

    /// Covariant extrinsic curvature (Lie derivative of γ along β minus ∂ₜγ, divided by 2N).
    #[getter]
    fn extrinsic_curvature(&self) -> PyCoordinateTensor {
        PyCoordinateTensor(self.0.extrinsic_curvature().clone())
    }

    /// Compute the scalar vacuum Hamiltonian residual.
    fn hamiltonian_constraint(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.hamiltonian_constraint())
            .map(PyExpr::from_expr)
            .map_err(adm_error)
    }

    /// Compute the covariant vacuum momentum residual.
    fn momentum_constraint(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.momentum_constraint())
            .map(PyCoordinateTensor)
            .map_err(adm_error)
    }
}

fn adm_error(error: AdmError) -> PyErr {
    match error {
        AdmError::Geometry(error) => geometry_error(error),
        _ => symrs_error(error),
    }
}
