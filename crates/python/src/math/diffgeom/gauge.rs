//! Local matrix-valued gauge forms and curvature equations.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_diffgeom::forms::gauge;
use symrs_diffgeom::{MetricTensor, forms::Orientation};

use super::forms::{PyDifferentialForm, form_latex};
use super::{PyChart, PyMetricTensor};
use crate::coerce::{Scalar, scalars};
use crate::core::latex::{bmatrix, inline_math};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMatrixForm>()?;
    module.add_class::<PyGaugeTransform>()?;
    module.add_class::<PyGaugeConnection>()?;
    Ok(())
}

#[pyclass(frozen, name = "MatrixForm", module = "symrs.diffgeom")]
pub(super) struct PyMatrixForm(pub(super) gauge::MatrixForm);

#[pymethods]
impl PyMatrixForm {
    #[new]
    fn new(py: Python<'_>, rows: Vec<Vec<PyRef<'_, PyDifferentialForm>>>) -> PyResult<Self> {
        let rows = rows
            .into_iter()
            .map(|row| row.into_iter().map(|entry| entry.0.clone()).collect())
            .collect();
        py.detach(|| gauge::MatrixForm::new(rows))
            .map(Self)
            .map_err(symrs_error)
    }
    fn entry(&self, row: usize, column: usize) -> PyResult<PyDifferentialForm> {
        self.0
            .entry(row, column)
            .cloned()
            .map(PyDifferentialForm)
            .map_err(symrs_error)
    }
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
    #[getter]
    fn degree(&self) -> isize {
        self.0.degree()
    }
    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }
    fn wedge(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.wedge(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn exterior_derivative(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.exterior_derivative())
            .map(Self)
            .map_err(symrs_error)
    }
    fn trace(&self, py: Python<'_>) -> PyResult<PyDifferentialForm> {
        py.detach(|| self.0.trace())
            .map(PyDifferentialForm)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> PyResult<String> {
        let n = self.0.rank();
        let rows = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| self.0.entry(i, j).map(form_latex))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(symrs_error)?;
        Ok(inline_math(&bmatrix(rows)))
    }
}

#[pyclass(frozen, name = "GaugeTransform", module = "symrs.diffgeom")]
pub(super) struct PyGaugeTransform(pub(super) gauge::GaugeTransform);

#[pymethods]
impl PyGaugeTransform {
    #[new]
    fn new(py: Python<'_>, matrix: &PyMatrixForm) -> PyResult<Self> {
        py.detach(|| gauge::GaugeTransform::new(matrix.0.clone()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn from_functions(py: Python<'_>, chart: &PyChart, rows: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| {
            gauge::MatrixForm::from_functions(
                chart.0.clone(),
                rows.into_iter().map(scalars).collect(),
            )
            .and_then(gauge::GaugeTransform::new)
        })
        .map(Self)
        .map_err(symrs_error)
    }
    #[getter]
    fn matrix(&self) -> PyMatrixForm {
        PyMatrixForm(self.0.matrix().clone())
    }
    #[getter]
    fn inverse(&self) -> PyMatrixForm {
        PyMatrixForm(self.0.inverse().clone())
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Gauge transformation",
            "Invertible matrix-valued function",
            &[("Rank", self.0.matrix().rank().to_string())],
        )
    }
}

#[pyclass(frozen, name = "GaugeConnection", module = "symrs.diffgeom")]
struct PyGaugeConnection(gauge::GaugeConnection);

#[pymethods]
impl PyGaugeConnection {
    #[new]
    #[pyo3(signature = (potential, group="gl"))]
    fn new(py: Python<'_>, potential: &PyMatrixForm, group: &str) -> PyResult<Self> {
        let group = match group {
            "gl" => gauge::GaugeGroup::Gl,
            "u1" => gauge::GaugeGroup::U1,
            "su2" => gauge::GaugeGroup::Su2,
            _ => return Err(PyValueError::new_err("group must be gl, u1, or su2")),
        };
        py.detach(|| gauge::GaugeConnection::new(group, potential.0.clone()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn potential(&self) -> PyMatrixForm {
        PyMatrixForm(self.0.potential().clone())
    }
    fn curvature(&self, py: Python<'_>) -> PyResult<PyMatrixForm> {
        py.detach(|| self.0.curvature())
            .map(PyMatrixForm)
            .map_err(symrs_error)
    }
    fn bianchi_residual(&self, py: Python<'_>) -> PyResult<PyMatrixForm> {
        py.detach(|| self.0.bianchi_residual())
            .map(PyMatrixForm)
            .map_err(symrs_error)
    }
    fn covariant_derivative(&self, py: Python<'_>, form: &PyMatrixForm) -> PyResult<PyMatrixForm> {
        py.detach(|| self.0.covariant_derivative(&form.0))
            .map(PyMatrixForm)
            .map_err(symrs_error)
    }
    fn gauge_transform(&self, py: Python<'_>, change: &PyGaugeTransform) -> PyResult<Self> {
        py.detach(|| self.0.gauge_transform(&change.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn first_chern_form(&self, py: Python<'_>) -> PyResult<PyDifferentialForm> {
        py.detach(|| self.0.first_chern_form())
            .map(PyDifferentialForm)
            .map_err(symrs_error)
    }
    fn second_chern_form(&self, py: Python<'_>) -> PyResult<PyDifferentialForm> {
        py.detach(|| self.0.second_chern_form())
            .map(PyDifferentialForm)
            .map_err(symrs_error)
    }
    fn first_pontryagin_form(&self, py: Python<'_>) -> PyResult<PyDifferentialForm> {
        py.detach(|| self.0.first_pontryagin_form())
            .map(PyDifferentialForm)
            .map_err(symrs_error)
    }
    fn euler_form(&self, py: Python<'_>) -> PyResult<PyDifferentialForm> {
        py.detach(|| self.0.euler_form())
            .map(PyDifferentialForm)
            .map_err(symrs_error)
    }
    fn chern_simons_3(&self, py: Python<'_>) -> PyResult<PyDifferentialForm> {
        py.detach(|| self.0.chern_simons_3())
            .map(PyDifferentialForm)
            .map_err(symrs_error)
    }
    fn chern_simons_residual(&self, py: Python<'_>) -> PyResult<PyDifferentialForm> {
        py.detach(|| self.0.chern_simons_residual())
            .map(PyDifferentialForm)
            .map_err(symrs_error)
    }
    fn chern_character(&self, py: Python<'_>, order: usize) -> PyResult<Vec<PyDifferentialForm>> {
        py.detach(|| self.0.chern_character(order))
            .map(|forms| forms.into_iter().map(PyDifferentialForm).collect())
            .map_err(symrs_error)
    }
    fn yang_mills_residual(
        &self,
        py: Python<'_>,
        metric: &PyMetricTensor,
    ) -> PyResult<PyMatrixForm> {
        py.detach(|| {
            self.0
                .curvature()
                .and_then(|curvature| matrix_star(&curvature, &metric.0))
                .and_then(|dual| self.0.covariant_derivative(&dual))
        })
        .map(PyMatrixForm)
        .map_err(symrs_error)
    }
    #[pyo3(signature = (metric, *, anti=false))]
    fn self_duality_residual(
        &self,
        py: Python<'_>,
        metric: &PyMetricTensor,
        anti: bool,
    ) -> PyResult<PyMatrixForm> {
        if metric.0.dimension() != 4 {
            return Err(PyValueError::new_err(
                "gauge self-duality requires four dimensions",
            ));
        }
        py.detach(|| {
            let curvature = self.0.curvature()?;
            let dual = matrix_star(&curvature, &metric.0)?;
            if anti {
                curvature.add(&dual)
            } else {
                curvature.subtract(&dual)
            }
        })
        .map(PyMatrixForm)
        .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Gauge connection",
            "Local matrix-valued potential",
            &[
                ("Group", format!("{:?}", self.0.group())),
                ("Rank", self.0.potential().rank().to_string()),
            ],
        )
    }
}

fn matrix_star(
    matrix: &gauge::MatrixForm,
    metric: &MetricTensor,
) -> Result<gauge::MatrixForm, gauge::GaugeError> {
    let n = matrix.rank();
    let rows = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    Ok(matrix
                        .entry(i, j)?
                        .hodge_star(metric, Orientation::ChartOrder)?)
                })
                .collect::<Result<Vec<_>, gauge::GaugeError>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    gauge::MatrixForm::new(rows)
}
