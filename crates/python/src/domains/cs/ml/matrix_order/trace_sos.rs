use pyo3::prelude::*;
use symrs::math::real_geometry::CadLimits;
use symrs_ml::matrix_calc::trace_sos::TraceSosCertificate;

use super::super::{matrix_calc::PyMatrixExpr, rational_rows};
use crate::coerce::{fraction, rational};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTraceSosCertificate>()
}

type PyWeightedSquares<'py> = Vec<(Bound<'py, PyAny>, PyRef<'py, PyMatrixExpr>)>;

#[pyclass(frozen, name = "TraceSosCertificate", module = "symrs.ml.matrix_calc")]
struct PyTraceSosCertificate(TraceSosCertificate);

#[pymethods]
impl PyTraceSosCertificate {
    #[new]
    fn new(squares: PyWeightedSquares<'_>) -> PyResult<Self> {
        let squares = squares
            .into_iter()
            .map(|(weight, factor)| Ok((rational(&weight)?, factor.0.clone())))
            .collect::<PyResult<_>>()?;
        TraceSosCertificate::from_weighted_squares(squares)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn from_gram(
        py: Python<'_>,
        basis: Vec<PyRef<'_, PyMatrixExpr>>,
        gram: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Self>> {
        let basis = basis
            .into_iter()
            .map(|factor| factor.0.clone())
            .collect::<Vec<_>>();
        let gram = rational_rows(gram)?;
        py.detach(|| TraceSosCertificate::from_gram(&basis, gram, CadLimits::default()))
            .map(|certificate| certificate.map(Self))
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn recognize(py: Python<'_>, target: &PyMatrixExpr) -> PyResult<Option<Self>> {
        py.detach(|| TraceSosCertificate::recognize(&target.0))
            .map(|certificate| certificate.map(Self))
            .map_err(symrs_error)
    }

    #[getter]
    fn weighted_squares(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, PyMatrixExpr)>> {
        self.0
            .weighted_squares()
            .iter()
            .map(|(weight, factor)| Ok((fraction(py, weight)?, PyMatrixExpr(factor.clone()))))
            .collect()
    }

    fn verify(&self, py: Python<'_>, target: &PyMatrixExpr) -> PyResult<bool> {
        py.detach(|| self.0.verify(&target.0)).map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "TraceSosCertificate",
            "Exact candidate trace SOS decomposition",
            &[(
                "Weighted squares",
                self.0.weighted_squares().len().to_string(),
            )],
        )
    }
}
