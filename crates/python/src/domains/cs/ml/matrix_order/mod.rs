//! Dimension-free matrix order, exact spectral bounds, and trace SOS.

mod spectral;
mod trace_sos;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_ml::matrix_calc::{MatrixExpr, order};

use super::matrix_calc::PyMatrixExpr;
use crate::coerce::rational;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyOrderCertificate>()?;
    module.add_function(wrap_pyfunction!(prove_psd, module)?)?;
    module.add_function(wrap_pyfunction!(prove_pd, module)?)?;
    module.add_function(wrap_pyfunction!(prove_loewner, module)?)?;
    module.add_function(wrap_pyfunction!(prove_operator_order, module)?)?;
    module.add_function(wrap_pyfunction!(prove_operator_jensen, module)?)?;
    spectral::register(module)?;
    trace_sos::register(module)
}

#[pyclass(frozen, name = "OrderCertificate", module = "symrs.ml.matrix_calc")]
struct PyOrderCertificate(order::OrderCertificate);

#[pymethods]
impl PyOrderCertificate {
    #[getter]
    fn rule(&self) -> String {
        format!("{:?}", self.0.rule())
    }

    #[getter]
    fn premises(&self) -> Vec<Self> {
        self.0.premises().iter().cloned().map(Self).collect()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "OrderCertificate",
            "Structural matrix order",
            &[
                ("Rule", self.rule()),
                ("Premises", self.0.premises().len().to_string()),
            ],
        )
    }
}

#[pyfunction]
fn prove_psd(py: Python<'_>, expression: &PyMatrixExpr) -> PyResult<Option<PyOrderCertificate>> {
    Ok(py
        .detach(|| order::prove_psd(&expression.0))
        .map_err(symrs_error)?
        .map(PyOrderCertificate))
}

#[pyfunction]
fn prove_pd(py: Python<'_>, expression: &PyMatrixExpr) -> PyResult<Option<PyOrderCertificate>> {
    Ok(py
        .detach(|| order::prove_pd(&expression.0))
        .map_err(symrs_error)?
        .map(PyOrderCertificate))
}

type PyOrderAssumptions<'py> = Vec<(PyRef<'py, PyMatrixExpr>, PyRef<'py, PyMatrixExpr>)>;

#[pyfunction]
#[pyo3(signature = (lower, upper, *, assumptions=None))]
fn prove_loewner(
    py: Python<'_>,
    lower: &PyMatrixExpr,
    upper: &PyMatrixExpr,
    assumptions: Option<PyOrderAssumptions<'_>>,
) -> PyResult<Option<PyOrderCertificate>> {
    let assumptions = into_assumptions(assumptions);
    Ok(py
        .detach(|| order::prove_loewner(&lower.0, &upper.0, &assumptions))
        .map_err(symrs_error)?
        .map(PyOrderCertificate))
}

#[pyfunction]
#[pyo3(signature = (function, lower, upper, *, assumptions=None))]
fn prove_operator_order(
    py: Python<'_>,
    function: &Bound<'_, PyAny>,
    lower: &PyMatrixExpr,
    upper: &PyMatrixExpr,
    assumptions: Option<PyOrderAssumptions<'_>>,
) -> PyResult<Option<(&'static str, PyOrderCertificate)>> {
    let function = operator_function(function)?;
    let assumptions = into_assumptions(assumptions);
    Ok(py
        .detach(|| order::prove_operator_order(&function, &lower.0, &upper.0, &assumptions))
        .map_err(symrs_error)?
        .map(|(direction, proof)| {
            let direction = match direction {
                order::MonotoneDirection::Increasing => "increasing",
                order::MonotoneDirection::Decreasing => "decreasing",
            };
            (direction, PyOrderCertificate(proof))
        }))
}

#[pyfunction]
fn prove_operator_jensen(
    py: Python<'_>,
    function: &Bound<'_, PyAny>,
    left: &PyMatrixExpr,
    right: &PyMatrixExpr,
    weight: &Bound<'_, PyAny>,
) -> PyResult<Option<(&'static str, PyOrderCertificate)>> {
    let function = operator_function(function)?;
    let weight = rational(weight)?;
    Ok(py
        .detach(|| order::prove_operator_jensen(&function, &left.0, &right.0, &weight))
        .map_err(symrs_error)?
        .map(|(direction, proof)| {
            let direction = match direction {
                order::JensenDirection::Convex => "convex",
                order::JensenDirection::Concave => "concave",
            };
            (direction, PyOrderCertificate(proof))
        }))
}

fn operator_function(value: &Bound<'_, PyAny>) -> PyResult<order::OperatorFunction> {
    if let Ok(name) = value.extract::<String>() {
        return match name.as_str() {
            "log" => Ok(order::OperatorFunction::Log),
            "negative_inverse" => Ok(order::OperatorFunction::NegativeInverse),
            _ => Err(PyValueError::new_err(
                "expected 'log', 'negative_inverse', or an exact rational power",
            )),
        };
    }
    rational(value).map(order::OperatorFunction::Power)
}

fn into_assumptions(values: Option<PyOrderAssumptions<'_>>) -> Vec<(MatrixExpr, MatrixExpr)> {
    values
        .unwrap_or_default()
        .into_iter()
        .map(|(a, b)| (a.0.clone(), b.0.clone()))
        .collect()
}
