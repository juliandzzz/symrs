//! Structural coefficient extraction for equation-first differential solvers.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::math::diffeq::coefficients::{LinearDeLimits, linear_de_coefficients};
use symrs_algebra::FactorizationLimits;

use crate::core::PyExpr;
use crate::support::PyErrorMapping;

type PythonCoefficients = (PyExpr, BTreeMap<(usize, usize), PyExpr>, PyExpr);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_linear_de_coefficients, module)?)
}

pub(super) fn equation_limits() -> LinearDeLimits {
    LinearDeLimits::unbounded()
        .with_max_depth(128)
        .with_max_visits(1_000_000)
        .with_max_order(FactorizationLimits::default().max_degree)
}

#[pyfunction]
fn _linear_de_coefficients(
    py: Python<'_>,
    residual: &PyExpr,
    function: &PyExpr,
) -> PyResult<PythonCoefficients> {
    let limits = equation_limits();
    let coefficients = py
        .detach(|| linear_de_coefficients(&residual.inner, &function.inner, limits))
        .map_err(PyErrorMapping::into_py_err)?;
    let derivatives = coefficients
        .derivatives
        .into_iter()
        .map(|(key, value)| (key, PyExpr::from_expr(value)))
        .collect();
    Ok((
        PyExpr::from_expr(coefficients.dependent),
        derivatives,
        PyExpr::from_expr(coefficients.independent),
    ))
}
