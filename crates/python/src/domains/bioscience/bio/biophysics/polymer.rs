//! Freely jointed and worm-like chain responses.

use pyo3::prelude::*;
use symrs_bio::biophysics::polymer::{self, response};

use crate::coerce::{Scalar, fraction};
use crate::core::PyExpr;
use crate::math::stats::PiecewiseValue;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(fjc_extension_fraction, module)?)?;
    module.add_function(wrap_pyfunction!(fjc_extension_series, module)?)?;
    module.add_function(wrap_pyfunction!(
        fjc_linear_extension_approximation,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(fjc_mean_square_end_to_end, module)?)?;
    module.add_function(wrap_pyfunction!(wlc_mean_square_end_to_end, module)?)?;
    module.add_function(wrap_pyfunction!(
        wlc_linear_response_force_approximation,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(wlc_gaussian_force_approximation, module)?)?;
    module.add_function(wrap_pyfunction!(
        wlc_marko_siggia_force_approximation,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(thermodynamic_extension_series, module)?)
}

/// Freely jointed chain extension, with its removable zero-load value.
#[pyfunction]
fn fjc_extension_fraction(load: Scalar) -> PyResult<PiecewiseValue> {
    polymer::fjc_extension_fraction(&load.0)
        .map(PiecewiseValue::from)
        .map_err(symrs_error)
}

/// Exact Taylor coefficients of the FJC extension through the requested order.
#[pyfunction]
fn fjc_extension_series(py: Python<'_>, order: usize) -> PyResult<Vec<Py<PyAny>>> {
    let series = py
        .detach(|| polymer::fjc_extension_series(order))
        .map_err(symrs_error)?;
    series.iter().map(|value| fraction(py, value)).collect()
}

/// Linear small-load extension of a freely jointed chain.
#[pyfunction]
fn fjc_linear_extension_approximation(load: Scalar) -> PyResult<PyExpr> {
    polymer::fjc_linear_extension_approximation(&load.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Zero-load mean squared end-to-end distance of independent rigid links.
#[pyfunction]
fn fjc_mean_square_end_to_end(link_count: usize, link_length: Scalar) -> PyResult<PyExpr> {
    polymer::fjc_mean_square_end_to_end(link_count, &link_length.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Zero-load mean squared end-to-end distance of an isotropic worm-like chain.
#[pyfunction]
fn wlc_mean_square_end_to_end(contour: Scalar, persistence: Scalar) -> PyResult<PyExpr> {
    polymer::wlc_mean_square_end_to_end(&contour.0, &persistence.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Finite-contour linear response, not a finite-force interpolation.
#[pyfunction]
fn wlc_linear_response_force_approximation(
    contour: Scalar,
    persistence: Scalar,
    fraction: Scalar,
) -> PyResult<PyExpr> {
    polymer::wlc_linear_response_force_approximation(&contour.0, &persistence.0, &fraction.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Long-chain Gaussian approximation to the worm-like chain force.
#[pyfunction]
fn wlc_gaussian_force_approximation(fraction: Scalar) -> PyResult<PyExpr> {
    polymer::wlc_gaussian_force_approximation(&fraction.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Marko–Siggia interpolation for the dimensionless worm-like chain force.
#[pyfunction]
fn wlc_marko_siggia_force_approximation(fraction: Scalar) -> PyResult<PyExpr> {
    polymer::wlc_marko_siggia_force_approximation(&fraction.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Exact Taylor coefficients through the requested order, starting at degree zero.
#[pyfunction]
fn thermodynamic_extension_series(py: Python<'_>, order: usize) -> PyResult<Vec<Py<PyAny>>> {
    let series = py
        .detach(|| response::thermodynamic_extension_series(order))
        .map_err(symrs_error)?;
    series.iter().map(|value| fraction(py, value)).collect()
}
