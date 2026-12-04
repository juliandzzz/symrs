//! Killing vector tests, parameterized geodesics, and their first integrals.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_diffgeom::symmetry::geometric_flows as flows;
use symrs_diffgeom::{KillingConservedQuantityError, symmetry};

use super::gauge::{PyGaugeTransform, PyMatrixForm};

use super::{PyConnection, PyCoordinateTensor, PyMetricTensor, geometry_error};
use crate::coerce::{self as exact, Scalar, Variable};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(killing_equations, module)?)?;
    module.add_function(wrap_pyfunction!(is_killing_vector, module)?)?;
    module.add_function(wrap_pyfunction!(is_conformal_killing_vector, module)?)?;
    module.add_function(wrap_pyfunction!(geodesic_equations, module)?)?;
    module.add_function(wrap_pyfunction!(killing_conserved_quantity, module)?)?;
    module.add_function(wrap_pyfunction!(parallel_transport_equations, module)?)?;
    module.add_function(wrap_pyfunction!(jacobi_equations, module)?)?;
    module.add_function(wrap_pyfunction!(maurer_cartan_form, module)?)?;
    module.add_function(wrap_pyfunction!(maurer_cartan_residual, module)?)?;
    Ok(())
}

/// Return the Lie derivative of the metric, whose vanishing is Killing's equation.
#[pyfunction]
fn killing_equations(
    py: Python<'_>,
    metric: &PyMetricTensor,
    vector: &PyCoordinateTensor,
) -> PyResult<PyCoordinateTensor> {
    py.detach(|| symmetry::killing_equations(&metric.0, &vector.0))
        .map(PyCoordinateTensor)
        .map_err(geometry_error)
}

/// Return whether the Killing equations normalize to zero exactly.
#[pyfunction]
fn is_killing_vector(
    py: Python<'_>,
    metric: &PyMetricTensor,
    vector: &PyCoordinateTensor,
) -> PyResult<bool> {
    py.detach(|| symmetry::is_killing_vector(&metric.0, &vector.0))
        .map_err(geometry_error)
}

/// Return the factor ψ in Lᵥg = 2ψg, or None if the identity is not certified.
/// An ordinary Killing vector has factor zero.
#[pyfunction]
fn is_conformal_killing_vector(
    py: Python<'_>,
    metric: &PyMetricTensor,
    vector: &PyCoordinateTensor,
) -> PyResult<Option<PyExpr>> {
    py.detach(|| symmetry::is_conformal_killing_vector(&metric.0, &vector.0))
        .map(|factor| factor.map(PyExpr::from_expr))
        .map_err(geometry_error)
}

/// Evaluate the affine geodesic residuals for one coordinate function per chart axis.
/// The residuals are left-hand sides to set equal to zero; they do not solve the ODE.
#[pyfunction]
fn geodesic_equations(
    py: Python<'_>,
    connection: &PyConnection,
    affine_param: Variable,
    coord_funcs: &Bound<'_, PyAny>,
) -> PyResult<Vec<PyExpr>> {
    let coord_funcs = exact::exprs(coord_funcs)?;
    py.detach(|| symmetry::geodesic_equations(&connection.0, &affine_param.0, &coord_funcs))
        .map(exact::wrap_exprs)
        .map_err(geometry_error)
}

/// Return g(vector, curve velocity) after certifying that the vector is Killing.
/// This contraction is conserved on affine geodesics; the curve itself is not checked.
#[pyfunction]
fn killing_conserved_quantity(
    py: Python<'_>,
    metric: &PyMetricTensor,
    vector: &PyCoordinateTensor,
    affine_param: Variable,
    coord_funcs: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let coord_funcs = exact::exprs(coord_funcs)?;
    py.detach(|| {
        symmetry::killing_conserved_quantity(&metric.0, &vector.0, &affine_param.0, &coord_funcs)
    })
    .map(PyExpr::from_expr)
    .map_err(|error| match error {
        KillingConservedQuantityError::Geometry(error) => geometry_error(error),
        _ => symrs_error(error),
    })
}

#[pyfunction]
fn parallel_transport_equations(
    py: Python<'_>,
    connection: &PyConnection,
    parameter: Variable,
    coordinates: Vec<Scalar>,
    field: Vec<Scalar>,
) -> PyResult<Vec<PyExpr>> {
    py.detach(|| {
        flows::parallel_transport_equations(
            &connection.0,
            &parameter.0,
            &exact::scalars(coordinates),
            &exact::scalars(field),
        )
    })
    .map(exact::wrap_exprs)
    .map_err(geometry_error)
}

#[pyfunction]
fn jacobi_equations(
    py: Python<'_>,
    connection: &PyConnection,
    parameter: Variable,
    coordinates: Vec<Scalar>,
    field: Vec<Scalar>,
) -> PyResult<Vec<PyExpr>> {
    py.detach(|| {
        flows::jacobi_equations(
            &connection.0,
            &parameter.0,
            &exact::scalars(coordinates),
            &exact::scalars(field),
        )
    })
    .map(exact::wrap_exprs)
    .map_err(geometry_error)
}

#[pyfunction]
fn maurer_cartan_form(
    py: Python<'_>,
    group: &PyGaugeTransform,
    side: &str,
) -> PyResult<PyMatrixForm> {
    let side = maurer_side(side)?;
    py.detach(|| flows::maurer_cartan_form(&group.0, side))
        .map(PyMatrixForm)
        .map_err(symrs_error)
}

#[pyfunction]
fn maurer_cartan_residual(
    py: Python<'_>,
    group: &PyGaugeTransform,
    side: &str,
) -> PyResult<PyMatrixForm> {
    let side = maurer_side(side)?;
    py.detach(|| flows::maurer_cartan_residual(&group.0, side))
        .map(PyMatrixForm)
        .map_err(symrs_error)
}

fn maurer_side(side: &str) -> PyResult<flows::MaurerCartanSide> {
    match side {
        "left" => Ok(flows::MaurerCartanSide::Left),
        "right" => Ok(flows::MaurerCartanSide::Right),
        _ => Err(PyValueError::new_err("side must be left or right")),
    }
}
