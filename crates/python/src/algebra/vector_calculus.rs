//! Symbolic vector and derivative-matrix operations for Python.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs::math::vector_calculus::{self, CoordSystem};

use super::matrix::PyMatrix;
use crate::core::PyExpr;
use crate::support::symrs_error;

/// Orthogonal coordinates with vector components in the local unit basis.
#[pyclass(eq, from_py_object, frozen, name = "CoordSystem", module = "symrs")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyCoordSystem {
    Cartesian,
    Cylindrical,
    Spherical,
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCoordSystem>()?;
    module.add_function(wrap_pyfunction!(gradient, module)?)?;
    module.add_function(wrap_pyfunction!(divergence, module)?)?;
    module.add_function(wrap_pyfunction!(curl, module)?)?;
    module.add_function(wrap_pyfunction!(laplacian, module)?)?;
    module.add_function(wrap_pyfunction!(jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(hessian, module)?)?;
    module.add_function(wrap_pyfunction!(wronskian, module)?)
}

/// Returns the three gradient components in the local orthonormal basis.
///
/// Coordinates are `(x, y, z)`, `(r, theta, z)`, or `(r, theta, phi)` in
/// Cartesian, cylindrical, or spherical charts. In spherical coordinates,
/// `theta` is the polar angle and `phi` the azimuth.
#[pyfunction]
#[pyo3(signature = (expr, coords, system = PyCoordSystem::Cartesian))]
fn gradient(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    coords: &Bound<'_, PyAny>,
    system: PyCoordSystem,
) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
    let expr = PyExpr::coerce_expr(expr)?;
    let coords = coerce_triple(coords, "coords", PyExpr::coerce_symbol)?;
    py.detach(|| {
        let [x, y, z] = system
            .kernel()
            .gradient(&expr, &coords)
            .map_err(symrs_error)?;
        Ok((
            PyExpr::from_expr(x),
            PyExpr::from_expr(y),
            PyExpr::from_expr(z),
        ))
    })
}

/// Returns the divergence of three components in the selected coordinate chart.
#[pyfunction]
#[pyo3(signature = (field, coords, system = PyCoordSystem::Cartesian))]
fn divergence(
    py: Python<'_>,
    field: &Bound<'_, PyAny>,
    coords: &Bound<'_, PyAny>,
    system: PyCoordSystem,
) -> PyResult<PyExpr> {
    let field = coerce_triple(field, "field", PyExpr::coerce_expr)?;
    let coords = coerce_triple(coords, "coords", PyExpr::coerce_symbol)?;
    py.detach(|| {
        system
            .kernel()
            .divergence(&field, &coords)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

/// Returns the three curl components in the selected coordinate chart.
#[pyfunction]
#[pyo3(signature = (field, coords, system = PyCoordSystem::Cartesian))]
fn curl(
    py: Python<'_>,
    field: &Bound<'_, PyAny>,
    coords: &Bound<'_, PyAny>,
    system: PyCoordSystem,
) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
    let field = coerce_triple(field, "field", PyExpr::coerce_expr)?;
    let coords = coerce_triple(coords, "coords", PyExpr::coerce_symbol)?;
    py.detach(|| {
        let [x, y, z] = system.kernel().curl(&field, &coords).map_err(symrs_error)?;
        Ok((
            PyExpr::from_expr(x),
            PyExpr::from_expr(y),
            PyExpr::from_expr(z),
        ))
    })
}

/// Returns the scalar Laplacian in the selected coordinate chart.
#[pyfunction]
#[pyo3(signature = (expr, coords, system = PyCoordSystem::Cartesian))]
fn laplacian(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    coords: &Bound<'_, PyAny>,
    system: PyCoordSystem,
) -> PyResult<PyExpr> {
    let expr = PyExpr::coerce_expr(expr)?;
    let coords = coerce_triple(coords, "coords", PyExpr::coerce_symbol)?;
    py.detach(|| {
        system
            .kernel()
            .laplacian(&expr, &coords)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

/// Returns the matrix of first partial derivatives, with one row per expression.
#[pyfunction]
fn jacobian(
    py: Python<'_>,
    exprs: &Bound<'_, PyAny>,
    vars: &Bound<'_, PyAny>,
) -> PyResult<PyMatrix> {
    let exprs = coerce_expressions(exprs)?;
    let vars = PyExpr::coerce_symbols(vars)?;
    py.detach(|| {
        vector_calculus::jacobian(&exprs, &vars)
            .map(PyMatrix::from)
            .map_err(symrs_error)
    })
}

/// Returns the matrix of second partial derivatives in variable order.
#[pyfunction]
fn hessian(py: Python<'_>, expr: &Bound<'_, PyAny>, vars: &Bound<'_, PyAny>) -> PyResult<PyMatrix> {
    let expr = PyExpr::coerce_expr(expr)?;
    let vars = PyExpr::coerce_symbols(vars)?;
    py.detach(|| {
        vector_calculus::hessian(&expr, &vars)
            .map(PyMatrix::from)
            .map_err(symrs_error)
    })
}

/// Returns the Wronskian matrix: row `i` contains derivatives of order `i`.
#[pyfunction]
fn wronskian(
    py: Python<'_>,
    exprs: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
) -> PyResult<PyMatrix> {
    let exprs = coerce_expressions(exprs)?;
    let var = PyExpr::coerce_symbol(var)?;
    py.detach(|| {
        vector_calculus::wronskian(&exprs, &var)
            .map(PyMatrix::from)
            .map_err(symrs_error)
    })
}

impl PyCoordSystem {
    fn kernel(self) -> CoordSystem {
        match self {
            Self::Cartesian => CoordSystem::Cartesian,
            Self::Cylindrical => CoordSystem::Cylindrical,
            Self::Spherical => CoordSystem::Spherical,
        }
    }
}

fn coerce_triple<T>(
    values: &Bound<'_, PyAny>,
    role: &str,
    coerce: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<[T; 3]> {
    let wrong_length = || PyValueError::new_err(format!("{role} must contain exactly three items"));
    let mut values = values.try_iter()?;
    let mut next = || coerce(&values.next().ok_or_else(wrong_length)??);
    let triple = [next()?, next()?, next()?];
    if let Some(extra) = values.next() {
        extra?;
        return Err(wrong_length());
    }
    Ok(triple)
}

fn coerce_expressions(values: &Bound<'_, PyAny>) -> PyResult<Vec<Expr>> {
    values
        .try_iter()?
        .map(|value| PyExpr::coerce_expr(&value?))
        .collect()
}
