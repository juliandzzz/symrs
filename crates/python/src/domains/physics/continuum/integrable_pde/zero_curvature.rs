//! Matrix Lax compatibility in continuous space or on a one-dimensional lattice.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_continuum::integrable_pde as p;

use super::call_derivation;
use crate::coerce::Scalar;
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::support::{PyErrorMapping, symrs_error};

type Matrix2 = [[Scalar; 2]; 2];

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLaxPair>()?;
    module.add_function(wrap_pyfunction!(nls_lax_pair, module)?)?;
    module.add_function(wrap_pyfunction!(mkdv_lax_pair, module)?)?;
    module.add_function(wrap_pyfunction!(sine_gordon_lax_pair, module)?)?;
    module.add_function(wrap_pyfunction!(toda_lax_pair, module)?)?;
    module.add_function(wrap_pyfunction!(toda_time_matrix, module)?)?;
    Ok(())
}

/// A spatial matrix `U` and time matrix `V` acting on the same auxiliary vector.
#[pyclass(frozen, name = "LaxPair", module = "symrs.continuum.integrable_pde")]
struct PyLaxPair(p::zero_curvature::LaxPair<2>);

#[pymethods]
impl PyLaxPair {
    /// The spatial matrix `U`.
    #[getter]
    fn space(&self) -> Vec<Vec<PyExpr>> {
        matrix_rows(&self.0.space)
    }

    /// The time matrix `V`.
    #[getter]
    fn time(&self) -> Vec<Vec<PyExpr>> {
        matrix_rows(&self.0.time)
    }

    /// Returns `U_t - V_x + U V - V U` with caller-supplied total derivatives.
    fn residual(&self, dx: &Bound<'_, PyAny>, dt: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<PyExpr>>> {
        let residual = self
            .0
            .residual(
                |expression| call_derivation(dx, expression),
                |expression| call_derivation(dt, expression),
            )
            .map_err(PyErrorMapping::into_py_err)?;
        Ok(matrix_rows(&residual))
    }

    /// Returns `d_t U_n - V_{n+1} U_n + U_n V_n` for a lattice Lax pair.
    fn lattice_residual(
        &self,
        next_time: Matrix2,
        dt: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<PyExpr>>> {
        let next_time = next_time.map(|row| row.map(|value| value.0));
        let residual = self
            .0
            .lattice_residual(&next_time, |expression| call_derivation(dt, expression))
            .map_err(PyErrorMapping::into_py_err)?;
        Ok(matrix_rows(&residual))
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}L &= {}\\ A &= {}\end{{aligned}}",
            bmatrix(self.0.space.iter().map(|row| row.iter().map(latex))),
            bmatrix(self.0.time.iter().map(|row| row.iter().map(latex)))
        ))
    }

    fn __repr__(&self) -> &'static str {
        "LaxPair(2x2 zero-curvature pair)"
    }
}

/// Constructs the AKNS pair for the coupled nonlinear Schrodinger flow.
#[pyfunction]
fn nls_lax_pair(z: Scalar, q: Scalar, r: Scalar, q_x: Scalar, r_x: Scalar) -> PyLaxPair {
    PyLaxPair(p::zero_curvature::nls_lax_pair(
        &z.0, &q.0, &r.0, &q_x.0, &r_x.0,
    ))
}

/// Constructs the defocusing mKdV pair for `u_t + u_xxx - 6u^2u_x = 0`.
#[pyfunction]
fn mkdv_lax_pair(z: Scalar, u: Scalar, u_x: Scalar, u_xx: Scalar) -> PyLaxPair {
    PyLaxPair(p::zero_curvature::mkdv_lax_pair(
        &z.0, &u.0, &u_x.0, &u_xx.0,
    ))
}

/// Constructs the sine-Gordon pair for `u_xt = sin(u)` in light-cone coordinates.
#[pyfunction]
fn sine_gordon_lax_pair(z: Scalar, u: Scalar, u_x: Scalar) -> PyResult<PyLaxPair> {
    p::zero_curvature::sine_gordon_lax_pair(&z.0, &u.0, &u_x.0)
        .map(PyLaxPair)
        .map_err(symrs_error)
}

/// Constructs the semidiscrete Toda pair at site `n`.
#[pyfunction]
fn toda_lax_pair(
    z: Scalar,
    momentum: Scalar,
    previous_momentum: Scalar,
    incoming_bond: Scalar,
) -> PyLaxPair {
    PyLaxPair(p::zero_curvature::toda_lax_pair(
        &z.0,
        &momentum.0,
        &previous_momentum.0,
        &incoming_bond.0,
    ))
}

/// Constructs the Toda time matrix `V_n`.
#[pyfunction]
fn toda_time_matrix(
    z: Scalar,
    previous_momentum: Scalar,
    incoming_bond: Scalar,
) -> Vec<Vec<PyExpr>> {
    matrix_rows(&p::zero_curvature::toda_time_matrix(
        &z.0,
        &previous_momentum.0,
        &incoming_bond.0,
    ))
}

fn matrix_rows(matrix: &[[Expr; 2]; 2]) -> Vec<Vec<PyExpr>> {
    matrix
        .iter()
        .map(|row| row.iter().cloned().map(PyExpr::from_expr).collect())
        .collect()
}
