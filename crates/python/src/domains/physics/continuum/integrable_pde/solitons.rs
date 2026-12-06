//! Exact KdV Darboux transformations and sine-Gordon Bianchi superposition.

use pyo3::prelude::*;
use symrs_continuum::integrable_pde as p;

use crate::coerce::{Scalar, Variable};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyKdvSoliton>()?;
    module.add_function(wrap_pyfunction!(kdv_darboux, module)?)?;
    module.add_function(wrap_pyfunction!(kdv_seed_residuals, module)?)?;
    module.add_function(wrap_pyfunction!(kdv_crum_two, module)?)?;
    module.add_function(wrap_pyfunction!(kdv_one_soliton, module)?)?;
    module.add_function(wrap_pyfunction!(kdv_two_soliton, module)?)?;
    module.add_function(wrap_pyfunction!(kdv_tau_residual, module)?)?;
    module.add_function(wrap_pyfunction!(sine_gordon_angle, module)?)?;
    module.add_function(wrap_pyfunction!(sine_gordon_one_soliton_tangent, module)?)?;
    module.add_function(wrap_pyfunction!(sine_gordon_bianchi, module)?)?;
    module.add_function(wrap_pyfunction!(sine_gordon_two_soliton_tangent, module)?)?;
    module.add_function(wrap_pyfunction!(sine_gordon_residual, module)?)?;
    module.add_function(wrap_pyfunction!(sine_gordon_backlund_residuals, module)?)?;
    Ok(())
}

/// An exact KdV field and the tau function generating it by `u = 2 (log tau)_xx`.
#[pyclass(frozen, name = "KdvSoliton", module = "symrs.continuum.integrable_pde")]
struct PyKdvSoliton(p::solitons::KdvSoliton);

#[pymethods]
impl PyKdvSoliton {
    #[getter]
    fn tau(&self) -> PyExpr {
        PyExpr::from_expr(self.0.tau().clone())
    }

    #[getter]
    fn field(&self) -> PyExpr {
        PyExpr::from_expr(self.0.field().clone())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\tau &= {}\\ u &= {}\end{{aligned}}",
            latex(self.0.tau()),
            latex(self.0.field())
        ))
    }

    fn __repr__(&self) -> String {
        format!("KdvSoliton(field={})", self.0.field())
    }
}

/// Applies one Darboux step `u -> u + 2 d_x(phi_x / phi)` on `phi != 0`.
#[pyfunction]
fn kdv_darboux(u: Scalar, phi: Scalar, x: Variable) -> PyResult<PyExpr> {
    p::solitons::kdv_darboux(&u.0, &phi.0, &x.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Returns the normalized spectral and temporal KdV seed residuals.
#[pyfunction]
fn kdv_seed_residuals(
    u: Scalar,
    phi: Scalar,
    eigenvalue: Scalar,
    x: Variable,
    t: Variable,
) -> PyResult<(PyExpr, PyExpr)> {
    let [spectral, temporal] =
        p::solitons::kdv_seed_residuals(&u.0, &phi.0, &eigenvalue.0, &x.0, &t.0)
            .map_err(symrs_error)?;
    Ok((PyExpr::from_expr(spectral), PyExpr::from_expr(temporal)))
}

/// Applies two Darboux steps using seeds for the same `u` at distinct eigenvalues.
#[pyfunction]
fn kdv_crum_two(u: Scalar, seeds: [Scalar; 2], x: Variable) -> PyResult<PyExpr> {
    let [first, second] = seeds;
    p::solitons::kdv_crum_two(&u.0, [&first.0, &second.0], &x.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Dresses the vacuum with a nonzero wave number and constant phase offset.
#[pyfunction]
fn kdv_one_soliton(k: Scalar, offset: Scalar, x: Variable, t: Variable) -> PyResult<PyKdvSoliton> {
    p::solitons::kdv_one_soliton(&k.0, &offset.0, &x.0, &t.0)
        .map(PyKdvSoliton)
        .map_err(symrs_error)
}

/// Dresses the vacuum twice using two real `(k, offset)` pairs.
#[pyfunction]
fn kdv_two_soliton(
    waves: [(Scalar, Scalar); 2],
    x: Variable,
    t: Variable,
) -> PyResult<PyKdvSoliton> {
    let [(k1, offset1), (k2, offset2)] = waves;
    p::solitons::kdv_two_soliton([(&k1.0, &offset1.0), (&k2.0, &offset2.0)], &x.0, &t.0)
        .map(PyKdvSoliton)
        .map_err(symrs_error)
}

/// Evaluates half the Hirota residual `(D_x D_t + D_x^4)(tau * tau)`.
#[pyfunction]
fn kdv_tau_residual(tau: Scalar, x: Variable, t: Variable) -> PyResult<PyExpr> {
    p::solitons::kdv_tau_residual(&tau.0, &x.0, &t.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Materializes the principal local lift of `q = tan(theta/4)` as `4 atan(q)`.
#[pyfunction]
fn sine_gordon_angle(q: Scalar) -> PyExpr {
    PyExpr::from_expr(p::solitons::sine_gordon_angle(&q.0))
}

/// Returns the quarter-angle tangent obtained by a Backlund step from the vacuum.
#[pyfunction]
fn sine_gordon_one_soliton_tangent(
    a: Scalar,
    offset: Scalar,
    x: Variable,
    t: Variable,
) -> PyResult<PyExpr> {
    p::solitons::sine_gordon_one_soliton_tangent(&a.0, &offset.0, &x.0, &t.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Superposes two Backlund images from a common seed in the quarter-angle chart.
#[pyfunction]
fn sine_gordon_bianchi(
    seed: Scalar,
    first: Scalar,
    second: Scalar,
    a: Scalar,
    b: Scalar,
) -> PyResult<PyExpr> {
    p::solitons::sine_gordon_bianchi(&seed.0, &first.0, &second.0, &a.0, &b.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Applies Bianchi superposition to two vacuum images specified by `(a, offset)`.
#[pyfunction]
fn sine_gordon_two_soliton_tangent(
    waves: [(Scalar, Scalar); 2],
    x: Variable,
    t: Variable,
) -> PyResult<PyExpr> {
    let [(a, offset1), (b, offset2)] = waves;
    p::solitons::sine_gordon_two_soliton_tangent(
        [(&a.0, &offset1.0), (&b.0, &offset2.0)],
        &x.0,
        &t.0,
    )
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Evaluates the normalized sine-Gordon residual with its chart denominator cleared.
#[pyfunction]
fn sine_gordon_residual(q: Scalar, x: Variable, t: Variable) -> PyResult<PyExpr> {
    p::solitons::sine_gordon_residual(&q.0, &x.0, &t.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Evaluates the normalized residuals of the sine-Gordon Backlund equations.
#[pyfunction]
fn sine_gordon_backlund_residuals(
    seed: Scalar,
    image: Scalar,
    a: Scalar,
    x: Variable,
    t: Variable,
) -> PyResult<(PyExpr, PyExpr)> {
    let [spatial, temporal] =
        p::solitons::sine_gordon_backlund_residuals(&seed.0, &image.0, &a.0, &x.0, &t.0)
            .map_err(symrs_error)?;
    Ok((PyExpr::from_expr(spatial), PyExpr::from_expr(temporal)))
}
