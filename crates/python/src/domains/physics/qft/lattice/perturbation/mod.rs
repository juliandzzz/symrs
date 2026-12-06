//! Exact lattice perturbation theory and the scalar Watson integral.

use pyo3::prelude::*;
use symrs_qft::lattice::perturbation::{self, Matrix4, Momentum};

use crate::coerce::{Rows, Scalar, wrap_exprs};
use crate::core::PyExpr;
use crate::support::symrs_error;

mod fermion;
mod gauge;

use fermion::PyFermionAction;
pub(super) use gauge::PyGaugeAction;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGaugeAction>()?;
    module.add_class::<PyFermionAction>()?;
    module.add("MAX_FIFTH_EXTENT", perturbation::MAX_FIFTH_EXTENT)?;
    module.add_function(wrap_pyfunction!(sine_momentum, module)?)?;
    module.add_function(wrap_pyfunction!(hat_momentum, module)?)?;
    module.add_function(wrap_pyfunction!(watson_integral, module)?)?;
    module.add_function(wrap_pyfunction!(plaquette_u0, module)?)?;
    module.add_function(wrap_pyfunction!(wilson_plaquette_one_loop, module)?)?;
    module.add_function(wrap_pyfunction!(wilson_u0_one_loop, module)?)?;
    module.add_function(wrap_pyfunction!(lambda_ms_over_lattice, module)?)?;
    module.add_function(wrap_pyfunction!(one_loop_matching, module)?)?;
    Ok(())
}

/// Return the four exact fermion momentum components sin(spacing*p_mu)/spacing.
/// The momentum is dimensionless at the default unit spacing; otherwise use physical p.
#[pyfunction(signature = (momentum, spacing=Scalar(symrs::Expr::integer(1))), text_signature = "(momentum, spacing=1)")]
fn sine_momentum(momentum: Vec<Scalar>, spacing: Scalar) -> PyResult<Vec<PyExpr>> {
    perturbation::sine_momentum_at_spacing(&four_momentum(momentum)?, &spacing.0)
        .map(wrap_exprs)
        .map_err(symrs_error)
}

/// Return the four exact midpoint components 2*sin(spacing*p_mu/2)/spacing.
#[pyfunction(signature = (momentum, spacing=Scalar(symrs::Expr::integer(1))), text_signature = "(momentum, spacing=1)")]
fn hat_momentum(momentum: Vec<Scalar>, spacing: Scalar) -> PyResult<Vec<PyExpr>> {
    perturbation::hat_momentum_at_spacing(&four_momentum(momentum)?, &spacing.0)
        .map(wrap_exprs)
        .map_err(symrs_error)
}

/// Approximate the 4D scalar tadpole ∫ d⁴p/(2π)⁴ / (mass_squared + hat(p)²).
/// The domain is the Brillouin zone [-π, π]⁴; the result is a float, not an enclosure.
#[pyfunction(signature = (mass_squared=0.0))]
fn watson_integral(py: Python<'_>, mass_squared: f64) -> PyResult<f64> {
    py.detach(|| perturbation::watson_integral(mass_squared))
        .map_err(symrs_error)
}

/// Return the exact positive-branch mean link u0 = plaquette^(1/4) as an Expr.
/// The input is the normalized real plaquette expectation in [0, 1].
#[pyfunction]
fn plaquette_u0(plaquette: Scalar) -> PyResult<PyExpr> {
    perturbation::plaquette_u0(&plaquette.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Return the pure-gauge Wilson plaquette through O(g²) as an Expr.
/// In four dimensions this is 1 - g²*(N²-1)/(8*N), with beta = 2*N/g².
#[pyfunction]
fn wilson_plaquette_one_loop(colors: usize, coupling: Scalar) -> PyResult<PyExpr> {
    perturbation::wilson_plaquette_one_loop(colors, &coupling.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Return the strictly O(g²)-truncated Wilson mean link as an Expr.
/// This is 1 - g²*(N²-1)/(32*N), not the fourth root of a truncated series.
#[pyfunction]
fn wilson_u0_one_loop(colors: usize, coupling: Scalar) -> PyResult<PyExpr> {
    perturbation::wilson_u0_one_loop(colors, &coupling.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Return the Expr 1 + g²/(16π²) * (log_coefficient * log(log_argument) + finite_part).
/// The positive dimensionless log argument and signed coefficients must be provided
/// for the chosen regulator, observable, action and scheme; none are inferred.
#[pyfunction]
fn one_loop_matching(
    coupling: Scalar,
    log_coefficient: Scalar,
    log_argument: Scalar,
    finite_part: Scalar,
) -> PyResult<PyExpr> {
    perturbation::one_loop_matching(
        &coupling.0,
        &log_coefficient.0,
        &log_argument.0,
        &finite_part.0,
    )
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Return Λ_MSbar/Λ_lattice = exp(-l0/(2*b0)) as an exact Expr.
/// Supply b0 > 0 and the finite constant l0 in the convention
/// 1/g_MSbar² = 1/g_lattice² + 2*b0*log(a*mu) + l0 + O(g_lattice²).
#[pyfunction]
fn lambda_ms_over_lattice(l0: Scalar, b0: Scalar) -> PyResult<PyExpr> {
    perturbation::lambda_ms_over_lattice(&l0.0, &b0.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

fn four_momentum(momentum: Vec<Scalar>) -> PyResult<Momentum> {
    let momentum: [Scalar; 4] = momentum.try_into().map_err(|values: Vec<Scalar>| {
        symrs_error(format!(
            "momentum must have four components, got {}",
            values.len()
        ))
    })?;
    Ok(momentum.map(|component| component.0))
}

fn matrix4_rows(matrix: Matrix4) -> Rows {
    matrix.into_iter().map(wrap_exprs).collect()
}
