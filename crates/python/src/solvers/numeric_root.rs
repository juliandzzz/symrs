//! Bounded real Newton iteration using native differentiation and evaluation.

use std::collections::BTreeMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::{BinaryPrecision, Expr, HighPrecisionReal, Symbol, differentiate, evaluate_real};

use crate::core::PyExpr;
use crate::support::symrs_error;

const MAX_ITERATIONS: i64 = 10_000;
// Exactly represents every finite f64 start and iterate, including subnormals.
const WORK_PRECISION_BITS: u32 = f64::MANTISSA_DIGITS + f64::MIN_EXP.unsigned_abs();

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(nsolve, module)?)
}

/// Find a real root of an expression equal to zero or an Eq by Newton iteration from x0.
///
/// Uses the native real evaluator at a fixed precision that can represent
/// every finite binary64 input exactly. Binary64-only special functions are
/// not supported. Convergence requires a zero evaluated residual or both
/// |expr| <= tol and |Newton correction| <= tol * max(1, |x|). The iteration
/// cap counts Newton updates and must be between 1 and 10,000. Raises
/// ValueError for unsupported or undefined evaluations or nonconvergence.
#[pyfunction]
#[pyo3(signature = (expr, var, x0, tol = 1e-12, max_iter = 100))]
fn nsolve(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    x0: f64,
    tol: f64,
    max_iter: i64,
) -> PyResult<f64> {
    if !x0.is_finite() {
        return Err(PyValueError::new_err("x0 must be finite"));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(PyValueError::new_err("tol must be positive and finite"));
    }
    if !(1..=MAX_ITERATIONS).contains(&max_iter) {
        return Err(PyValueError::new_err(format!(
            "max_iter must be between 1 and {MAX_ITERATIONS}"
        )));
    }
    let py = expr.py();
    let expr = super::coerce_equation(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    py.detach(|| newton(&expr, &var, x0, tol, max_iter))
}

fn newton(expr: &Expr, var: &Symbol, mut x: f64, tol: f64, max_iter: i64) -> PyResult<f64> {
    let precision = BinaryPrecision::new(WORK_PRECISION_BITS).expect("valid work precision");
    let mut bindings = BTreeMap::from([(var.clone(), binding(x, precision)?)]);
    let mut value = real_f64(expr, &bindings, precision)?;
    if value == 0.0 {
        return Ok(x);
    }
    // Evaluate the source first: the native evaluator enforces depth and node
    // limits that are not part of formal differentiation.
    let derivative = differentiate(expr, var).map_err(symrs_error)?;
    for updates in 0..=max_iter {
        let slope = real_f64(&derivative, &bindings, precision)?;
        if slope == 0.0 {
            return Err(PyValueError::new_err(
                "Newton iteration encountered a zero derivative",
            ));
        }
        let correction = value / slope;
        if value.abs() <= tol && correction.abs() / x.abs().max(1.0) <= tol {
            return Ok(x);
        }
        if updates == max_iter {
            break;
        }
        let next = x - correction;
        if !next.is_finite() {
            return Err(PyValueError::new_err(
                "Newton iteration produced a non-finite iterate",
            ));
        }
        if next == x {
            return Err(PyValueError::new_err(
                "Newton iteration stagnated before convergence",
            ));
        }
        x = next;
        bindings.insert(var.clone(), binding(x, precision)?);
        value = real_f64(expr, &bindings, precision)?;
        if value == 0.0 {
            return Ok(x);
        }
    }
    Err(PyValueError::new_err(format!(
        "Newton iteration did not converge after {max_iter} updates"
    )))
}

fn binding(x: f64, precision: BinaryPrecision) -> PyResult<HighPrecisionReal> {
    HighPrecisionReal::from_f64(x, precision).map_err(symrs_error)
}

fn real_f64(
    expr: &Expr,
    bindings: &BTreeMap<Symbol, HighPrecisionReal>,
    precision: BinaryPrecision,
) -> PyResult<f64> {
    evaluate_real(expr, bindings, precision)
        .map_err(symrs_error)?
        .to_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| PyValueError::new_err("Newton evaluation produced a non-finite value"))
}
