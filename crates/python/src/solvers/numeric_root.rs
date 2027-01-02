//! Bounded real Newton iteration using native differentiation and evaluation.

use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::math::solving::equations::numeric_root::NewtonIteration;

use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(nsolve, module)?)
}

/// Find a real root of an expression equal to zero or an Eq by Newton iteration from x0.
///
/// Uses the native real evaluator at a fixed precision that can represent
/// every finite binary64 input exactly. Binary64-only special functions are
/// not supported. Convergence requires both |expr| <= tol and
/// |Newton correction| <= tol * max(1, |x|), compared at working precision.
/// A zero residual is rechecked at increasing precision before the iteration
/// accepts it as a root, so a nonzero value rounded to zero by fixed-point
/// underflow cannot terminate the iteration. The iteration cap counts Newton
/// updates and must be positive. Raises ValueError for unsupported
/// or undefined evaluations or nonconvergence.
#[pyfunction]
#[pyo3(signature = (expr, var, x0, tol = 1e-12, max_iter = 100))]
fn nsolve(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    x0: f64,
    tol: f64,
    max_iter: i64,
) -> PyResult<f64> {
    let iteration = NewtonIteration::new(x0, tol, max_iter).map_err(symrs_error)?;
    let py = expr.py();
    let expr = super::coerce_equation(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    py.detach(|| iteration.solve(&expr, &var))
        .map_err(symrs_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nsolve_accepts_the_largest_python_iteration_budget() {
        Python::initialize();
        Python::attach(|py| {
            let expr = Bound::new(py, PyExpr::from_expr(symrs::Expr::symbol("x"))).unwrap();
            assert_eq!(
                super::nsolve(expr.as_any(), expr.as_any(), 1.0, 1e-12, i64::MAX).unwrap(),
                0.0
            );
        });
    }
}
