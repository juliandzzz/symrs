//! Python access to exact integer solution families.

use pyo3::exceptions::PyNotImplementedError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs::math::solving::diophantine::solve_diophantine;

use crate::core::PyExpr;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(diophantine, module)?)
}

/// Solve an exact expression equal to zero or an Eq over unrestricted integers.
///
/// Only nonzero rational multiples of x^2 + y^2 - z^2 in exactly three
/// symbols are supported, in any coordinate order. Other equations, including
/// domain-restricted equations, raise NotImplementedError.
///
/// Return (variables, parameters, branches). The triples in branches follow
/// lexicographic variable order and use the same three unrestricted integer
/// parameters (m, n, k) in both branches. Their union includes all signs,
/// leg orders, scales, and solutions with a zero leg.
#[pyfunction]
fn diophantine(py: Python<'_>, equation: &Bound<'_, PyAny>) -> PyResult<Parameterization> {
    let equation = super::coerce_equation(equation)?;
    let family = py
        .detach(|| solve_diophantine(&equation))
        .map_err(|error| PyNotImplementedError::new_err(error.to_string()))?;
    let [first, second] = family.branches().clone();
    Ok((
        py_triple(family.variables().each_ref().map(Expr::symbol)),
        py_triple(family.parameters().each_ref().map(Expr::symbol)),
        (py_triple(first), py_triple(second)),
    ))
}

type ExprTriple = (PyExpr, PyExpr, PyExpr);
type Parameterization = (ExprTriple, ExprTriple, (ExprTriple, ExprTriple));

fn py_triple([x, y, z]: [Expr; 3]) -> ExprTriple {
    (
        PyExpr::from_expr(x),
        PyExpr::from_expr(y),
        PyExpr::from_expr(z),
    )
}
