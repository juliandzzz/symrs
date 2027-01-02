//! Ordered, GIL-free bulk expression transformations.

use pyo3::prelude::*;
use rayon::prelude::*;
use symrs::{Expr, differentiate};

use crate::algebra::expand::expand_expression;
use crate::algebra::poly::factor_with_variable;
use crate::core::PyExpr;
use crate::core::assumptions::{PyAssumptions, simplify_with_assumptions};
use crate::support::symrs_error;

const PARALLEL_MIN_ITEMS: usize = 64;
const ITEMS_PER_TASK: usize = 16;

fn batch(
    py: Python<'_>,
    expressions: &Bound<'_, PyAny>,
    transform: impl Fn(&Expr) -> PyResult<Expr> + Send + Sync,
) -> PyResult<Vec<PyExpr>> {
    let expressions = expressions
        .try_iter()?
        .map(|value| PyExpr::coerce_expr(&value?))
        .collect::<PyResult<Vec<_>>>()?;
    let apply = |expression: &Expr| {
        symrs::check_cancelled().map_err(symrs_error)?;
        transform(expression)
    };
    py.detach(|| {
        let results = if expressions.len() < PARALLEL_MIN_ITEMS {
            expressions.iter().map(apply).collect::<Vec<_>>()
        } else {
            let active = symrs::ActiveCancellation::snapshot();
            expressions
                .par_iter()
                .with_min_len(ITEMS_PER_TASK)
                .map(|expression| active.enter(|| apply(expression)))
                .collect()
        };
        results
            .into_iter()
            .map(|result| result.map(PyExpr::from_expr))
            .collect()
    })
}

/// Differentiates each expression in input order with respect to a common variable.
#[pyfunction]
fn batch_diff(
    py: Python<'_>,
    expressions: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
) -> PyResult<Vec<PyExpr>> {
    let variable = PyExpr::coerce_symbol(variable)?;
    batch(py, expressions, |expr| {
        differentiate(expr, &variable).map_err(symrs_error)
    })
}

/// Expands each expression in input order.
#[pyfunction]
fn batch_expand(py: Python<'_>, expressions: &Bound<'_, PyAny>) -> PyResult<Vec<PyExpr>> {
    batch(py, expressions, expand_expression)
}

/// Simplifies each expression in input order under optional common assumptions.
#[pyfunction]
#[pyo3(signature = (expressions, assumptions = None))]
fn batch_simplify(
    py: Python<'_>,
    expressions: &Bound<'_, PyAny>,
    assumptions: Option<&PyAssumptions>,
) -> PyResult<Vec<PyExpr>> {
    batch(py, expressions, |expr| {
        simplify_with_assumptions(expr, assumptions)
    })
}

/// Factors each expression over Q, optionally in one declared variable.
#[pyfunction]
#[pyo3(signature = (expressions, variable = None))]
fn batch_factor(
    py: Python<'_>,
    expressions: &Bound<'_, PyAny>,
    variable: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<PyExpr>> {
    let variable = variable.map(PyExpr::coerce_symbol).transpose()?;
    batch(py, expressions, |expr| {
        factor_with_variable(expr, variable.as_ref())
    })
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(batch_diff, module)?)?;
    module.add_function(wrap_pyfunction!(batch_expand, module)?)?;
    module.add_function(wrap_pyfunction!(batch_simplify, module)?)?;
    module.add_function(wrap_pyfunction!(batch_factor, module)?)
}
