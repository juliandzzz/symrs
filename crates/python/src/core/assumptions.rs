//! Python conversion for symbol declarations and scoped assumptions.

use std::collections::BTreeMap;

use num_rational::BigRational;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::math::{SymbolAssumptionKind, declarations};
use symrs::{Assumptions, DomainCondition, Expr, Symbol};

use crate::core::expr::PyExpr;
use crate::support::{PyErrorMapping, symrs_error};

pub(crate) use symrs::math::declarations::{
    SymbolDeclarations, discharge_constant_conditions, format_condition,
    format_expr_with_conditions, preserve_source_conditions, simplify_conditions,
    simplify_conditions_with_assumptions, strip_symbol_declarations,
};

/// Native backing store for local sign and equality facts.
#[pyclass(subclass, name = "_Assumptions", module = "symrs")]
#[derive(Default)]
pub(crate) struct PyAssumptions {
    inner: Assumptions,
}

#[pymethods]
impl PyAssumptions {
    #[new]
    #[pyo3(signature = (parent=None))]
    fn new(parent: Option<&Self>) -> Self {
        Self {
            inner: parent.map(|facts| facts.inner.clone()).unwrap_or_default(),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (assumptions, predicate, left, right = None))]
fn _assume(
    assumptions: &mut PyAssumptions,
    predicate: &str,
    left: &Bound<'_, PyAny>,
    right: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let py = left.py();
    let left = PyExpr::coerce_expr(left)?;
    let right = right.map(PyExpr::coerce_expr).transpose()?;
    py.detach(|| declarations::assume(&mut assumptions.inner, predicate, &left, right.as_ref()))
        .map_err(PyErrorMapping::into_py_err)
}

#[pyfunction]
#[pyo3(signature = (assumptions, predicate, left, right = None))]
fn _assumption_decide(
    assumptions: &PyAssumptions,
    predicate: &str,
    left: &Bound<'_, PyAny>,
    right: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<bool>> {
    let py = left.py();
    let left = PyExpr::coerce_expr(left)?;
    let right = right.map(PyExpr::coerce_expr).transpose()?;
    py.detach(|| declarations::decide(&assumptions.inner, predicate, &left, right.as_ref()))
        .map_err(PyErrorMapping::into_py_err)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAssumptions>()?;
    module.add_function(wrap_pyfunction!(_assume, module)?)?;
    module.add_function(wrap_pyfunction!(_assumption_decide, module)?)?;
    module.add_function(wrap_pyfunction!(symbol, module)?)
}

#[pyfunction]
#[pyo3(signature = (name, **assumptions))]
fn symbol(name: &str, assumptions: Option<&Bound<'_, PyDict>>) -> PyResult<PyExpr> {
    let Some(assumptions) = assumptions else {
        return Ok(PyExpr::from_expr(Expr::symbol(name)));
    };
    let mut flags = Vec::with_capacity(assumptions.len());
    for (flag, truth) in assumptions.iter() {
        let flag: String = flag.extract()?;
        let kind = SymbolAssumptionKind::parse(&flag)
            .ok_or_else(|| PyTypeError::new_err(format!("unknown symbol assumption {flag:?}")))?;
        let truth: bool = truth.extract()?;
        flags.push((kind, truth));
    }
    assumptions
        .py()
        .detach(|| declarations::declared_symbol(name, flags))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

pub(crate) fn decide_property(expression: &Expr, name: &str) -> PyResult<Option<bool>> {
    declarations::decide_property(expression, name).map_err(symrs_error)
}

pub(crate) fn integer_proof(source: &Expr) -> PyResult<impl Fn(&Expr) -> bool> {
    declarations::integer_proof(source).map_err(symrs_error)
}

pub(crate) fn symbol_declarations<'a>(
    expressions: impl IntoIterator<Item = &'a [DomainCondition]>,
) -> PyResult<SymbolDeclarations> {
    declarations::symbol_declarations(expressions).map_err(symrs_error)
}

pub(crate) fn canonical_complex_heads(expression: &Expr) -> PyResult<Expr> {
    declarations::canonical_complex_heads(expression).map_err(symrs_error)
}

pub(crate) fn bridge_complex_heads(expression: &Expr) -> PyResult<Expr> {
    declarations::bridge_complex_heads(expression).map_err(symrs_error)
}

pub(crate) fn kernel_assumptions<'a>(
    supplied: Option<&PyAssumptions>,
    expressions: impl IntoIterator<Item = &'a Expr>,
) -> PyResult<Assumptions> {
    declarations::kernel_assumptions(supplied.map(|facts| &facts.inner), expressions)
        .map_err(symrs_error)
}

/// Keep both the transform and the guard proofs detached: either can run a Rayon GCD.
pub(crate) fn transform_with_assumptions(
    py: Python<'_>,
    source: &Expr,
    assumptions: Option<&PyAssumptions>,
    transform: fn(&Expr, Option<&Assumptions>) -> Expr,
) -> PyResult<Expr> {
    py.detach(|| {
        declarations::transform_with_assumptions(
            source,
            assumptions.map(|facts| &facts.inner),
            transform,
        )
    })
    .map_err(symrs_error)
}

pub(crate) fn simplify_with_assumptions(
    expr: &Expr,
    assumptions: Option<&PyAssumptions>,
) -> PyResult<Expr> {
    declarations::simplify_with_assumptions(expr, assumptions.map(|facts| &facts.inner))
        .map_err(symrs_error)
}

pub(crate) fn eval_real_sample(
    expression: &Expr,
    exact_bindings: BTreeMap<Symbol, BigRational>,
) -> PyResult<f64> {
    declarations::eval_real_sample(expression, exact_bindings).map_err(symrs_error)
}

pub(crate) fn parameter_assumptions(expr: &Expr, excluded: &Symbol) -> PyResult<Assumptions> {
    declarations::parameter_assumptions(expr, excluded).map_err(symrs_error)
}
