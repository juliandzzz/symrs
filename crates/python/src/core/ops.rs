//! Module-level constructors and parsers.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use symrs::Expr;

use crate::core::expr::PyExpr;
use crate::core::parse::parse_equation;
use crate::support::{parse_source, symrs_error};

/// Selects the exact expression grammar used by `parse`.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseMode {
    Standard,
    Mathematica,
}

/// Parses text using the selected exact expression grammar.
#[pyfunction]
#[pyo3(signature = (text, mode = ParseMode::Standard))]
fn parse(py: Python<'_>, text: &str, mode: ParseMode) -> PyResult<PyExpr> {
    match mode {
        ParseMode::Standard => py.detach(|| parse_source(text)).map(PyExpr::from_expr),
        ParseMode::Mathematica => parse_mathematica(py, text),
    }
}

/// Parses exact Mathematica-style expressions without evaluating applications.
#[pyfunction]
fn parse_mathematica(py: Python<'_>, text: &str) -> PyResult<PyExpr> {
    py.detach(|| symrs::parse_expr_with(text, symrs::ParseOptions::mathematica()))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Parses the ergonomic grammar accepted by `E(...)`.
#[pyfunction]
fn _parse_equation(py: Python<'_>, source: &str) -> PyResult<PyExpr> {
    Ok(PyExpr::from_expr(super::programming::normalize(
        py,
        &py.detach(|| parse_equation(source))?,
    )?))
}

/// Creates an exact integer.
#[pyfunction]
pub fn integer(value: BigInt) -> PyExpr {
    PyExpr::from_expr(Expr::integer(value))
}

/// Creates an exact rational number.
#[pyfunction]
pub fn rational(numerator: BigInt, denominator: BigInt) -> PyResult<PyExpr> {
    Ok(PyExpr::from_expr(
        Expr::rational(numerator, denominator).map_err(symrs_error)?,
    ))
}

/// Raises an expression to an exact rational power.
#[pyfunction]
pub fn pow_rational(
    base: &Bound<'_, PyAny>,
    numerator: BigInt,
    denominator: BigInt,
) -> PyResult<PyExpr> {
    if denominator.is_zero() {
        return Err(PyValueError::new_err(
            "rational exponent denominator must be nonzero",
        ));
    }
    let base = PyExpr::coerce_expr(base)?;
    let exponent = BigRational::new(numerator, denominator);
    Ok(PyExpr::from_expr(
        Expr::pow_rational(base, exponent).map_err(symrs_error)?,
    ))
}

/// Constructs the real inverse hyperbolic tangent on -1 < x < 1.
#[pyfunction]
fn atanh(value: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(PyExpr::from_expr(Expr::arctanh(PyExpr::coerce_expr(
        value,
    )?)))
}

/// Creates an uninterpreted function application.
#[pyfunction]
#[pyo3(signature = (name, *args))]
pub fn func(py: Python<'_>, name: &str, args: &Bound<'_, PyTuple>) -> PyResult<PyExpr> {
    apply(py, &super::symbols::resolve_application(name), args)
}

#[pyfunction]
#[pyo3(signature = (head, *args))]
fn _apply_symbol(py: Python<'_>, head: &PyExpr, args: &Bound<'_, PyTuple>) -> PyResult<PyExpr> {
    let symbol = head
        .inner
        .as_symbol()
        .ok_or_else(|| PyValueError::new_err("expected a symbol as function head"))?;
    apply(py, symbol.name(), args)
}

fn apply(py: Python<'_>, name: &str, args: &Bound<'_, PyTuple>) -> PyResult<PyExpr> {
    let arguments = args
        .iter()
        .map(|argument| PyExpr::coerce_expr(&argument))
        .collect::<PyResult<Vec<_>>>()?;
    let expression = Expr::apply(name, arguments);
    Ok(PyExpr::from_expr(
        super::programming::normalize_application(py, &expression, name)?,
    ))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ParseMode>()?;
    module.add_function(wrap_pyfunction!(parse_mathematica, module)?)?;
    module.add_function(wrap_pyfunction!(parse, module)?)?;
    module.add_function(wrap_pyfunction!(_parse_equation, module)?)?;
    module.add_function(wrap_pyfunction!(integer, module)?)?;
    module.add_function(wrap_pyfunction!(rational, module)?)?;
    module.add_function(wrap_pyfunction!(pow_rational, module)?)?;
    module.add_function(wrap_pyfunction!(atanh, module)?)?;
    module.add_function(wrap_pyfunction!(_apply_symbol, module)?)?;
    module.add_function(wrap_pyfunction!(func, module)?)
}
