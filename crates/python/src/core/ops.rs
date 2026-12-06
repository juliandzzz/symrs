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

/// Selects the exact expression grammar used by `parse_expr`.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseMode {
    Standard,
    Mathematica,
}

/// Parses text using the selected exact expression grammar.
#[pyfunction]
#[pyo3(signature = (text, mode = ParseMode::Standard))]
fn parse_expr(text: &str, mode: ParseMode) -> PyResult<PyExpr> {
    let mode = match mode {
        ParseMode::Standard => symrs::ParseMode::Standard,
        ParseMode::Mathematica => symrs::ParseMode::Mathematica,
    };
    symrs::parse_expr_with_mode(text, mode)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Parses exact Mathematica-style expressions without evaluating applications.
#[pyfunction]
fn parse_mathematica(text: &str) -> PyResult<PyExpr> {
    symrs::parse_mathematica(text)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Parses the conservative exact expression grammar.
#[pyfunction]
pub fn parse(source: &str) -> PyResult<PyExpr> {
    Ok(PyExpr::from_expr(parse_source(source)?))
}

/// Parses the ergonomic grammar accepted by `E(...)`.
#[pyfunction]
pub fn parse_ergonomic(py: Python<'_>, source: &str) -> PyResult<PyExpr> {
    Ok(PyExpr::from_expr(super::programming::normalize(
        py,
        &parse_equation(source)?,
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
    module.add_function(wrap_pyfunction!(parse_expr, module)?)?;
    module.add_function(wrap_pyfunction!(parse_mathematica, module)?)?;
    module.add_function(wrap_pyfunction!(parse, module)?)?;
    module.add_function(wrap_pyfunction!(parse_ergonomic, module)?)?;
    module.add_function(wrap_pyfunction!(integer, module)?)?;
    module.add_function(wrap_pyfunction!(rational, module)?)?;
    module.add_function(wrap_pyfunction!(pow_rational, module)?)?;
    module.add_function(wrap_pyfunction!(atanh, module)?)?;
    module.add_function(wrap_pyfunction!(_apply_symbol, module)?)?;
    module.add_function(wrap_pyfunction!(func, module)?)
}
