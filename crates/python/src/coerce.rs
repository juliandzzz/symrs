//! Exact Python input/output coercions and submodule registration helpers.

use num_rational::BigRational;
use pyo3::Borrowed;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyIterator, PyString};
use symrs::{Expr, Polynomial, Symbol, SymbolicExprMatrix};

use crate::core::{PyExpr, parse};
use crate::support::{symrs_error, type_error};

pub(crate) type Rows = Vec<Vec<PyExpr>>;

/// Owns an exact scalar before Rust computation releases the GIL.
pub(crate) struct Scalar(pub(crate) Expr);

impl<'a, 'py> FromPyObject<'a, 'py> for Scalar {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(text) = value.cast::<PyString>() {
            return parse::parse(&text.extract::<String>()?).map(Self);
        }
        PyExpr::coerce_expr(&value).map(Self)
    }
}

/// Owns a symbol before Rust computation releases the GIL.
pub(crate) struct Variable(pub(crate) Symbol);

impl<'a, 'py> FromPyObject<'a, 'py> for Variable {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        PyExpr::coerce_symbol(&value).map(Self)
    }
}

pub(crate) fn register_submodule(
    parent: &Bound<'_, PyModule>,
    name: &str,
    populate: fn(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let child = PyModule::new(parent.py(), name)?;
    populate(&child)?;
    parent.add_submodule(&child)
}

pub(crate) fn expr(value: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if value.is_instance_of::<PyString>() {
        parse::parse(&value.extract::<String>()?)
    } else {
        PyExpr::coerce_expr(value)
    }
}

pub(crate) fn exprs(values: &Bound<'_, PyAny>) -> PyResult<Vec<Expr>> {
    items(values)?.map(|value| expr(&value?)).collect()
}

pub(crate) fn symbols(values: &Bound<'_, PyAny>) -> PyResult<Vec<Symbol>> {
    items(values)?
        .map(|value| PyExpr::coerce_symbol(&value?))
        .collect()
}

pub(crate) fn polynomial(value: &Bound<'_, PyAny>) -> PyResult<Polynomial> {
    let expression = expr(value)?;
    value
        .py()
        .detach(|| Polynomial::from_expr(&expression))
        .map_err(symrs_error)
}

pub(crate) fn polynomials(values: &Bound<'_, PyAny>) -> PyResult<Vec<Polynomial>> {
    let expressions = exprs(values)?;
    values
        .py()
        .detach(|| {
            expressions
                .iter()
                .map(Polynomial::from_expr)
                .collect::<Result<_, _>>()
        })
        .map_err(symrs_error)
}

pub(crate) fn rational(value: &Bound<'_, PyAny>) -> PyResult<BigRational> {
    let expression = expr(value)?;
    expression
        .as_rational()
        .filter(|_| expression.domain_conditions().is_empty())
        .cloned()
        .ok_or_else(|| type_error(value, "an unconditional exact rational constant"))
}

pub(crate) fn expr_rational(value: &Expr) -> PyResult<BigRational> {
    value
        .as_rational()
        .cloned()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("expected an exact rational value"))
}

pub(crate) fn wrap_exprs(values: impl IntoIterator<Item = Expr>) -> Vec<PyExpr> {
    values.into_iter().map(PyExpr::from_expr).collect()
}

pub(crate) fn fraction(py: Python<'_>, value: &BigRational) -> PyResult<Py<PyAny>> {
    let constructor = py.import("fractions")?.getattr("Fraction")?;
    Ok(constructor
        .call1((value.numer().clone(), value.denom().clone()))?
        .unbind())
}

pub(crate) fn items<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyIterator>> {
    if value.is_instance_of::<PyString>()
        || value.is_instance_of::<PyBytes>()
        || value.is_instance_of::<PyByteArray>()
    {
        return Err(type_error(value, "a non-text iterable"));
    }
    value.try_iter()
}

pub(crate) fn matrix(rows: Vec<Vec<Scalar>>) -> PyResult<SymbolicExprMatrix> {
    SymbolicExprMatrix::from_rows(rows.into_iter().map(scalars).collect()).map_err(symrs_error)
}

pub(crate) fn matrix_rows(matrix: &SymbolicExprMatrix) -> PyResult<Rows> {
    (0..matrix.rows())
        .map(|r| {
            (0..matrix.columns())
                .map(|c| {
                    matrix
                        .entry(r, c)
                        .map(PyExpr::from_expr)
                        .map_err(symrs_error)
                })
                .collect()
        })
        .collect()
}

pub(crate) fn guarded_matrix_rows(matrix: &SymbolicExprMatrix) -> PyResult<Rows> {
    let mut rows = matrix_rows(matrix)?;
    let conditions = matrix.domain_conditions();
    if !conditions.is_empty() {
        for entry in rows.iter_mut().flatten() {
            entry.inner = entry.inner.with_conditions(conditions.iter().cloned());
        }
    }
    Ok(rows)
}

pub(crate) fn scalars(values: Vec<Scalar>) -> Vec<Expr> {
    values.into_iter().map(|value| value.0).collect()
}

pub(crate) fn variables(values: Vec<Variable>) -> Vec<Symbol> {
    values.into_iter().map(|value| value.0).collect()
}

pub(crate) fn expressions(values: impl IntoIterator<Item = Expr>) -> Vec<PyExpr> {
    values.into_iter().map(PyExpr::from_expr).collect()
}
