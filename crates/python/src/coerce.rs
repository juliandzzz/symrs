//! Exact Python input/output coercions and submodule registration helpers.

use std::borrow::Borrow;
use std::collections::HashSet;

use num_rational::BigRational;
use pyo3::Borrowed;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyIterator, PyString};
use symrs::{Expr, Polynomial, Symbol, SymbolicExprMatrix};

use crate::core::{PyExpr, parse};
pub(crate) use crate::support::{fraction, fractions};
use crate::support::{symrs_error, type_error};

pub(crate) type Rows = Vec<Vec<PyExpr>>;

/// Owns an exact scalar before Rust computation releases the GIL.
pub(crate) struct Scalar(pub(crate) Expr);

impl<'a, 'py> FromPyObject<'a, 'py> for Scalar {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        expr(&value).map(Self)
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

/// A single output is an expression, not an iterable of its AST children.
pub(crate) fn evaluator_outputs(values: &Bound<'_, PyAny>) -> PyResult<Vec<Expr>> {
    if let Some(output) = PyExpr::try_coerce_expr(values)? {
        return Ok(vec![output]);
    }
    items(values)?
        .map(|item| PyExpr::coerce_expr(&item?))
        .collect()
}

pub(crate) fn exprs(values: &Bound<'_, PyAny>) -> PyResult<Vec<Expr>> {
    items(values)?.map(|value| expr(&value?)).collect()
}

pub(crate) fn symbols(values: &Bound<'_, PyAny>) -> PyResult<Vec<Symbol>> {
    items(values)?
        .map(|value| PyExpr::coerce_symbol(&value?))
        .collect()
}

pub(crate) fn ensure_distinct_variables(variables: &[Symbol]) -> PyResult<HashSet<&Symbol>> {
    let mut seen = HashSet::with_capacity(variables.len());
    for variable in variables {
        if !seen.insert(variable) {
            return Err(PyValueError::new_err(format!(
                "duplicate variable {} in the declared order",
                variable.name()
            )));
        }
    }
    Ok(seen)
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

/// Integer or Fraction protocol (including exact rational Expr), never parsed text.
pub(crate) struct StrictRational(pub(crate) BigRational);

impl<'a, 'py> FromPyObject<'a, 'py> for StrictRational {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        PyExpr::coerce_rational(&value).map(Self)
    }
}

pub(crate) fn strict_rationals(values: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    values
        .try_iter()?
        .map(|value| PyExpr::coerce_rational(&value?))
        .collect()
}

pub(crate) fn minimal_polynomial_coefficients(
    values: &Bound<'_, PyAny>,
) -> PyResult<Vec<BigRational>> {
    values
        .try_iter()?
        .map(|value| {
            crate::support::try_rational(&value?)?.ok_or_else(|| {
                pyo3::exceptions::PyTypeError::new_err("expected int or fractions.Fraction")
            })
        })
        .collect()
}

/// Expression inputs, including parsed strings, must reduce to an unconditional rational.
pub(crate) struct ExprRational(pub(crate) BigRational);

impl<'a, 'py> FromPyObject<'a, 'py> for ExprRational {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        rational(&value).map(Self)
    }
}

pub(crate) fn into_rationals(values: Vec<ExprRational>) -> Vec<BigRational> {
    values.into_iter().map(|value| value.0).collect()
}

pub(crate) fn rational(value: &Bound<'_, PyAny>) -> PyResult<BigRational> {
    unconditional_rational(&expr(value)?)
        .ok_or_else(|| type_error(value, "an unconditional exact rational constant"))
}

pub(crate) fn expr_rational(value: &Expr) -> PyResult<BigRational> {
    unconditional_rational(value)
        .ok_or_else(|| PyValueError::new_err("expected an unconditional exact rational value"))
}

fn unconditional_rational(value: &Expr) -> Option<BigRational> {
    value
        .as_rational()
        .filter(|_| value.domain_conditions().is_empty())
        .cloned()
}

pub(crate) fn rationals(values: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    rational_items(items(values)?)
}

pub(crate) fn rational_items(values: Bound<'_, PyIterator>) -> PyResult<Vec<BigRational>> {
    values.map(|value| rational(&value?)).collect()
}

pub(crate) fn rational_rows(rows: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<BigRational>>> {
    items(rows)?.map(|row| rationals(&row?)).collect()
}

pub(crate) fn rational_slice(values: &[Bound<'_, PyAny>]) -> PyResult<Vec<BigRational>> {
    values.iter().map(rational).collect()
}

pub(crate) fn rational_slice_rows(
    rows: &[Vec<Bound<'_, PyAny>>],
) -> PyResult<Vec<Vec<BigRational>>> {
    rows.iter().map(|row| rational_slice(row)).collect()
}

pub(crate) fn rational_triple([x, y, z]: &[Bound<'_, PyAny>; 3]) -> PyResult<[BigRational; 3]> {
    Ok([rational(x)?, rational(y)?, rational(z)?])
}

pub(crate) fn expr_rationals(values: Vec<Scalar>) -> PyResult<Vec<BigRational>> {
    values
        .into_iter()
        .map(|value| expr_rational(&value.0))
        .collect()
}

pub(crate) fn expr_rational_rows(rows: Vec<Vec<Scalar>>) -> PyResult<Vec<Vec<BigRational>>> {
    rows.into_iter().map(expr_rationals).collect()
}

pub(crate) fn rational_coefficients(values: Vec<Scalar>) -> PyResult<Vec<BigRational>> {
    values
        .into_iter()
        .map(|value| {
            unconditional_rational(&value.0).ok_or_else(|| {
                PyValueError::new_err("expected an unconditional exact rational coefficient")
            })
        })
        .collect()
}

pub(crate) fn fraction_rows(
    py: Python<'_>,
    rows: impl IntoIterator<Item = impl IntoIterator<Item = impl Borrow<BigRational>>>,
) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    rows.into_iter().map(|row| fractions(py, row)).collect()
}

pub(crate) fn dense_fraction_rows(
    py: Python<'_>,
    matrix: &symrs_algebra::linear::normal_forms::DenseMatrix<BigRational>,
) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    let rows =
        (0..matrix.rows()).map(|row| (0..matrix.cols()).map(move |column| &matrix[(row, column)]));
    fraction_rows(py, rows)
}

pub(crate) fn wrap_exprs(values: impl IntoIterator<Item = Expr>) -> Vec<PyExpr> {
    values.into_iter().map(PyExpr::from_expr).collect()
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

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyTypeError;

    #[test]
    fn strict_and_expression_rationals_have_distinct_text_contracts() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let half = BigRational::new(1.into(), 2.into());
            let text = PyString::new(py, "1/2");
            assert_eq!(text.extract::<ExprRational>()?.0, half);
            assert!(
                text.extract::<StrictRational>()
                    .is_err_and(|e| e.is_instance_of::<PyTypeError>(py))
            );
            let value = Py::new(
                py,
                PyExpr::from_expr(Expr::from_rational(half.clone()).unwrap()),
            )?;
            assert_eq!(value.extract::<StrictRational>(py)?.0, half);
            assert_eq!(value.extract::<ExprRational>(py)?.0, half);
            let row = [half, BigRational::from_integer((-7).into())];
            let fractions = fractions(py, &row)?;
            let class = py.import("fractions")?.getattr("Fraction")?;
            for (value, expected) in fractions.iter().zip(row) {
                assert!(value.bind(py).is_instance(&class)?);
                assert_eq!(value.extract::<StrictRational>(py)?.0, expected);
            }
            Ok(())
        })
    }
}
