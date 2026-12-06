//! Exact Smith, Hermite, Jordan and rational canonical forms.
use crate::coerce::{Rows, Scalar, expr_rational, guarded_matrix_rows, matrix};
use crate::core::PyExpr;
use crate::support::symrs_error;
use num_bigint::BigInt;
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::Expr;
use symrs_algebra::linear::normal_forms::{self, DenseMatrix};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(smith_normal_form, module)?)?;
    module.add_function(wrap_pyfunction!(hermite_normal_form, module)?)?;
    module.add_function(wrap_pyfunction!(jordan_normal_form, module)?)?;
    module.add_function(wrap_pyfunction!(rational_canonical_form, module)?)?;
    Ok(())
}

#[pyfunction]
fn smith_normal_form(py: Python<'_>, matrix: IntRows) -> PyResult<(IntRows, IntRows, IntRows)> {
    let matrix = dense(matrix)?;
    let (form, left, right) = py
        .detach(|| normal_forms::integer_smith_form(&matrix))
        .map_err(symrs_error)?;
    Ok((rows(&form), rows(&left), rows(&right)))
}

#[pyfunction]
#[pyo3(signature = (matrix, *, column=false))]
fn hermite_normal_form(
    py: Python<'_>,
    matrix: IntRows,
    column: bool,
) -> PyResult<(IntRows, IntRows)> {
    let matrix = dense(matrix)?;
    let (form, transform) = py
        .detach(|| {
            if column {
                normal_forms::integer_column_hermite_form(&matrix)
            } else {
                normal_forms::integer_row_hermite_form(&matrix)
            }
        })
        .map_err(symrs_error)?;
    Ok((rows(&form), rows(&transform)))
}

#[pyfunction]
fn jordan_normal_form(py: Python<'_>, entries: Vec<Vec<Scalar>>) -> PyResult<(Rows, Rows)> {
    let input = matrix(entries)?;
    let (basis, form) = py.detach(|| input.jordan_form()).map_err(symrs_error)?;
    Ok((guarded_matrix_rows(&form)?, guarded_matrix_rows(&basis)?))
}

#[pyfunction]
fn rational_canonical_form(
    py: Python<'_>,
    matrix: Vec<Vec<Scalar>>,
) -> PyResult<(Rows, Rows, Rows)> {
    let input = dense(
        matrix
            .into_iter()
            .map(|row| row.into_iter().map(|v| expr_rational(&v.0)).collect())
            .collect::<PyResult<_>>()?,
    )?;
    let result = py
        .detach(|| normal_forms::rational_canonical_form(&input))
        .map_err(symrs_error)?;
    let convert = |matrix| {
        rows(matrix)
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|v| PyExpr::from_expr(Expr::from_normalized_rational(v)))
                    .collect()
            })
            .collect()
    };
    Ok((
        convert(&result.f),
        convert(&result.p),
        convert(&result.p_inv),
    ))
}

type IntRows = Vec<Vec<BigInt>>;

fn dense<T>(values: Vec<Vec<T>>) -> PyResult<DenseMatrix<T>> {
    let columns = values.first().map_or(0, Vec::len);
    if values.iter().any(|row| row.len() != columns) {
        return Err(PyValueError::new_err(
            "matrix rows must have the same length",
        ));
    }
    DenseMatrix::new(
        values.len(),
        columns,
        values.into_iter().flatten().collect(),
    )
    .map_err(symrs_error)
}

fn rows<T: Clone>(matrix: &DenseMatrix<T>) -> Vec<Vec<T>> {
    (0..matrix.rows())
        .map(|r| (0..matrix.cols()).map(|c| matrix[(r, c)].clone()).collect())
        .collect()
}
