//! Matrix constructors and interoperability with concrete SymPy matrices.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyIterator, PyList, PyString, PyTuple};
use symrs::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
};

use super::PyMatrix;
use crate::core::PyExpr;
use crate::support::{symrs_error, type_error};

#[pymethods]
impl PyMatrix {
    /// Constructs a matrix from rectangular nested rows of exact scalars.
    #[new]
    fn new(rows: &Bound<'_, PyAny>) -> PyResult<Self> {
        let limits = SymbolicMatrixLimits::default();
        let mut values = Vec::new();
        let mut total = 0;
        for row in row_iter(rows)? {
            let row = row?;
            check_bound(
                values.len() + 1,
                limits.max_rows,
                SymbolicMatrixResource::Rows,
            )?;
            let mut entries = Vec::new();
            for entry in row_iter(&row)? {
                let entry = entry?;
                check_bound(
                    entries.len() + 1,
                    limits.max_columns,
                    SymbolicMatrixResource::Columns,
                )?;
                total += 1;
                check_bound(
                    total,
                    limits.max_input_entries,
                    SymbolicMatrixResource::InputEntries,
                )?;
                entries.push(PyExpr::coerce_expr(&entry)?);
            }
            values.push(entries);
        }
        rows.py()
            .detach(move || Self::from_result(SymbolicExprMatrix::from_rows(values)))
    }

    /// Creates an all-zero matrix; omitting cols creates a square matrix.
    #[staticmethod]
    #[pyo3(signature = (rows, cols=None))]
    fn zeros(rows: isize, cols: Option<isize>) -> PyResult<Self> {
        let cols = cols.unwrap_or(rows);
        Self::from_result(SymbolicExprMatrix::zeros(
            dimension(rows)?,
            dimension(cols)?,
        ))
    }

    /// Creates the identity matrix of the given order.
    #[staticmethod]
    fn eye(size: isize) -> PyResult<Self> {
        Self::from_result(SymbolicExprMatrix::identity(dimension(size)?))
    }

    /// Alias for eye.
    #[staticmethod]
    fn identity(size: isize) -> PyResult<Self> {
        Self::eye(size)
    }

    /// Creates a square matrix with the given scalars on its diagonal.
    #[staticmethod]
    #[pyo3(signature = (*values))]
    fn diag(values: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let size = values.len();
        check_shape(size, size)?;
        let entries = values
            .iter()
            .enumerate()
            .map(|(index, value)| Ok((index, index, PyExpr::coerce_expr(&value)?)))
            .collect::<PyResult<Vec<_>>>()?;
        values.py().detach(move || {
            Self::from_result(SymbolicExprMatrix::from_triplets(size, size, entries))
        })
    }

    /// Converts the entries to a SymPy Matrix. Matrix-wide domain restrictions are not exported.
    fn to_sympy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let sympy = py.import("sympy")?;
        let bridge = py.import("symrs.sympy_bridge")?.getattr("to_sympy")?;
        let (rows, cols) = self.shape();
        let zero = sympy.getattr("S")?.getattr("Zero")?;
        let entries = PyList::new(py, (0..rows * cols).map(|_| &zero))?;
        for (row, col, entry) in self.inner.iter_stored() {
            let value = bridge.call1((PyExpr::from_expr(entry.clone()),))?;
            entries.set_item(row * cols + col, value)?;
        }
        sympy.getattr("Matrix")?.call1((rows, cols, entries))
    }

    /// Converts a concrete SymPy matrix with supported exact scalar entries.
    #[staticmethod]
    fn from_sympy(source: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = source.py();
        let sympy = py.import("sympy")?;
        if !source.is_instance(&sympy.getattr("MatrixBase")?)? {
            return Err(type_error(source, "a concrete SymPy matrix"));
        }
        let (rows, cols) = source.getattr("shape")?.extract()?;
        check_shape(rows, cols)?;
        let entries = source.call_method0("todok")?.cast_into::<PyDict>()?;
        check_bound(
            entries.len(),
            SymbolicMatrixLimits::default().max_input_entries,
            SymbolicMatrixResource::InputEntries,
        )?;
        let bridge = py.import("symrs.sympy_bridge")?.getattr("from_sympy")?;
        let mut triplets = Vec::with_capacity(entries.len());
        // Convert a snapshot: scalar conversion can execute arbitrary Python code.
        for item in entries.items().iter() {
            let ((row, col), value): ((usize, usize), Bound<'_, PyAny>) = item.extract()?;
            let converted = bridge.call1((value,))?.cast_into::<PyExpr>()?;
            triplets.push((row, col, converted.borrow().inner.clone()));
        }
        py.detach(move || {
            Self::from_result(SymbolicExprMatrix::from_triplets(rows, cols, triplets))
        })
    }
}

fn check_bound(count: usize, limit: usize, resource: SymbolicMatrixResource) -> PyResult<()> {
    if count > limit {
        return Err(symrs_error(SymbolicMatrixError::ResourceLimit {
            resource,
            limit,
        }));
    }
    Ok(())
}

fn check_shape(rows: usize, cols: usize) -> PyResult<()> {
    let limits = SymbolicMatrixLimits::default();
    check_bound(rows, limits.max_rows, SymbolicMatrixResource::Rows)?;
    check_bound(cols, limits.max_columns, SymbolicMatrixResource::Columns)
}

fn row_iter<'py>(object: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyIterator>> {
    if object.is_instance_of::<PyString>()
        || object.is_instance_of::<PyBytes>()
        || object.is_instance_of::<PyByteArray>()
    {
        return Err(type_error(object, "a row iterable, not text or bytes"));
    }
    object.try_iter()
}

fn dimension(value: isize) -> PyResult<usize> {
    usize::try_from(value)
        .map_err(|_| PyValueError::new_err("matrix dimensions must be nonnegative"))
}
