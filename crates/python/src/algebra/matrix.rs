//! Exact, bounded symbolic matrices for Python.

use std::collections::{HashMap, hash_map::Entry};

use num_bigint::BigInt;
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyInt, PyIterator, PyList, PySlice, PyString, PyTuple,
};
use symrs::math::{
    RationalFunctionError, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
};
use symrs::{Assumptions, Expr, ExprView, Symbol, SymbolicExprMatrix, simplify_full};

use crate::core::assumptions::{
    PyAssumptions, kernel_assumptions, simplify_conditions_with_assumptions,
};
use crate::core::{PyExpr, latex};
use crate::display::budget::Value;
use crate::support::{simplify_expression, symrs_error, type_error};

/// Characteristic indeterminate used by `eigenvalues` when the caller supplies none.
const DEFAULT_EIGENVALUE_SYMBOL: &str = "__cas_lambda";

/// An immutable matrix of exact symbolic expressions.
#[pyclass(frozen, name = "Matrix", module = "symrs")]
pub(crate) struct PyMatrix {
    inner: SymbolicExprMatrix,
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMatrix>()
}

impl PyMatrix {
    pub(crate) fn symbolic(&self) -> &SymbolicExprMatrix {
        &self.inner
    }
}

#[pymethods]
impl PyMatrix {
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.inner.shape()
    }

    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows()
    }

    #[getter]
    fn cols(&self) -> usize {
        self.inner.columns()
    }

    /// Returns one entry by `(row, col)` or flat index, or a submatrix by slice indexing.
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let (rows, cols) = self.shape();
        if let Ok(tuple) = key.cast::<PyTuple>() {
            if tuple.len() != 2 {
                return Err(PyIndexError::new_err(
                    "matrix tuple index must have length 2",
                ));
            }
            let row_key = tuple.get_item(0)?;
            let col_key = tuple.get_item(1)?;
            let row_is_slice = row_key.is_instance_of::<PySlice>();
            let col_is_slice = col_key.is_instance_of::<PySlice>();
            if !row_is_slice && !col_is_slice {
                let row = normalize_index(row_key.extract()?, rows)?;
                let col = normalize_index(col_key.extract()?, cols)?;
                let entry = self.inner.entry(row, col).map_err(symrs_error)?;
                return Ok(Py::new(py, PyExpr::from_expr(entry))?.into_any());
            }
            let row_indices = extract_axis_indices(&row_key, rows)?;
            let col_indices = extract_axis_indices(&col_key, cols)?;
            let sub = slice_matrix(&self.inner, &row_indices, &col_indices)?;
            return Ok(Py::new(py, Self { inner: sub })?.into_any());
        }
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| PyOverflowError::new_err("matrix size overflow"))?;
        if let Ok(slice) = key.cast::<PySlice>() {
            let indices = slice_indices(slice, len)?;
            let mut items = Vec::with_capacity(indices.len());
            for idx in indices {
                let entry = self
                    .inner
                    .entry(idx / cols, idx % cols)
                    .map_err(symrs_error)?;
                items.push(PyExpr::from_expr(entry));
            }
            return Ok(items.into_pyobject(py)?.into_any().unbind());
        }
        let index = normalize_index(key.extract()?, len)?;
        let entry = self
            .inner
            .entry(index / cols, index % cols)
            .map_err(symrs_error)?;
        Ok(Py::new(py, PyExpr::from_expr(entry))?.into_any())
    }

    /// Returns the selected row as a one-row matrix.
    fn row(&self, py: Python<'_>, index: isize) -> PyResult<Self> {
        let index = normalize_index(index, self.rows())?;
        py.detach(|| {
            let selector =
                SymbolicExprMatrix::from_triplets(1, self.rows(), [(0, index, Expr::integer(1))])
                    .map_err(symrs_error)?;
            Self::from_result(selector.mul(&self.inner))
        })
    }

    /// Returns the selected column as a one-column matrix.
    fn col(&self, py: Python<'_>, index: isize) -> PyResult<Self> {
        let index = normalize_index(index, self.cols())?;
        py.detach(|| {
            let selector =
                SymbolicExprMatrix::from_triplets(self.cols(), 1, [(index, 0, Expr::integer(1))])
                    .map_err(symrs_error)?;
            Self::from_result(self.inner.mul(&selector))
        })
    }

    /// Returns the scalar entries as nested lists in row-major order.
    fn to_list(&self) -> PyResult<Vec<Vec<PyExpr>>> {
        check_dense_size(self.rows(), self.cols())?;
        let zero = Expr::integer(0);
        Ok((0..self.rows())
            .map(|row| {
                (0..self.cols())
                    .map(|col| PyExpr::from_expr(self.inner.get(row, col).unwrap_or(&zero).clone()))
                    .collect()
            })
            .collect())
    }

    /// Renders the matrix as a LaTeX `bmatrix` environment.
    fn to_latex(&self) -> PyResult<String> {
        check_dense_size(self.rows(), self.cols())?;
        Ok(latex::matrix_latex(&self.inner))
    }

    /// Complete LaTeX source, independent of the notebook display budget.
    fn latex(&self) -> PyResult<String> {
        self.to_latex()
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        Value::Matrix(&self.inner).latex(|| self.to_latex())
    }

    fn _repr_html_(&self) -> Option<String> {
        Value::Matrix(&self.inner).html()
    }

    fn _display_size(&self) -> Option<usize> {
        Value::Matrix(&self.inner).size()
    }

    fn __str__(&self) -> PyResult<String> {
        check_dense_size(self.rows(), self.cols())?;
        let zero = Expr::integer(0);
        let rows = (0..self.rows())
            .map(|row| {
                let cols = (0..self.cols())
                    .map(|col| self.inner.get(row, col).unwrap_or(&zero).to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("[{cols}]")
            })
            .collect::<Vec<_>>()
            .join(", ");
        Ok(format!("Matrix([{rows}])"))
    }

    fn __repr__(&self) -> PyResult<String> {
        Value::Matrix(&self.inner).repr(|| self.__str__())
    }

    /// Returns the trace of a square matrix, with its domain restrictions.
    fn trace(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.inner
                .trace()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn __add__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(matrix) = other.cast::<Self>() {
            let other_inner = matrix.borrow().inner.clone();
            let sum = py.detach(move || Self::from_result(self.inner.add(&other_inner)))?;
            return Ok(Py::new(py, sum)?.into_any());
        }
        if is_zero_int(other) {
            return Ok(Py::new(
                py,
                Self {
                    inner: self.inner.clone(),
                },
            )?
            .into_any());
        }
        Ok(py.NotImplemented())
    }

    fn __radd__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if is_zero_int(other) {
            return Ok(Py::new(
                py,
                Self {
                    inner: self.inner.clone(),
                },
            )?
            .into_any());
        }
        Ok(py.NotImplemented())
    }

    fn __sub__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| {
            let negated = other.scale(Expr::integer(-1)).map_err(symrs_error)?;
            Self::from_result(self.inner.add(&negated))
        })
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(matrix) = other.cast::<Self>() {
            let py = other.py();
            return Ok(Py::new(py, self.__matmul__(py, &matrix.borrow())?)?.into_any());
        }
        self.__rmul__(other)
    }

    fn __rmul__(&self, scalar: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = scalar.py();
        let Some(value) = PyExpr::try_coerce_expr(scalar)? else {
            return Ok(py.NotImplemented());
        };
        let scaled = py.detach(move || Self::from_result(self.scale(value)))?;
        Ok(Py::new(py, scaled)?.into_any())
    }

    fn __truediv__(&self, scalar: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = scalar.py();
        let Some(value) = PyExpr::try_coerce_expr(scalar)? else {
            return Ok(py.NotImplemented());
        };
        let reciprocal = Expr::pow(value, -1).map_err(symrs_error)?;
        let scaled = py.detach(move || Self::from_result(self.scale(reciprocal)))?;
        Ok(Py::new(py, scaled)?.into_any())
    }

    fn __matmul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.inner.mul(&other.inner)))
    }

    /// Raises a square matrix to an integer power. Negative powers require an inverse.
    fn __pow__(
        &self,
        py: Python<'_>,
        exponent: BigInt,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "modular matrix exponentiation is not supported",
            ));
        }
        let limits = SymbolicMatrixLimits::default();
        py.detach(move || Self::from_result(self.inner.pow_with_limits(exponent, limits)))
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.scale(Expr::integer(-1))))
    }

    #[getter(T)]
    fn transposed(&self, py: Python<'_>) -> PyResult<Self> {
        self.transpose(py)
    }

    fn transpose(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.inner.transpose()))
    }

    /// Computes the determinant over rational functions with exact algebraic coefficients.
    #[pyo3(signature = (max_dimension = None))]
    fn determinant(&self, py: Python<'_>, max_dimension: Option<usize>) -> PyResult<PyExpr> {
        let mut limits = SymbolicMatrixLimits::default();
        if let Some(limit) = max_dimension {
            limits = limits.with_max_determinant_dimension(limit);
        }
        py.detach(move || {
            self.inner
                .determinant_with_limits(limits)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Returns the exact determinant truncated modulo `variable**order` at zero.
    fn determinant_jet(&self, variable: &Bound<'_, PyAny>, order: usize) -> PyResult<PyExpr> {
        let symbol = PyExpr::coerce_symbol(variable)?;
        variable.py().detach(move || {
            self.inner
                .determinant_jet(&symbol, order)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Returns det(variable * identity - self) for a fresh variable. Entries may be
    /// rational functions with algebraic coefficients such as I and sqrt(3).
    #[pyo3(signature = (variable, max_dimension = None))]
    fn charpoly(
        &self,
        variable: &Bound<'_, PyAny>,
        max_dimension: Option<usize>,
    ) -> PyResult<PyExpr> {
        let symbol = PyExpr::coerce_symbol(variable)?;
        let mut limits = SymbolicMatrixLimits::default();
        if let Some(limit) = max_dimension {
            limits = limits.with_max_determinant_dimension(limit);
        }
        variable.py().detach(move || {
            self.inner
                .characteristic_polynomial_with_limits(&symbol, limits)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Returns the RREF and zero-based pivot columns over the rational function field
    /// generated by the parameters and algebraic constants in the matrix.
    fn rref<'py>(&self, py: Python<'py>) -> PyResult<(Self, Bound<'py, PyTuple>)> {
        let (matrix, pivots) = py.detach(|| -> PyResult<_> {
            let reduced = self.inner.rref().map_err(symrs_error)?;
            let pivots = reduced.pivot_columns().to_vec();
            Ok((
                Self {
                    inner: reduced.into_matrix(),
                },
                pivots,
            ))
        })?;
        Ok((matrix, PyTuple::new(py, pivots)?))
    }

    /// Returns the generic rank over rational functions with algebraic coefficients.
    fn rank(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.inner.rank().map_err(symrs_error))
    }

    /// Inverts a rational function matrix with algebraic coefficients on its nonsingular domain.
    fn inverse(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.inner.inverse()))
    }

    /// Returns the cofactor transpose over rational functions with algebraic coefficients.
    fn adjugate(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.inner.adjugate()))
    }

    /// Returns a generic nullspace basis as column matrices. Entries may be rational
    /// functions with algebraic coefficients.
    fn nullspace(&self, py: Python<'_>) -> PyResult<Vec<Self>> {
        py.detach(|| {
            self.inner
                .nullspace()
                .map(|basis| basis.into_iter().map(|inner| Self { inner }).collect())
                .map_err(symrs_error)
        })
    }

    /// Solves self @ x = rhs over the common rational function field of both matrices,
    /// including algebraic coefficients. The solution must be unique.
    fn solve(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.inner.solve(&rhs.inner)))
    }

    /// Returns `(L, U, permutation)` where reordering the rows yields `L @ U`.
    /// Row `i` of the permuted matrix comes from zero-based row `permutation[i]`.
    fn lu<'py>(&self, py: Python<'py>) -> PyResult<(Self, Self, Bound<'py, PyTuple>)> {
        let (lower, upper, permutation) =
            py.detach(|| self.inner.lu_decomposition().map_err(symrs_error))?;
        Ok((lower.into(), upper.into(), PyTuple::new(py, permutation)?))
    }

    /// Returns exact thin `(Q, R)` over the reals, with `self = Q @ R`.
    fn qr(&self, py: Python<'_>) -> PyResult<(Self, Self)> {
        let (q, r) = py.detach(|| self.inner.qr_decomposition().map_err(symrs_error))?;
        Ok((q.into(), r.into()))
    }

    /// Returns exact thin `(U, S, V)` for a rational matrix, with `self = U @ S @ V.T`.
    fn svd(&self, py: Python<'_>) -> PyResult<(Self, Self, Self)> {
        let (u, s, v) = py.detach(|| {
            self.inner
                .singular_value_decomposition()
                .map_err(symrs_error)
        })?;
        Ok((u.into(), s.into(), v.into()))
    }

    /// Returns the lower triangular factor `L` of a real symmetric positive definite matrix.
    /// The original matrix equals `L @ L.T`.
    fn cholesky(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.inner.cholesky_decomposition()))
    }

    /// Returns `(U, S, V)` over the integers, with `U @ self @ V = S`.
    fn smith_normal_form(&self, py: Python<'_>) -> PyResult<(Self, Self, Self)> {
        let (u, s, v) = py.detach(|| self.inner.smith_normal_form_int().map_err(symrs_error))?;
        Ok((u.into(), s.into(), v.into()))
    }

    /// Returns `(P, J)` with `self @ P = P @ J`, retaining any restrictions for nonsingular `P`.
    fn jordan_form(&self, py: Python<'_>) -> PyResult<(Self, Self)> {
        let (p, j) = py.detach(|| self.inner.jordan_form().map_err(symrs_error))?;
        Ok((p.into(), j.into()))
    }

    /// Returns `exp(param * self)` for a fresh symbolic parameter, or `exp(self)`.
    #[pyo3(signature = (param=None))]
    fn exp(&self, py: Python<'_>, param: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let param = param.map(PyExpr::coerce_symbol).transpose()?;
        py.detach(|| Self::from_result(self.inner.matrix_exp(param.as_ref())))
    }

    /// Returns the exact logarithm of a unipotent rational-function matrix.
    fn log(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.inner.matrix_log()))
    }

    /// Returns exact eigenvalues mapped to their algebraic multiplicities.
    ///
    /// `var` names the characteristic indeterminate and must not occur in the
    /// matrix; it defaults to the internal symbol `__cas_lambda`.
    #[pyo3(signature = (var=None))]
    fn eigenvalues<'py>(
        &self,
        py: Python<'py>,
        var: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let variable = match var {
            Some(value) => PyExpr::coerce_symbol(value)?,
            None => Symbol::new(DEFAULT_EIGENVALUE_SYMBOL),
        };
        let roots = py.detach(move || self.inner.eigenvalues(&variable).map_err(symrs_error))?;
        let result = PyDict::new(py);
        for (root, multiplicity) in roots {
            result.set_item(PyExpr::from_expr(root), multiplicity)?;
        }
        Ok(result)
    }

    /// Returns `(eigenvalue, algebraic multiplicity, basis)` triples, with a list of column matrices for each basis.
    fn eigenvects(&self, py: Python<'_>) -> PyResult<Vec<(PyExpr, usize, Vec<Self>)>> {
        py.detach(|| {
            self.inner
                .eigenvectors()
                .map(|spaces| {
                    spaces
                        .into_iter()
                        .map(|(root, multiplicity, basis)| {
                            (
                                PyExpr::from_expr(root),
                                multiplicity,
                                basis.into_iter().map(Self::from).collect(),
                            )
                        })
                        .collect()
                })
                .map_err(symrs_error)
        })
    }
}

impl PyMatrix {
    fn from_result(result: Result<SymbolicExprMatrix, SymbolicMatrixError>) -> PyResult<Self> {
        result.map(Self::from).map_err(symrs_error)
    }

    fn map_polynomial_entries(&self, transform: fn(&Expr) -> PyResult<Expr>) -> PyResult<Self> {
        // Precompute each distinct scalar once. The matrix kernel also maps a
        // guarded zero for implicit entries; these transforms preserve zero.
        let mut values = HashMap::new();
        for (_, _, entry) in self.inner.iter_stored() {
            if let Entry::Vacant(slot) = values.entry(entry) {
                slot.insert(transform(entry)?);
            }
        }
        Self::from_result(
            self.inner
                .try_map_entries(|entry| Ok(values.get(entry).unwrap_or(entry).clone())),
        )
    }

    fn scale(&self, scalar: Expr) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
        let (rows, cols) = self.shape();
        if (rows, cols) == (0, 0) {
            if scalar.domain_conditions().is_empty() {
                return Ok(self.inner.clone());
            }
            // Project the scalar to the empty shape without dropping its guards.
            let scalar = SymbolicExprMatrix::from_triplets(1, 1, [(0, 0, scalar)])?;
            let lhs = SymbolicExprMatrix::zeros(0, 1)?;
            let rhs = SymbolicExprMatrix::zeros(1, 0)?;
            return self.inner.add(&lhs.mul(&scalar)?.mul(&rhs)?);
        }
        let size = if rows == 0 { cols } else { rows };
        let diagonal = SymbolicExprMatrix::from_triplets(
            size,
            size,
            (0..size).map(|i| (i, i, scalar.clone())),
        )?;
        if rows == 0 {
            self.inner.mul(&diagonal)
        } else {
            diagonal.mul(&self.inner)
        }
    }
}

impl From<SymbolicExprMatrix> for PyMatrix {
    fn from(inner: SymbolicExprMatrix) -> Self {
        Self { inner }
    }
}

fn normalize_index(index: isize, len: usize) -> PyResult<usize> {
    let normalized = if index < 0 {
        len.checked_sub(index.unsigned_abs())
    } else {
        Some(index as usize)
    };
    normalized.filter(|&index| index < len).ok_or_else(|| {
        PyIndexError::new_err(format!(
            "matrix index {index} out of range for length {len}"
        ))
    })
}

fn is_zero_int(value: &Bound<'_, PyAny>) -> bool {
    value.is_instance_of::<PyInt>()
        && !value.is_instance_of::<PyBool>()
        && value.extract::<i64>().is_ok_and(|n| n == 0)
}

// Sparse matrices can fit in memory even when their dense Python views do not.
fn check_dense_size(rows: usize, cols: usize) -> PyResult<usize> {
    rows.checked_mul(cols)
        .filter(|&n| n <= (1 << 30) / size_of::<(usize, usize, Expr)>())
        .ok_or_else(|| PyOverflowError::new_err("dense matrix workspace exceeds one GiB"))
}

fn slice_indices(slice: &Bound<'_, PySlice>, len: usize) -> PyResult<Vec<usize>> {
    let len = isize::try_from(len)
        .map_err(|_| PyOverflowError::new_err("matrix slice length overflow"))?;
    let indices = slice.indices(len)?;
    check_dense_size(indices.slicelength, 1)?;
    let mut result = Vec::with_capacity(indices.slicelength);
    let mut current = indices.start;
    for _ in 0..indices.slicelength {
        result.push(current as usize);
        current = current.saturating_add(indices.step);
    }
    Ok(result)
}

fn extract_axis_indices(key: &Bound<'_, PyAny>, len: usize) -> PyResult<Vec<usize>> {
    if let Ok(slice) = key.cast::<PySlice>() {
        return slice_indices(slice, len);
    }
    Ok(vec![normalize_index(key.extract()?, len)?])
}

fn slice_matrix(
    matrix: &SymbolicExprMatrix,
    row_indices: &[usize],
    col_indices: &[usize],
) -> PyResult<SymbolicExprMatrix> {
    if row_indices.is_empty() || col_indices.is_empty() {
        return SymbolicExprMatrix::zeros(row_indices.len(), col_indices.len())
            .map_err(symrs_error);
    }
    check_dense_size(row_indices.len(), col_indices.len())?;
    let mut rows = Vec::with_capacity(row_indices.len());
    for &r in row_indices {
        let mut row = Vec::with_capacity(col_indices.len());
        for &c in col_indices {
            row.push(matrix.entry(r, c).map_err(symrs_error)?);
        }
        rows.push(row);
    }
    SymbolicExprMatrix::from_rows(rows).map_err(symrs_error)
}

#[pymethods]
impl PyMatrix {
    /// Constructs a matrix from rectangular nested rows of exact scalars.
    #[new]
    fn new(rows: &Bound<'_, PyAny>) -> PyResult<Self> {
        let limits = SymbolicMatrixLimits::default();
        let exact_rows =
            if rows.is_exact_instance_of::<PyList>() || rows.is_exact_instance_of::<PyTuple>() {
                let height = rows.len()?;
                check_bound(height, limits.max_rows, SymbolicMatrixResource::Rows)?;
                Some(height)
            } else {
                None
            };
        let mut triplets = Vec::new();
        let mut height = 0;
        let mut width = 0;
        let mut total = 0;
        for row in row_iter(rows)? {
            let row = row?;
            check_bound(height + 1, limits.max_rows, SymbolicMatrixResource::Rows)?;
            let mut count = 0;
            for entry in row_iter(&row)? {
                let entry = entry?;
                check_bound(
                    count + 1,
                    limits.max_columns,
                    SymbolicMatrixResource::Columns,
                )?;
                total += 1;
                check_bound(
                    total,
                    limits.max_input_entries,
                    SymbolicMatrixResource::InputEntries,
                )?;
                let value = coerce_matrix_entry(&entry)?;
                if !value.domain_conditions().is_empty()
                    || !value.as_rational().is_some_and(num_traits::Zero::is_zero)
                {
                    check_dense_size(triplets.len() + 1, 1)?;
                    triplets.push((height, count, value));
                }
                count += 1;
            }
            if height == 0 {
                width = count;
                if let Some(rows) = exact_rows {
                    check_bound(
                        rows.saturating_mul(width),
                        limits.max_input_entries,
                        SymbolicMatrixResource::InputEntries,
                    )?;
                }
            } else if count != width {
                return Err(symrs_error(SymbolicMatrixError::RaggedRows {
                    row: height,
                    expected: width,
                    actual: count,
                }));
            }
            height += 1;
        }
        rows.py().detach(move || {
            Self::from_result(SymbolicExprMatrix::from_triplets_with_limits(
                height, width, triplets, limits,
            ))
        })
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

    /// Creates an all-ones matrix; omitting cols creates a square matrix.
    #[staticmethod]
    #[pyo3(signature = (rows, cols=None))]
    fn ones(py: Python<'_>, rows: isize, cols: Option<isize>) -> PyResult<Self> {
        let cols = dimension(cols.unwrap_or(rows))?;
        let rows = dimension(rows)?;
        check_shape(rows, cols)?;
        let limits = SymbolicMatrixLimits::default();
        check_bound(
            check_dense_size(rows, cols)?,
            limits.max_input_entries,
            SymbolicMatrixResource::InputEntries,
        )?;
        py.detach(move || {
            let one = Expr::integer(1);
            let entries = (0..rows).flat_map(|row| {
                let one = &one;
                (0..cols).map(move |col| (row, col, one.clone()))
            });
            Self::from_result(SymbolicExprMatrix::from_triplets_with_limits(
                rows, cols, entries, limits,
            ))
        })
    }

    /// Creates the identity matrix of the given order.
    #[staticmethod]
    fn identity(size: isize) -> PyResult<Self> {
        Self::from_result(SymbolicExprMatrix::identity(dimension(size)?))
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
        let len = check_dense_size(rows, cols)?;
        let entries = PyList::new(py, (0..len).map(|_| &zero))?;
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

fn coerce_matrix_entry(entry: &Bound<'_, PyAny>) -> PyResult<symrs::Expr> {
    if let Some(expr) = PyExpr::try_coerce_expr(entry)? {
        return Ok(expr);
    }
    // Accept exact integer-valued NumPy floats (e.g. `np.eye(2)`, `np.zeros((2, 2))`).
    if let Ok(module) = entry.get_type().getattr("__module__")
        && let Ok(module_name) = module.extract::<String>()
        && (module_name == "numpy" || module_name.starts_with("numpy."))
        && let Ok(val) = entry.extract::<f64>()
    {
        if val.is_finite() && val.fract() == 0.0 && val.abs() <= 9_007_199_254_740_992.0 {
            return Ok(symrs::Expr::integer(val as i64));
        }
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "non-integer NumPy floating-point array entries are not exact symbolic operands; pass integer/rational arrays or wrap entries with Q(num, den)",
        ));
    }
    Err(type_error(entry, "symrs.Expr, int, or fractions.Fraction"))
}

#[pymethods]
impl PyMatrix {
    fn __eq__(&self, other: &Self) -> bool {
        self.shape() == other.shape()
            && self.inner.stored_entries() == other.inner.stored_entries()
            && self.inner.iter_stored().zip(other.inner.iter_stored()).all(
                |((row, col, left), (other_row, other_col, right))| {
                    (row, col) == (other_row, other_col)
                        && left.without_conditions() == right.without_conditions()
                },
            )
    }

    /// Simplifies entries without removing the matrix source domain.
    #[pyo3(signature = (assumptions = None, *, full = false))]
    fn simplify(
        &self,
        py: Python<'_>,
        assumptions: Option<&PyAssumptions>,
        full: bool,
    ) -> PyResult<Self> {
        let entries = self.inner.iter_stored().map(|(_, _, entry)| entry);
        let facts = kernel_assumptions(assumptions, entries)?;
        py.detach(|| {
            Self::from_result(
                self.inner
                    .try_map_entries(|entry| Ok(simplify_entry(entry, full, &facts))),
            )
        })
    }

    /// Expands products and nonnegative integer powers in every entry.
    fn expand(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.map_polynomial_entries(crate::algebra::expand::expand_expression))
    }

    /// Factors every polynomial entry over Q.
    fn factor(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.map_polynomial_entries(crate::algebra::poly::factor_expression))
    }

    /// Cancels common polynomial factors in every entry.
    fn cancel(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.map_polynomial_entries(crate::algebra::rational_ops::cancel))
    }

    /// Combines additive terms over a common denominator in every entry.
    fn together(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.map_polynomial_entries(crate::algebra::rational_ops::together))
    }

    /// Applies a Python callable to every entry (including zeros) and returns a new matrix.
    fn applyfunc(&self, func: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (rows, cols) = self.shape();
        if rows == 0 || cols == 0 {
            return Ok(Self {
                inner: self.inner.clone(),
            });
        }
        check_dense_size(rows, cols)?;
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                let entry = PyExpr::from_expr(self.inner.entry(r, c).map_err(symrs_error)?);
                let mapped = func.call1((entry,))?;
                row.push(PyExpr::coerce_expr(&mapped)?);
            }
            out.push(row);
        }
        Self::from_result(SymbolicExprMatrix::from_rows(out))
    }

    /// Frobenius norm: `sqrt(sum_ij |M_ij|^2)` (real square sum when no imaginary unit occurs).
    fn norm(&self, py: Python<'_>) -> PyResult<PyExpr> {
        let entries: Vec<&Expr> = self.inner.iter_stored().map(|(_, _, e)| e).collect();
        let facts = kernel_assumptions(None, entries)?;
        py.detach(move || {
            let mut terms = Vec::new();
            for (_, _, entry) in self.inner.iter_stored() {
                symrs::check_cancelled().map_err(symrs_error)?;
                let sq = if contains_imaginary_unit(entry) {
                    let conj = symrs::simplification::complex_conjugate(entry, Some(&facts));
                    Expr::mul([entry.clone(), conj])
                } else {
                    Expr::pow(entry.clone(), 2).map_err(symrs_error)?
                };
                terms.push(sq);
            }
            let sum = if terms.is_empty() {
                Expr::integer(0)
            } else {
                Expr::add(terms)
            };
            let sum = symrs::simplify_full(&sum, Some(&facts));
            if sum
                .without_conditions()
                .as_rational()
                .is_some_and(num_traits::Zero::is_zero)
            {
                return Ok(PyExpr::from_expr(sum));
            }
            let root = Expr::pow_rational(sum, num_rational::BigRational::new(1.into(), 2.into()))
                .map_err(symrs_error)?;
            let simplified = symrs::simplify_full(&root, Some(&facts));
            Ok(PyExpr::from_expr(simplify_conditions_with_assumptions(
                simplified,
                Some(&facts),
            )))
        })
    }

    /// Vector inner product for row or column vectors of equal length.
    fn dot(&self, py: Python<'_>, other: &Self) -> PyResult<PyExpr> {
        let (r1, c1) = self.shape();
        let (r2, c2) = other.shape();
        let is_vec1 = r1 == 1 || c1 == 1;
        let is_vec2 = r2 == 1 || c2 == 1;
        if !is_vec1 || !is_vec2 {
            return Err(PyValueError::new_err(
                "dot expects two row or column vectors",
            ));
        }
        let len1 = r1 * c1;
        let len2 = r2 * c2;
        if len1 != len2 {
            return Err(PyValueError::new_err(format!(
                "dot vector length mismatch: {len1} vs {len2}"
            )));
        }
        py.detach(|| {
            let mut terms = Vec::with_capacity(len1);
            for idx in 0..len1 {
                symrs::check_cancelled().map_err(symrs_error)?;
                let left = self.inner.entry(idx / c1, idx % c1).map_err(symrs_error)?;
                let right = other.inner.entry(idx / c2, idx % c2).map_err(symrs_error)?;
                terms.push(Expr::mul([left, right]));
            }
            Ok(PyExpr::from_expr(if terms.is_empty() {
                Expr::integer(0)
            } else {
                Expr::add(terms)
            }))
        })
    }

    /// Tests whether every entry simplifies to algebraic zero.
    fn is_zero(&self, py: Python<'_>) -> bool {
        let entries: Vec<&Expr> = self.inner.iter_stored().map(|(_, _, e)| e).collect();
        let facts = kernel_assumptions(None, entries).unwrap_or_default();
        py.detach(|| {
            self.inner.iter_stored().all(|(_, _, entry)| {
                if entry
                    .without_conditions()
                    .as_rational()
                    .is_some_and(num_traits::Zero::is_zero)
                {
                    return true;
                }
                if simplify_expression(entry, &facts)
                    .without_conditions()
                    .as_rational()
                    .is_some_and(num_traits::Zero::is_zero)
                {
                    return true;
                }
                simplify_full(entry, Some(&facts))
                    .without_conditions()
                    .as_rational()
                    .is_some_and(num_traits::Zero::is_zero)
            })
        })
    }

    /// Substitutes symbols simultaneously: `subs({x: 2})`, `subs(x, 2)`, or `subs(x=2)`.
    #[pyo3(signature = (mapping_or_old = None, new = None, **kwargs))]
    fn subs(
        &self,
        py: Python<'_>,
        mapping_or_old: Option<&Bound<'_, PyAny>>,
        new: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let replacements = PyExpr::substitution_map_args(mapping_or_old, new, kwargs, |value| {
            PyExpr::coerce_symbol(value).map(Expr::symbol)
        })?;
        if replacements.is_empty() {
            return Ok(Self {
                inner: self.inner.clone(),
            });
        }
        py.detach(|| {
            Self::from_result(self.inner.try_map_entries(|entry| {
                PyExpr::substitute_expression(entry, &replacements)
                    .map_err(RationalFunctionError::from)
                    .map_err(SymbolicMatrixError::from)
            }))
        })
    }
}

fn simplify_entry(entry: &Expr, full: bool, facts: &Assumptions) -> Expr {
    let mut value = simplify_expression(entry, facts);
    if full {
        value = simplify_full(&value, Some(facts));
    }
    simplify_conditions_with_assumptions(
        value.with_conditions(entry.domain_conditions().iter().cloned()),
        Some(facts),
    )
}

fn contains_imaginary_unit(expr: &Expr) -> bool {
    match expr.view() {
        ExprView::Function { function, args } if function.name() == "I" && args.is_empty() => true,
        _ => expr.children().iter().any(contains_imaginary_unit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::DomainCondition;

    #[test]
    fn polynomial_transforms_retain_guards_from_implicit_zeros() {
        let guard = DomainCondition::NonZero(Expr::symbol("x"));
        let zero = Expr::integer(0).with_domain_condition(guard.clone());
        let inner = SymbolicExprMatrix::from_rows(vec![vec![zero, Expr::integer(1)]]).unwrap();
        let matrix = PyMatrix { inner };
        let result = matrix
            .map_polynomial_entries(crate::algebra::poly::factor_expression)
            .unwrap();
        assert_eq!(result.shape(), (1, 2));
        assert_eq!(result.inner.domain_conditions(), &[guard]);
        assert_eq!(result.inner.entry(0, 1).unwrap(), Expr::integer(1));
    }
}
