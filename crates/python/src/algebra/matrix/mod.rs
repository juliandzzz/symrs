//! Exact, bounded symbolic matrices for Python.

use num_bigint::BigInt;
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PySlice, PyTuple};
use symrs::{Expr, Symbol, SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits};

use crate::core::{PyExpr, latex};
use crate::support::symrs_error;

mod construction;
mod elementwise;

/// Characteristic indeterminate used by `eigenvals` when the caller supplies none.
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
        if let Ok(slice) = key.cast::<PySlice>() {
            let indices = slice_indices(slice, rows * cols)?;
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
        let index = normalize_index(key.extract()?, rows * cols)?;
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
    fn to_list(&self) -> Vec<Vec<PyExpr>> {
        let zero = Expr::integer(0);
        (0..self.rows())
            .map(|row| {
                (0..self.cols())
                    .map(|col| PyExpr::from_expr(self.inner.get(row, col).unwrap_or(&zero).clone()))
                    .collect()
            })
            .collect()
    }

    /// Renders the matrix as a LaTeX `bmatrix` environment.
    fn to_latex(&self) -> String {
        latex::matrix_latex(&self.inner)
    }

    fn _repr_latex_(&self) -> String {
        latex::inline_math(&self.to_latex())
    }

    fn __str__(&self) -> String {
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
        format!("Matrix([{rows}])")
    }

    fn __repr__(&self) -> String {
        self.__str__()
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

    /// Raises a square matrix to a nonnegative integer power.
    ///
    /// Exponents are limited to 12 bits to bound exact coefficient growth.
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
        let limits = SymbolicMatrixLimits {
            max_exponent_bits: 12,
            ..SymbolicMatrixLimits::default()
        };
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

    /// Computes the exact determinant of a bounded square rational-function matrix.
    fn det(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.inner
                .determinant()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Alias for det.
    fn determinant(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.det(py)
    }

    /// Returns det(variable * I - self) as an Expr in a fresh indeterminate.
    fn charpoly(&self, variable: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let symbol = PyExpr::coerce_symbol(variable)?;
        variable.py().detach(move || {
            self.inner
                .characteristic_polynomial(&symbol)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Returns the reduced row echelon form and its zero-based pivot columns.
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

    /// Returns the generic rank over the exact rational-function field.
    fn rank(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.inner.rank().map_err(symrs_error))
    }

    /// Returns the inverse of a square matrix on its nonsingular domain.
    fn inverse(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.inner.inverse()))
    }

    /// Alias for inverse.
    fn inv(&self, py: Python<'_>) -> PyResult<Self> {
        self.inverse(py)
    }

    /// Returns the transpose of the cofactor matrix of a square matrix.
    fn adjugate(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.inner.adjugate()))
    }

    /// Returns a basis of the nullspace as column matrices.
    fn nullspace(&self, py: Python<'_>) -> PyResult<Vec<Self>> {
        py.detach(|| {
            self.inner
                .nullspace()
                .map(|basis| basis.into_iter().map(|inner| Self { inner }).collect())
                .map_err(symrs_error)
        })
    }

    /// Solves self @ x = rhs for a unique exact solution.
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

    /// Returns `(P, J)` with `self @ P = P @ J` when the spectrum splits over the field.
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

    /// Returns exact eigenvalues mapped to their algebraic multiplicities.
    ///
    /// `var` names the characteristic indeterminate and must not occur in the
    /// matrix; it defaults to the internal symbol `__cas_lambda`.
    #[pyo3(signature = (var=None))]
    fn eigenvals<'py>(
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

    /// Alias for eigenvals.
    #[pyo3(signature = (var=None))]
    fn eigenvalues<'py>(
        &self,
        py: Python<'py>,
        var: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.eigenvals(py, var)
    }
}

impl PyMatrix {
    fn from_result(result: Result<SymbolicExprMatrix, SymbolicMatrixError>) -> PyResult<Self> {
        result.map(Self::from).map_err(symrs_error)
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

fn slice_indices(slice: &Bound<'_, PySlice>, len: usize) -> PyResult<Vec<usize>> {
    let indices = slice.indices(len as isize)?;
    let mut result = Vec::with_capacity(indices.slicelength);
    let mut current = indices.start;
    for _ in 0..indices.slicelength {
        result.push(current as usize);
        current += indices.step;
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
