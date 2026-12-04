//! Exact, bounded symbolic matrices for Python.

use num_bigint::BigInt;
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyIterator, PyList, PyString, PyTuple};
use symrs::{
    Expr, Symbol, SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits,
    SymbolicMatrixResource,
};

use crate::core::{PyExpr, latex};
use crate::support::{symrs_error, type_error};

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

    /// Returns one entry by (row, column) or by a flat row-major index.
    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let (rows, cols) = self.shape();
        let (row, col) = if key.is_instance_of::<PyTuple>() {
            let (row, col): (isize, isize) = key.extract()?;
            (normalize_index(row, rows)?, normalize_index(col, cols)?)
        } else {
            let index = normalize_index(key.extract()?, rows * cols)?;
            (index / cols, index % cols)
        };
        self.inner
            .entry(row, col)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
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

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| Self::from_result(self.inner.add(&other.inner)))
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

    /// Computes the exact determinant of a bounded square polynomial matrix.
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
