//! Symbolic and exact Lindblad generators with row-major matrix inputs and outputs.

use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use symrs::math::GaussianRational;
use symrs::{Expr, SymbolicExprMatrix};
use symrs_quantum::qinfo::lindblad::{self, ExactSteadyState};

use crate::coerce::{Rows, Scalar, matrix, matrix_rows, rational};
use crate::core::PyExpr;
use crate::core::assumptions::{
    PyAssumptions, bridge_complex_heads, canonical_complex_heads, kernel_assumptions,
};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SymbolicLindbladian>()?;
    module.add_class::<ExactLindbladian>()
}

/// A symbolic Lindblad generator with a certified Hermitian Hamiltonian.
///
/// Assumptions and symbol declarations from construction are used by the
/// generator. Returned expressions carry the matrix-wide domain conditions.
#[pyclass(frozen, module = "symrs.quantum")]
struct SymbolicLindbladian(lindblad::SymbolicLindbladian);

#[pymethods]
impl SymbolicLindbladian {
    #[new]
    #[pyo3(signature = (hamiltonian, jumps, assumptions=None))]
    fn new(
        py: Python<'_>,
        hamiltonian: Vec<Vec<Scalar>>,
        jumps: Vec<Vec<Vec<Scalar>>>,
        assumptions: Option<&PyAssumptions>,
    ) -> PyResult<Self> {
        let entries = hamiltonian.iter().chain(jumps.iter().flatten()).flatten();
        let facts = kernel_assumptions(assumptions, entries.map(|entry| &entry.0))?;
        py.detach(|| {
            let hamiltonian = symbolic_matrix(hamiltonian)?;
            let jumps = jumps
                .into_iter()
                .map(symbolic_matrix)
                .collect::<PyResult<Vec<_>>>()?;
            lindblad::SymbolicLindbladian::new(&hamiltonian, &jumps, Some(&facts))
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Builds a generator from `(rate, jump)` pairs instead of unit rates.
    #[staticmethod]
    #[pyo3(signature = (hamiltonian, jumps, assumptions=None))]
    fn with_rates(
        py: Python<'_>,
        hamiltonian: Vec<Vec<Scalar>>,
        jumps: Vec<(Scalar, Vec<Vec<Scalar>>)>,
        assumptions: Option<&PyAssumptions>,
    ) -> PyResult<Self> {
        let entries = hamiltonian.iter().flatten().chain(
            jumps
                .iter()
                .flat_map(|(rate, jump)| std::iter::once(rate).chain(jump.iter().flatten())),
        );
        let facts = kernel_assumptions(assumptions, entries.map(|entry| &entry.0))?;
        py.detach(|| {
            let hamiltonian = symbolic_matrix(hamiltonian)?;
            let jumps = jumps
                .into_iter()
                .map(|(rate, jump)| Ok((canonical_complex_heads(&rate.0)?, symbolic_matrix(jump)?)))
                .collect::<PyResult<Vec<_>>>()?;
            lindblad::SymbolicLindbladian::with_rates(&hamiltonian, &jumps, Some(&facts))
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Returns the Liouville matrix, with `(row, column)` flattened to `row*d + column`.
    fn superoperator(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| symbolic_rows(&self.0.superoperator().map_err(symrs_error)?))
    }

    /// Applies the generator to an operator of the same shape as the Hamiltonian.
    fn apply(&self, py: Python<'_>, operator: Vec<Vec<Scalar>>) -> PyResult<Rows> {
        py.detach(|| {
            let operator = symbolic_matrix(operator)?;
            symbolic_rows(&self.0.apply(&operator).map_err(symrs_error)?)
        })
    }

    /// Returns the unique trace-one stationary matrix over the rational-function field.
    /// Pivot conditions are retained; specializations on which they fail are not classified.
    /// This does not perform an independent positive-semidefiniteness test.
    /// Raises `ValueError` if the system has no unique supported solution.
    fn steady_state(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| symbolic_rows(&self.0.steady_state().map_err(symrs_error)?))
    }
}

/// An exact Lindblad generator over complex rationals.
///
/// Entries may be unconditional exact rationals or `(real, imaginary)` tuples
/// of such rationals. Matrix results always use tuples of exact expressions.
#[pyclass(frozen, module = "symrs.quantum")]
struct ExactLindbladian(lindblad::ExactLindbladian);

#[pymethods]
impl ExactLindbladian {
    #[new]
    fn new(
        py: Python<'_>,
        hamiltonian: ExactInput<'_>,
        jumps: Vec<ExactInput<'_>>,
    ) -> PyResult<Self> {
        let hamiltonian = exact_matrix(hamiltonian)?;
        let jumps = jumps
            .into_iter()
            .map(exact_matrix)
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| lindblad::ExactLindbladian::new(&hamiltonian, &jumps))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Builds a generator from `(rate, jump)` pairs with exact rational rates.
    #[staticmethod]
    fn with_rates(
        py: Python<'_>,
        hamiltonian: ExactInput<'_>,
        jumps: Vec<(Bound<'_, PyAny>, ExactInput<'_>)>,
    ) -> PyResult<Self> {
        let hamiltonian = exact_matrix(hamiltonian)?;
        let jumps = jumps
            .into_iter()
            .map(|(rate, jump)| Ok((rational(&rate)?, exact_matrix(jump)?)))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| lindblad::ExactLindbladian::with_rates(&hamiltonian, &jumps))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Returns the Liouville matrix, with `(row, column)` flattened to `row*d + column`.
    fn superoperator(&self, py: Python<'_>) -> PyResult<ExactRows> {
        py.detach(|| {
            let matrix = self.0.superoperator().map_err(symrs_error)?;
            Ok(exact_rows(&matrix))
        })
    }

    /// Applies the generator to an operator of the same shape as the Hamiltonian.
    fn apply(&self, py: Python<'_>, operator: ExactInput<'_>) -> PyResult<ExactRows> {
        let operator = exact_matrix(operator)?;
        py.detach(|| {
            let output = self.0.apply(&operator).map_err(symrs_error)?;
            Ok(exact_rows(&output))
        })
    }

    /// Solves `L(X) = 0`, `Tr(X) = 1`, without a separate positivity test.
    ///
    /// Returns `("unique", rows)`, `("non_unique", free_complex_parameters)`,
    /// or `("inconsistent", None)`.
    fn steady_state(&self, py: Python<'_>) -> PyResult<(&'static str, Py<PyAny>)> {
        match py.detach(|| self.0.steady_state()).map_err(symrs_error)? {
            ExactSteadyState::Unique(state) => Ok(("unique", exact_rows(&state).into_py_any(py)?)),
            ExactSteadyState::NonUnique { free_parameters } => {
                Ok(("non_unique", free_parameters.into_py_any(py)?))
            }
            ExactSteadyState::Inconsistent => Ok(("inconsistent", py.None())),
        }
    }
}

fn symbolic_matrix(mut rows: Vec<Vec<Scalar>>) -> PyResult<SymbolicExprMatrix> {
    for Scalar(entry) in rows.iter_mut().flatten() {
        *entry = canonical_complex_heads(entry)?;
    }
    matrix(rows)
}

fn symbolic_rows(matrix: &SymbolicExprMatrix) -> PyResult<Rows> {
    let mut rows = matrix_rows(matrix)?;
    // Nested Python rows have no matrix-level slot for the kernel's domain conditions.
    for entry in rows.iter_mut().flatten() {
        entry.inner = bridge_complex_heads(&entry.inner)?
            .with_conditions(matrix.domain_conditions().iter().cloned());
    }
    Ok(rows)
}

type ExactInput<'py> = Vec<Vec<Bound<'py, PyAny>>>;
type ExactRows = Vec<Vec<(PyExpr, PyExpr)>>;

fn exact_matrix(rows: ExactInput<'_>) -> PyResult<Vec<Vec<GaussianRational>>> {
    rows.into_iter()
        .map(|row| row.iter().map(exact_entry).collect())
        .collect()
}

fn exact_entry(value: &Bound<'_, PyAny>) -> PyResult<GaussianRational> {
    if value.is_instance_of::<PyTuple>() {
        let (real, imaginary) = value.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
        GaussianRational::new(rational(&real)?, rational(&imaginary)?).map_err(symrs_error)
    } else {
        GaussianRational::from_rational(rational(value)?).map_err(symrs_error)
    }
}

fn exact_rows(matrix: &[Vec<GaussianRational>]) -> ExactRows {
    matrix
        .iter()
        .map(|row| {
            row.iter()
                .map(|entry| {
                    (
                        PyExpr::from_expr(Expr::from_normalized_rational(
                            entry.real_part().clone(),
                        )),
                        PyExpr::from_expr(Expr::from_normalized_rational(
                            entry.imaginary_part().clone(),
                        )),
                    )
                })
                .collect()
        })
        .collect()
}
