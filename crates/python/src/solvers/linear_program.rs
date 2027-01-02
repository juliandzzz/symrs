//! Exact standard-form linear programming and its certificates.

use num_rational::BigRational;
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyModule};
use symrs::math::{LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram};

use crate::coerce::{fraction, fractions};
use crate::core::PyExpr;
use crate::support::{PyErrorMapping, symrs_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLinearProgramSolution>()?;
    module.add_function(wrap_pyfunction!(solve_linear_program, module)?)
}

/// Certified outcome of a standard-form exact rational linear program.
#[pyclass(frozen, name = "LinearProgramSolution", module = "symrs")]
#[derive(Clone, Debug)]
pub struct PyLinearProgramSolution {
    outcome: LinearProgramOutcome,
    basis: Vec<usize>,
}

#[pymethods]
impl PyLinearProgramSolution {
    /// Outcome status: "optimal", "infeasible", or "unbounded".
    #[getter]
    fn status(&self) -> &'static str {
        match self.outcome {
            LinearProgramOutcome::Optimal(_) => "optimal",
            LinearProgramOutcome::Infeasible(_) => "infeasible",
            LinearProgramOutcome::Unbounded(_) => "unbounded",
        }
    }

    /// Whether the linear program reached a certified finite optimum.
    #[getter]
    fn is_optimal(&self) -> bool {
        matches!(self.outcome, LinearProgramOutcome::Optimal(_))
    }

    /// Whether the linear program is certified infeasible.
    #[getter]
    fn is_infeasible(&self) -> bool {
        matches!(self.outcome, LinearProgramOutcome::Infeasible(_))
    }

    /// Whether the linear program is certified unbounded.
    #[getter]
    fn is_unbounded(&self) -> bool {
        matches!(self.outcome, LinearProgramOutcome::Unbounded(_))
    }

    /// Optimal primal vector (empty unless optimal).
    #[getter]
    fn primal(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        match &self.outcome {
            LinearProgramOutcome::Optimal(cert) => fractions(py, &cert.primal),
            _ => Ok(Vec::new()),
        }
    }

    /// Optimal objective value, or None unless optimal.
    #[getter]
    fn objective_value(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.outcome {
            LinearProgramOutcome::Optimal(cert) => Ok(Some(fraction(py, &cert.objective_value)?)),
            _ => Ok(None),
        }
    }

    /// Dual certificate multipliers for an optimal solution (empty otherwise).
    #[getter]
    fn dual_multipliers(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        match &self.outcome {
            LinearProgramOutcome::Optimal(cert) => {
                fractions(py, &cert.boundedness.dual_multipliers)
            }
            _ => Ok(Vec::new()),
        }
    }

    /// Certified dual upper bound on the objective, or None unless optimal.
    #[getter]
    fn objective_upper_bound(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.outcome {
            LinearProgramOutcome::Optimal(cert) => {
                Ok(Some(fraction(py, &cert.boundedness.objective_upper_bound)?))
            }
            _ => Ok(None),
        }
    }

    /// Farkas infeasibility multipliers (empty unless infeasible).
    #[getter]
    fn multipliers(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        match &self.outcome {
            LinearProgramOutcome::Infeasible(cert) => fractions(py, &cert.multipliers),
            _ => Ok(Vec::new()),
        }
    }

    /// Feasible base point for an unbounded ray certificate (empty otherwise).
    #[getter]
    fn feasible_point(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        match &self.outcome {
            LinearProgramOutcome::Unbounded(cert) => fractions(py, &cert.feasible_point),
            _ => Ok(Vec::new()),
        }
    }

    /// Improving feasible ray for an unbounded certificate (empty otherwise).
    #[getter]
    fn improving_ray(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        match &self.outcome {
            LinearProgramOutcome::Unbounded(cert) => fractions(py, &cert.improving_ray),
            _ => Ok(Vec::new()),
        }
    }

    /// Objective value at the unbounded certificate base point, or None unless unbounded.
    #[getter]
    fn initial_objective(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.outcome {
            LinearProgramOutcome::Unbounded(cert) => {
                Ok(Some(fraction(py, &cert.initial_objective)?))
            }
            _ => Ok(None),
        }
    }

    /// Positive objective improvement along the unbounded ray, or None unless unbounded.
    #[getter]
    fn objective_improvement(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.outcome {
            LinearProgramOutcome::Unbounded(cert) => {
                Ok(Some(fraction(py, &cert.objective_improvement)?))
            }
            _ => Ok(None),
        }
    }

    /// Optimal basic decision-variable column indices (empty unless optimal).
    #[getter]
    fn basis(&self) -> Vec<usize> {
        self.basis.clone()
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.outcome == other.outcome
    }

    fn __repr__(&self) -> String {
        match &self.outcome {
            LinearProgramOutcome::Optimal(cert) => format!(
                "LinearProgramSolution(status='optimal', objective_value={})",
                cert.objective_value
            ),
            LinearProgramOutcome::Infeasible(_) => {
                "LinearProgramSolution(status='infeasible')".to_owned()
            }
            LinearProgramOutcome::Unbounded(cert) => format!(
                "LinearProgramSolution(status='unbounded', objective_improvement={})",
                cert.objective_improvement
            ),
        }
    }

    fn _repr_html_(&self) -> String {
        let rows = match &self.outcome {
            LinearProgramOutcome::Optimal(cert) => vec![
                ("Status", "optimal".to_owned()),
                ("Objective", cert.objective_value.to_string()),
                ("Primal dim", cert.primal.len().to_string()),
            ],
            LinearProgramOutcome::Infeasible(cert) => vec![
                ("Status", "infeasible".to_owned()),
                ("Multipliers", cert.multipliers.len().to_string()),
            ],
            LinearProgramOutcome::Unbounded(cert) => vec![
                ("Status", "unbounded".to_owned()),
                ("Initial objective", cert.initial_objective.to_string()),
                ("Improvement", cert.objective_improvement.to_string()),
            ],
        };
        crate::display::html::card("LinearProgramSolution", self.status(), &rows)
    }
}

/// Maximize objective·x subject to matrix·x = rhs and x >= 0.
///
/// `max_vars` and `max_rows` bound input dimensions. `max_iterations` counts
/// all simplex pivots, including phase-I cleanup. `max_coefficient_bits` bounds
/// exact rational/integer bit length. `initial_basis` optionally supplies
/// zero-based column indices to warm-start the simplex basis.
#[pyfunction]
#[pyo3(signature = (matrix, rhs, objective, *, max_vars=None, max_rows=None, max_iterations=None, max_coefficient_bits=None, initial_basis=None))]
#[allow(clippy::too_many_arguments)]
fn solve_linear_program(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    objective: &Bound<'_, PyAny>,
    max_vars: Option<usize>,
    max_rows: Option<usize>,
    max_iterations: Option<usize>,
    max_coefficient_bits: Option<u64>,
    initial_basis: Option<Vec<usize>>,
) -> PyResult<PyLinearProgramSolution> {
    let defaults = LinearProgramLimits::default();
    let limits = LinearProgramLimits {
        max_variables: max_vars.unwrap_or(defaults.max_variables),
        max_constraints: max_rows.unwrap_or(defaults.max_constraints),
        max_pivots: max_iterations.unwrap_or(defaults.max_pivots),
        max_coefficient_bits: max_coefficient_bits.unwrap_or(defaults.max_coefficient_bits),
        ..defaults
    };
    let objective = read_vector(objective, limits.max_variables, &limits)?;
    let rhs = read_vector(rhs, limits.max_constraints, &limits)?;
    limits
        .check_dimensions(objective.len(), rhs.len())
        .map_err(PyErrorMapping::into_py_err)?;
    let mut remaining_cells = limits.max_tableau_cells;
    let mut rows = Vec::new();
    for (index, row) in matrix.try_iter()?.enumerate() {
        symrs::check_cancelled().map_err(symrs_error)?;
        if index == limits.max_constraints {
            return Err(PyOverflowError::new_err(
                "linear program exceeds the constraint limit",
            ));
        }
        let row = read_vector(&row?, limits.max_variables, &limits)?;
        remaining_cells = remaining_cells.checked_sub(row.len()).ok_or_else(|| {
            PyOverflowError::new_err("linear program input exceeds the tableau cell limit")
        })?;
        rows.push(row);
    }
    let model = StandardFormLinearProgram::new(rows, rhs, objective)
        .map_err(PyErrorMapping::into_py_err)?;
    let (outcome, basis) = py
        .detach(|| model.solve_with_basis_info(initial_basis.as_deref(), limits))
        .map_err(PyErrorMapping::into_py_err)?;
    Ok(PyLinearProgramSolution { outcome, basis })
}

fn read_vector(
    input: &Bound<'_, PyAny>,
    max_length: usize,
    limits: &LinearProgramLimits,
) -> PyResult<Vec<BigRational>> {
    let mut values = Vec::new();
    for (index, item) in input.try_iter()?.enumerate() {
        symrs::check_cancelled().map_err(symrs_error)?;
        if index == max_length {
            return Err(PyOverflowError::new_err(
                "linear program vector exceeds the dimension limit",
            ));
        }
        let value = PyExpr::coerce_rational(&item?)?;
        if value.numer().bits().max(value.denom().bits()) > limits.max_coefficient_bits {
            return Err(PyOverflowError::new_err(
                "linear program coefficient exceeds the bit limit",
            ));
        }
        values.push(value);
    }
    Ok(values)
}
