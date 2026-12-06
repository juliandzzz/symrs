//! Exact standard-form linear programming and its certificates.

use num_rational::BigRational;
use pyo3::exceptions::{PyOverflowError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods, PyModule};
use symrs::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram,
};

use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(solve_linear_program, module)?)
}

/// Maximize objective·x subject to matrix·x = rhs and x >= 0.
///
/// Takes exact rational coefficients (integers or fractions.Fraction). Returns
/// a dict with status "optimal", "infeasible", or "unbounded" and its exact
/// certificate. All certificate scalars are fractions.Fraction values.
///
/// Optimal results contain primal, objective_value, dual_multipliers and
/// objective_upper_bound. Infeasible results contain multipliers. Unbounded
/// results contain feasible_point, improving_ray, initial_objective and
/// objective_improvement.
#[pyfunction]
fn solve_linear_program<'py>(
    py: Python<'py>,
    matrix: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    objective: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let limits = LinearProgramLimits::default();
    let objective = read_vector(objective, limits.max_variables, &limits)?;
    let rhs = read_vector(rhs, limits.max_constraints, &limits)?;
    let mut rows = Vec::new();
    for (index, row) in matrix.try_iter()?.enumerate() {
        if index == limits.max_constraints {
            return Err(PyOverflowError::new_err(
                "linear program exceeds the constraint limit",
            ));
        }
        rows.push(read_vector(&row?, limits.max_variables, &limits)?);
    }
    let model =
        StandardFormLinearProgram::new(rows, rhs, objective).map_err(linear_program_error)?;
    let outcome = py
        .detach(|| model.solve_with_limits(limits))
        .map_err(linear_program_error)?;
    outcome_dict(py, &outcome)
}

fn read_vector(
    input: &Bound<'_, PyAny>,
    max_length: usize,
    limits: &LinearProgramLimits,
) -> PyResult<Vec<BigRational>> {
    let mut values = Vec::new();
    for (index, item) in input.try_iter()?.enumerate() {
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

fn linear_program_error(error: LinearProgramError) -> PyErr {
    match error {
        LinearProgramError::ResourceLimit { .. } => PyOverflowError::new_err(error.to_string()),
        LinearProgramError::InvariantViolation(_) => PyRuntimeError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}

fn outcome_dict<'py>(
    py: Python<'py>,
    outcome: &LinearProgramOutcome,
) -> PyResult<Bound<'py, PyDict>> {
    let fraction = py.import("fractions")?.getattr("Fraction")?;
    let scalar = |value: &BigRational| fraction.call1((value.numer(), value.denom()));
    let vector = |values: &[BigRational]| values.iter().map(scalar).collect::<PyResult<Vec<_>>>();
    let result = PyDict::new(py);
    match outcome {
        LinearProgramOutcome::Optimal(certificate) => {
            result.set_item("status", "optimal")?;
            result.set_item("primal", vector(&certificate.primal)?)?;
            result.set_item("objective_value", scalar(&certificate.objective_value)?)?;
            result.set_item(
                "dual_multipliers",
                vector(&certificate.boundedness.dual_multipliers)?,
            )?;
            result.set_item(
                "objective_upper_bound",
                scalar(&certificate.boundedness.objective_upper_bound)?,
            )?;
        }
        LinearProgramOutcome::Infeasible(certificate) => {
            result.set_item("status", "infeasible")?;
            result.set_item("multipliers", vector(&certificate.multipliers)?)?;
        }
        LinearProgramOutcome::Unbounded(certificate) => {
            result.set_item("status", "unbounded")?;
            result.set_item("feasible_point", vector(&certificate.feasible_point)?)?;
            result.set_item("improving_ray", vector(&certificate.improving_ray)?)?;
            result.set_item("initial_objective", scalar(&certificate.initial_objective)?)?;
            result.set_item(
                "objective_improvement",
                scalar(&certificate.objective_improvement)?,
            )?;
        }
    }
    Ok(result)
}
