//! Raw moments, cumulants, and polynomial jump-process moment equations.

use std::fmt::Display;

use num_bigint::BigInt;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use symrs::Expr;
use symrs_bio::systems::closure::{self, MomentClosure, cme::PolynomialJumpProcess};

use crate::coerce::{Scalar, Variable, expr, variables};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMomentClosure>()?;
    module.add_class::<PyPolynomialJumpProcess>()?;
    module.add_function(wrap_pyfunction!(powers_from_indices, module)?)?;
    module.add_function(wrap_pyfunction!(moment_to_cumulant, module)?)?;
    module.add_function(wrap_pyfunction!(zero_high_cumulant, module)?)
}

/// An estimated raw moment under a zero-high-cumulant ansatz.
#[pyclass(frozen, name = "MomentClosure", module = "symrs.bio.systems")]
struct PyMomentClosure(MomentClosure);

#[pymethods]
impl PyMomentClosure {
    #[getter]
    fn retained_order(&self) -> u32 {
        self.0.retained_order()
    }

    #[getter]
    fn estimate(&self) -> PyExpr {
        PyExpr::from_expr(self.0.estimate().clone())
    }
}

/// Integer jumps with polynomial propensities in the given state coordinates.
#[pyclass(frozen, name = "PolynomialJumpProcess", module = "symrs.bio.systems")]
struct PyPolynomialJumpProcess(PolynomialJumpProcess);

#[pymethods]
impl PyPolynomialJumpProcess {
    #[new]
    fn new(
        py: Python<'_>,
        states: Vec<Variable>,
        jumps: Vec<(Vec<BigInt>, Scalar)>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let states = variables(states);
            let jumps: Vec<_> = jumps
                .into_iter()
                .map(|(displacement, propensity)| (displacement, propensity.0))
                .collect();
            PolynomialJumpProcess::new(&states, &jumps)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Estimates a moment derivative using a raw-moment callback in state order.
    fn closed_moment_rhs(
        &self,
        powers: Vec<u32>,
        retained_order: u32,
        raw_moment: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        with_raw_moment(raw_moment, |lookup| {
            self.0.closed_moment_rhs(&powers, retained_order, lookup)
        })
        .map(PyExpr::from_expr)
    }
}

/// Counts occurrences of each zero-based state coordinate.
#[pyfunction]
fn powers_from_indices(
    py: Python<'_>,
    dimension: usize,
    indices: Vec<usize>,
) -> PyResult<Vec<u32>> {
    py.detach(|| closure::powers_from_indices(dimension, &indices))
        .map_err(symrs_error)
}

/// Computes a joint cumulant; the callback receives tuples of raw-moment powers.
#[pyfunction]
fn moment_to_cumulant(powers: Vec<u32>, raw_moment: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    with_raw_moment(raw_moment, |lookup| {
        closure::moment_to_cumulant(&powers, lookup)
    })
    .map(PyExpr::from_expr)
}

/// Estimates a raw moment by setting all cumulants above the retained order to zero.
#[pyfunction]
fn zero_high_cumulant(
    powers: Vec<u32>,
    retained_order: u32,
    raw_moment: &Bound<'_, PyAny>,
) -> PyResult<PyMomentClosure> {
    with_raw_moment(raw_moment, |lookup| {
        closure::zero_high_cumulant(&powers, retained_order, lookup)
    })
    .map(PyMomentClosure)
}

type RawMoment<'a> = &'a mut dyn FnMut(&[u32]) -> Option<Expr>;

fn with_raw_moment<T, E: Display>(
    callback: &Bound<'_, PyAny>,
    operation: impl FnOnce(RawMoment<'_>) -> Result<T, E>,
) -> PyResult<T> {
    if !callback.is_callable() {
        return Err(PyTypeError::new_err("raw_moment must be callable"));
    }
    let mut failure = None;
    let result = operation(&mut |powers| match call_raw_moment(callback, powers) {
        Ok(value) => value,
        Err(error) => {
            // A missing moment stops the native lookup immediately. Re-raise
            // the Python exception instead of reporting that native error.
            failure = Some(error);
            None
        }
    });
    match failure {
        Some(error) => Err(error),
        None => result.map_err(symrs_error),
    }
}

fn call_raw_moment(callback: &Bound<'_, PyAny>, powers: &[u32]) -> PyResult<Option<Expr>> {
    let argument = PyTuple::new(callback.py(), powers.iter().copied())?;
    let result = callback.call1((argument,))?;
    if result.is_none() {
        Ok(None)
    } else {
        expr(&result).map(Some)
    }
}
