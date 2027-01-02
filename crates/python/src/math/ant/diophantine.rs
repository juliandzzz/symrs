//! Certified Thue equations and rational S-unit equations.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs_ant::diophantine::{solve_s_unit as s_unit, solve_thue as thue};

use crate::coerce::fraction;
use crate::support::PyErrorMapping;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(solve_thue, module)?)?;
    module.add_function(wrap_pyfunction!(solve_s_unit, module)?)
}

/// Finds every integral solution of sum(coefficients[i] * x^i * y^(d-i)) = m.
#[pyfunction]
fn solve_thue(
    py: Python<'_>,
    coefficients: Vec<BigInt>,
    m: BigInt,
) -> PyResult<Vec<(BigInt, BigInt)>> {
    py.detach(|| thue(&coefficients, &m))
        .map_err(PyErrorMapping::into_py_err)
}

/// Finds every ordered pair of rational S-units with sum 1.
#[pyfunction]
fn solve_s_unit(py: Python<'_>, primes: Vec<u64>) -> PyResult<Vec<(Py<PyAny>, Py<PyAny>)>> {
    let solutions = py
        .detach(|| s_unit(&primes))
        .map_err(PyErrorMapping::into_py_err)?;
    solutions
        .iter()
        .map(|(u, v)| Ok((fraction(py, u)?, fraction(py, v)?)))
        .collect()
}
