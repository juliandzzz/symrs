//! Exact divergence and logarithmic bandit lower bounds.

use pyo3::prelude::*;
use symrs_ml::rl::bandit::{self, BernoulliLaiRobbinsBound, Divergence};

use super::{PyFraction, rationals};
use crate::coerce::{fraction, rational};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBernoulliLaiRobbinsBound>()?;
    module.add_function(wrap_pyfunction!(discrete_kl, module)?)?;
    module.add_function(wrap_pyfunction!(total_variation, module)?)?;
    module.add_function(wrap_pyfunction!(pinsker_kl_lower_bound, module)?)?;
    module.add_function(wrap_pyfunction!(bernoulli_lai_robbins, module)?)
}

#[pyclass(frozen, name = "BernoulliLaiRobbinsBound", module = "symrs.ml.rl")]
struct PyBernoulliLaiRobbinsBound(BernoulliLaiRobbinsBound);

#[pymethods]
impl PyBernoulliLaiRobbinsBound {
    fn pulls_per_log_rounds(&self) -> PyExpr {
        PyExpr::from_expr(self.0.pulls_per_log_rounds().clone())
    }

    fn regret_per_log_rounds(&self) -> PyExpr {
        PyExpr::from_expr(self.0.regret_per_log_rounds())
    }
}

/// Returns the exact KL divergence in nats, or None for positive infinity.
#[pyfunction]
fn discrete_kl(
    py: Python<'_>,
    p: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
) -> PyResult<Option<PyExpr>> {
    let (p, q) = (rationals(p)?, rationals(q)?);
    let result = py
        .detach(|| bandit::discrete_kl(&p, &q))
        .map_err(symrs_error)?;
    Ok(match result {
        Divergence::Finite(value) => Some(PyExpr::from_expr(value)),
        Divergence::PositiveInfinity => None,
    })
}

#[pyfunction]
fn total_variation(
    py: Python<'_>,
    p: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
) -> PyResult<PyFraction> {
    let (p, q) = (rationals(p)?, rationals(q)?);
    let value = py
        .detach(|| bandit::total_variation(&p, &q))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

#[pyfunction]
fn pinsker_kl_lower_bound(
    py: Python<'_>,
    p: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
) -> PyResult<PyFraction> {
    let (p, q) = (rationals(p)?, rationals(q)?);
    let value = py
        .detach(|| bandit::pinsker_kl_lower_bound(&p, &q))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

#[pyfunction]
fn bernoulli_lai_robbins(
    py: Python<'_>,
    p: &Bound<'_, PyAny>,
    best: &Bound<'_, PyAny>,
) -> PyResult<PyBernoulliLaiRobbinsBound> {
    let (p, best) = (rational(p)?, rational(best)?);
    py.detach(|| bandit::bernoulli_lai_robbins(&p, &best))
        .map(PyBernoulliLaiRobbinsBound)
        .map_err(symrs_error)
}
