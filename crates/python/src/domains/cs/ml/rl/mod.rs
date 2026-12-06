//! Exact finite and symbolic reinforcement learning, policy objectives, and control.

use num_rational::BigRational;
use pyo3::prelude::*;

use super::{fractions, rational_rows, rationals};

mod bandit;
mod continuous;
mod mdp;
mod preference;
mod trajectory;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    mdp::register(module)?;
    bandit::register(module)?;
    trajectory::register(module)?;
    preference::register(module)?;
    continuous::register(module)
}

type PyFraction = Py<PyAny>;

fn fraction_rows(py: Python<'_>, rows: &[Vec<BigRational>]) -> PyResult<Vec<Vec<PyFraction>>> {
    rows.iter().map(|row| fractions(py, row)).collect()
}
