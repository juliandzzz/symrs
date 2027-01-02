//! Exact finite and symbolic reinforcement learning, policy objectives, and control.

use pyo3::prelude::*;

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
