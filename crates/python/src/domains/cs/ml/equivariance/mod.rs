//! Exact rotation and permutation intertwiners, graph filters, and ReLU robustness.

use pyo3::prelude::*;

mod graph;
mod permutation;
mod robustness;
mod so3;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    so3::register(module)?;
    permutation::register(module)?;
    graph::register(module)?;
    robustness::register(module)
}
