//! Exact rotation and permutation intertwiners, graph filters, and ReLU robustness.

use pyo3::prelude::*;

use super::{fractions, rational_rows, rationals};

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
