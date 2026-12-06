//! Native Python bindings for distributed HPC workloads.

use pyo3::prelude::*;

mod distributed;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    distributed::register(module)
}
