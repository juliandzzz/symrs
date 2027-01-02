//! Native Python bindings for distributed HPC workloads.

use pyo3::prelude::*;

mod distributed;
mod interop;
mod stream;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    distributed::register(module)?;
    interop::register(module)?;
    stream::register(module)
}
