//! Native Python bindings for distributed HPC and sparse automatic differentiation.

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod distributed;
mod sparse_ad;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    distributed::register(module)?;
    register_submodule(module, "_sparse_ad", sparse_ad::register)
}
