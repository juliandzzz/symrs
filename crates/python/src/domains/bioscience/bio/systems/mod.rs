//! Exact reaction-system, compartment, and stochastic-count bindings.

use pyo3::prelude::*;

mod closure;
mod compartment;
mod enzyme;
mod flux;
mod telegraph;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    closure::register(module)?;
    compartment::register(module)?;
    enzyme::register(module)?;
    flux::register(module)?;
    telegraph::register(module)
}
