//! Native Python bindings for scientific, CS, engineering, and bioscience domains.

use pyo3::prelude::*;

pub(crate) mod bioscience;
pub(crate) mod cs;
pub(crate) mod engineering;
pub(crate) mod physics;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    physics::register(module)?;
    cs::register(module)?;
    engineering::register(module)?;
    bioscience::register(module)
}
