//! In-memory lattice binary and portable metadata exchange bindings.

mod lime;
mod metadata;
mod profile;

use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    lime::register(module)?;
    metadata::register(module)?;
    profile::register(module)
}
