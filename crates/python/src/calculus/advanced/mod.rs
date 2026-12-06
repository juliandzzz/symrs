//! Advanced analysis and approximation bindings.

mod approximation;
mod asymptotics;
mod complex;
mod fourier;

use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    asymptotics::register(module)?;
    approximation::register(module)?;
    fourier::register(module)?;
    complex::register(module)?;
    Ok(())
}
