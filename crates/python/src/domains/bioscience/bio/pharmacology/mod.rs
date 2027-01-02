//! Symbolic pharmacology and quantitative systems pharmacology bindings.

use pyo3::prelude::*;

mod allostery;
mod dosing;
mod identifiability;
mod tmdd;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    allostery::register(module)?;
    dosing::register(module)?;
    identifiability::register(module)?;
    tmdd::register(module)
}
