//! Finite element exterior calculus and stability bindings.

mod feec;
mod stability;

use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    feec::register(module)?;
    stability::register(module)?;
    Ok(())
}
