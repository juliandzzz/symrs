//! Second quantization, circuit simulation, and quantum communication.

use pyo3::prelude::*;

mod lindblad;
mod manybody;
mod qinfo;
mod qkd;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    manybody::register(module)?;
    qinfo::register(module)?;
    lindblad::register(module)?;
    qkd::register(module)?;
    Ok(())
}
