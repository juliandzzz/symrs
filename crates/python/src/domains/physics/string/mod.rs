//! Bindings for the independent string-theory domains.

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod amplitudes;
mod anomaly;
mod bootstrap;
mod cft;
mod geometry;
mod sugra;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "symrs.string.amplitudes", amplitudes::register)?;
    register_submodule(module, "symrs.string.anomaly", anomaly::register)?;
    register_submodule(module, "symrs.string.bootstrap", bootstrap::register)?;
    register_submodule(module, "symrs.string.cft", cft::register)?;
    register_submodule(module, "symrs.string.geometry", geometry::register)?;
    register_submodule(module, "symrs.string.sugra", sugra::register)
}
