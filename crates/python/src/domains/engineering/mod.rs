//! Native Python bindings for engineering domains (mechanics, control, DSP, circuits).

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod circuits;
pub(crate) mod control;
mod dsp;
mod mechanics;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "_circuits", circuits::register)?;
    register_submodule(module, "_control", control::register)?;
    register_submodule(module, "_dsp", dsp::register)?;
    register_submodule(module, "_mechanics", mechanics::register)
}
