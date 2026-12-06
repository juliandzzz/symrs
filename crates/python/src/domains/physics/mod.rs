//! Native Python bindings for the standalone physics crates.

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod amo_optics;
mod condmat;
mod continuum;
mod gravity;
mod hep;
mod qft;
mod quantum;
mod statmech;
mod string;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "_amo_optics", amo_optics::register)?;
    register_submodule(module, "_condmat", condmat::register)?;
    register_submodule(module, "_continuum", continuum::register)?;
    register_submodule(module, "_gravity", gravity::register)?;
    hep::register(module)?;
    register_submodule(module, "_qft", qft::register)?;
    register_submodule(module, "_quantum", quantum::register)?;
    register_submodule(module, "_statmech", statmech::register)?;
    register_submodule(module, "_string", string::register)
}
