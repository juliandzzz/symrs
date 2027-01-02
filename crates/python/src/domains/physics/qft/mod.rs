//! Bindings for exact quantum field theory calculations.

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod hilbert;
mod lattice;
mod seiberg_witten;
mod superspace;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "symrs.qft.hilbert", hilbert::register)?;
    register_submodule(module, "symrs.qft.lattice", lattice::register)?;
    register_submodule(module, "symrs.qft.seiberg_witten", seiberg_witten::register)?;
    register_submodule(module, "symrs.qft.superspace", superspace::register)
}
