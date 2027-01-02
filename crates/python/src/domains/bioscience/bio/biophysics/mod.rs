//! Exact chain, cable, neural, and ordered-matching models.

use pyo3::prelude::*;

mod cable;
mod helix;
mod neural;
mod polymer;
mod rna;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    cable::register(module)?;
    helix::register(module)?;
    neural::register(module)?;
    polymer::register(module)?;
    rna::register(module)
}
