//! Exact molecular geometry, normal modes, perturbation theory, and kinetics.

use pyo3::prelude::*;

mod geometry;
mod kinetics;
mod vpt2;
mod wilson;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    geometry::register(module)?;
    wilson::register(module)?;
    vpt2::register(module)?;
    kinetics::register(module)
}
