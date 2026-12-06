//! Bindings for the independent symbolic biology domains.

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod biophysics;
mod epidemiology;
mod pharmacology;
mod phylogenetics;
mod popgen;
mod systems;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "symrs.bio.biophysics", biophysics::register)?;
    register_submodule(module, "symrs.bio.epidemiology", epidemiology::register)?;
    register_submodule(module, "symrs.bio.pharmacology", pharmacology::register)?;
    register_submodule(module, "symrs.bio.phylogenetics", phylogenetics::register)?;
    register_submodule(module, "symrs.bio.popgen", popgen::register)?;
    register_submodule(module, "symrs.bio.systems", systems::register)
}
