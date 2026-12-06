//! Symbolic continuum mechanics, plasma, and integrable PDEs.

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod elasticity;
mod fluids;
mod integrable_pde;
mod plasma;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "symrs.continuum.elasticity", elasticity::register)?;
    register_submodule(module, "symrs.continuum.fluids", fluids::register)?;
    register_submodule(
        module,
        "symrs.continuum.integrable_pde",
        integrable_pde::register,
    )?;
    register_submodule(module, "symrs.continuum.plasma", plasma::register)
}
