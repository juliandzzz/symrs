//! Native Python bindings for pure-mathematics modules.

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod ant;
mod clifford;
mod commutative;
mod diffgeom;
mod holonomic;
mod lie;
mod pde;
pub(crate) mod real_geometry;
pub(crate) mod sde;
pub(crate) mod stats;
pub(crate) mod tensor;
pub(crate) mod tensor_ir;
mod topology;
mod units;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "_ant", ant::register)?;
    register_submodule(module, "_clifford", clifford::register)?;
    register_submodule(module, "_commutative", commutative::register)?;
    register_submodule(module, "_diffgeom", diffgeom::register)?;
    register_submodule(module, "_holonomic", holonomic::register)?;
    register_submodule(module, "_lie", lie::register)?;
    real_geometry::register_parametric_lp(module)?;
    register_submodule(module, "_pde", pde::register)?;
    register_submodule(module, "_real_geometry", real_geometry::register)?;
    register_submodule(module, "_sde", sde::register)?;
    register_submodule(module, "_stats", stats::register)?;
    register_submodule(module, "_tensor", tensor::register)?;
    register_submodule(module, "_tensor_ir", tensor_ir::register)?;
    register_submodule(module, "_topology", topology::register)?;
    register_submodule(module, "_units", units::register)
}
