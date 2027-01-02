//! Bindings for the independent symbolic machine-learning domains.

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod causal;
mod equivariance;
mod generative;
mod info_geom;
mod matrix_calc;
mod matrix_haar;
mod matrix_order;
mod matrix_witness;
mod objectives;
mod optim;
mod rl;
mod rmt;
mod scaling;
mod spectral_calculus;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    objectives::register(module)?;
    register_submodule(module, "symrs.ml.causal", causal::register)?;
    register_submodule(module, "symrs.ml.equivariance", equivariance::register)?;
    register_submodule(module, "symrs.ml.generative", generative::register)?;
    register_submodule(module, "symrs.ml.info_geom", info_geom::register)?;
    register_submodule(module, "symrs.ml.matrix_calc", |child| {
        matrix_calc::register(child)?;
        matrix_haar::register(child)?;
        matrix_order::register(child)?;
        matrix_witness::register(child)
    })?;
    register_submodule(
        module,
        "symrs.ml.spectral_calculus",
        spectral_calculus::register,
    )?;
    register_submodule(module, "symrs.ml.optim", optim::register)?;
    register_submodule(module, "symrs.ml.rl", rl::register)?;
    register_submodule(module, "symrs.ml.rmt", rmt::register)?;
    register_submodule(module, "symrs.ml.scaling", scaling::register)
}
