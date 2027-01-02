//! Native Python bindings for computer science, formal logic, verification, cryptography, and ML.

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod crypto;
mod logic;
mod ml;
mod tcs;
mod verify;

pub(crate) use logic::PyPresburgerFormula;
pub(crate) use verify::{PySmtLimits, coerce_smt_formula};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "_crypto", crypto::register)?;
    register_submodule(module, "_logic", logic::register)?;
    register_submodule(module, "_ml", ml::register)?;
    register_submodule(module, "_tcs", tcs::register)?;
    register_submodule(module, "_verify", verify::register)
}
