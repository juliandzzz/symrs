//! Native Python bindings for bioscience and chemical reaction network theory.

use pyo3::prelude::*;

use crate::coerce::register_submodule;

mod bio;
pub(crate) mod crnt;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "_bio", bio::register)?;
    register_submodule(module, "_crnt", crnt::register)
}
