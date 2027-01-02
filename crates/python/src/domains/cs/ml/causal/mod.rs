//! Exact graphical identification, structural models, and influence functions.

use pyo3::prelude::*;

mod eif;
mod identification;
mod scm;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    identification::register(module)?;
    scm::register(module)?;
    eif::register(module)
}
