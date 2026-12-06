//! Parametric representations, tensor reduction, and sector integration.

mod baikov;
mod pv;
mod sector;

use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    baikov::register(module)?;
    pv::register(module)?;
    sector::register(module)
}
