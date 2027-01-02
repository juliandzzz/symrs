//! Composable expression transformations and their Python API.

use pyo3::prelude::*;

pub(crate) mod batch;
pub(crate) mod pattern;
pub(crate) mod pattern_methods;
pub(crate) mod replace;
pub(crate) mod restrictions;
pub(crate) mod simplify;
pub(crate) mod transformer;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    transformer::register(module)?;
    simplify::register(module)?;
    pattern_methods::register(module)?;
    batch::register(module)
}
