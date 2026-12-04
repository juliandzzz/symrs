//! Real special functions: exact constructors, complex projections, and binary64 evaluation.

pub(crate) mod numeric;
pub(crate) mod symbolic;

pub(crate) use symbolic::{preserve_source_conditions, project_complex_expression};

use pyo3::prelude::*;
use pyo3::types::PyModule;

/// Registers every special-function binding on the extension module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    symbolic::register(module)?;
    numeric::register(module)
}
