//! Exact finite-law, information geometry, privacy, and strategic game bindings.

use pyo3::prelude::*;

use super::{fractions, rational_rows, rationals};

mod family;
mod finite;
mod games;
mod privacy;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    finite::register(module)?;
    family::register(module)?;
    games::register(module)?;
    privacy::register(module)
}
