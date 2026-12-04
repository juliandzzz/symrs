//! Exact local analysis of abstract compartmental and ecological dynamics.

use pyo3::prelude::*;

mod compartmental;
mod ecology;
mod equilibrium;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    compartmental::register(module)?;
    module.add_class::<equilibrium::PyEquilibrium>()?;
    ecology::register(module)
}
