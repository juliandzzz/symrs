//! Finite algebraic structures and exact normal forms.

mod combinatorics;
mod curves;
mod fusion;
mod groups;
mod normal_forms;
mod order;
mod quantum;
mod superalgebra;

use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    groups::register(module)?;
    order::register(module)?;
    combinatorics::register(module)?;
    normal_forms::register(module)?;
    curves::register(module)?;
    fusion::register(module)?;
    quantum::register(module)?;
    superalgebra::register(module)?;
    Ok(())
}
