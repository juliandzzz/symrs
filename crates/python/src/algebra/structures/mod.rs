//! Finite algebraic structures and exact normal forms.

mod cluster;
mod combinatorics;
mod coxeter;
mod curves;
mod fusion;
mod groups;
mod hopf;
mod normal_forms;
mod order;
mod quantum;
mod superalgebra;
mod symmetric;

use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    groups::register(module)?;
    hopf::register(module)?;
    order::register(module)?;
    combinatorics::register(module)?;
    symmetric::register(module)?;
    coxeter::register(module)?;
    cluster::register(module)?;
    normal_forms::register(module)?;
    curves::register(module)?;
    fusion::register(module)?;
    quantum::register(module)?;
    superalgebra::register(module)?;
    Ok(())
}
