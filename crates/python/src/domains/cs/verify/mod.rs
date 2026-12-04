//! Exact SMT-NRA and polynomial program verification.

use pyo3::prelude::*;

mod hoare;
mod logic_bridge;
mod loops;
mod smt;
mod sos;

pub(crate) use smt::coerce_smt_formula;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    smt::register(module)?;
    hoare::register(module)?;
    loops::register(module)?;
    logic_bridge::register(module)?;
    sos::register(module)?;
    Ok(())
}
