//! Exact SMT-NRA and polynomial program verification.

use pyo3::prelude::*;

mod certificates;
mod hoare;
mod logic_bridge;
mod loops;
mod smt;
mod sos;
mod virtual_sub;

pub(super) use certificates::ProofCertificate;
pub(super) use smt::relation_operator;
pub(crate) use smt::{PySmtLimits, coerce_smt_formula};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    smt::register(module)?;
    hoare::register(module)?;
    loops::register(module)?;
    logic_bridge::register(module)?;
    sos::register(module)?;
    certificates::register(module)?;
    virtual_sub::register(module)?;
    Ok(())
}
