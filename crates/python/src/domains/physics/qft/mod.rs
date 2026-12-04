//! Bindings for exact quantum field theory calculations.

use num_rational::BigRational;
use pyo3::prelude::*;

use crate::coerce::{fraction, register_submodule};

mod hilbert;
mod lattice;
mod seiberg_witten;
mod superspace;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "symrs.qft.hilbert", hilbert::register)?;
    register_submodule(module, "symrs.qft.lattice", lattice::register)?;
    register_submodule(module, "symrs.qft.seiberg_witten", seiberg_witten::register)?;
    register_submodule(module, "symrs.qft.superspace", superspace::register)
}

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|value| fraction(py, value)).collect()
}
