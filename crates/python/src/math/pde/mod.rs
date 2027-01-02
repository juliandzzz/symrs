//! Exact symbolic PDE analysis, finite-difference stencils, and finite elements.

mod analysis;
mod feec_stability;
mod fem;
mod fields;
mod stencil;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PySequence, PyString};

use crate::support::type_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    analysis::register(module)?;
    fields::register(module)?;
    stencil::register(module)?;
    fem::register(module)?;
    feec_stability::register(module)
}

#[derive(Clone, Copy)]
enum KernelTarget {
    C99,
    Rust,
}

impl KernelTarget {
    fn parse(target: &str) -> PyResult<Self> {
        match target {
            "c99" => Ok(Self::C99),
            "rust" => Ok(Self::Rust),
            _ => Err(PyValueError::new_err("target must be 'c99' or 'rust'")),
        }
    }
}

fn sequence<'a, 'py>(value: &'a Bound<'py, PyAny>) -> PyResult<&'a Bound<'py, PySequence>> {
    if value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() {
        return Err(type_error(value, "a non-text sequence"));
    }
    Ok(value.cast()?)
}

fn array<'py, const N: usize>(value: &Bound<'py, PyAny>) -> PyResult<[Bound<'py, PyAny>; N]> {
    sequence(value)?.extract()
}
