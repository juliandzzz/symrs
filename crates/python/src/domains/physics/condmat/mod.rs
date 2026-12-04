//! Exact and numerical tools for condensed-matter physics.

use pyo3::Borrowed;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use symrs_condmat::kp::GaussianRational;

use crate::coerce::{fraction, rational, register_submodule};
use crate::core::latex::rational_latex;
use crate::support::symrs_error;
use num_traits::{Signed, Zero};

mod kp;
mod lattice;
mod response;
mod symmetry;
mod topology;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "symrs.condmat.symmetry", symmetry::register)?;
    register_submodule(module, "symrs.condmat.kp", kp::register)?;
    register_submodule(module, "symrs.condmat.topology", topology::register)?;
    register_submodule(module, "symrs.condmat.response", response::register)?;
    register_submodule(module, "symrs.condmat.lattice", lattice::register)
}

/// Exact real scalar or a (real, imaginary) tuple, with no floating-point coercion.
struct Exact(GaussianRational);

impl<'a, 'py> FromPyObject<'a, 'py> for Exact {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let result = if let Ok(parts) = value.cast::<PyTuple>() {
            let (real, imaginary) = parts.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
            GaussianRational::new(rational(&real)?, rational(&imaginary)?)
        } else {
            GaussianRational::from_rational(rational(&value)?)
        };
        result.map(Self).map_err(symrs_error)
    }
}

type ExactParts = (Py<PyAny>, Py<PyAny>);
type ExactRows = Vec<Vec<ExactParts>>;

fn exact_parts(py: Python<'_>, value: &GaussianRational) -> PyResult<ExactParts> {
    Ok((
        fraction(py, value.real_part())?,
        fraction(py, value.imaginary_part())?,
    ))
}

fn exact_rows(py: Python<'_>, rows: &[Vec<GaussianRational>]) -> PyResult<ExactRows> {
    rows.iter()
        .map(|row| row.iter().map(|value| exact_parts(py, value)).collect())
        .collect()
}

fn gaussian_rational_latex(value: &GaussianRational) -> String {
    let real = value.real_part();
    let imaginary = value.imaginary_part();
    if imaginary.is_zero() {
        return rational_latex(real);
    }
    let unit = r"\mathrm{i}";
    let magnitude = imaginary.abs();
    let term = if magnitude.is_integer() && magnitude.to_integer() == 1.into() {
        unit.to_owned()
    } else {
        format!("{}{unit}", rational_latex(&magnitude))
    };
    let sign = if imaginary.is_negative() { "-" } else { "+" };
    if real.is_zero() {
        if imaginary.is_negative() {
            format!("-{term}")
        } else {
            term
        }
    } else {
        format!("{} {sign} {term}", rational_latex(real))
    }
}

fn exact_input_rows(rows: Vec<Vec<Exact>>) -> Vec<Vec<GaussianRational>> {
    rows.into_iter()
        .map(|row| row.into_iter().map(|value| value.0).collect())
        .collect()
}
