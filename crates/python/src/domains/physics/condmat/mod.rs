//! Exact and numerical tools for condensed-matter physics.

use pyo3::Borrowed;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use symrs::{ExactConstant, Expr};
use symrs_condmat::kp::GaussianRational;

use crate::coerce::{Scalar, fraction, rational, register_submodule};
use crate::support::symrs_error;

mod kp;
mod lattice;
mod response;
mod symmetry;
mod topological_order;
mod topology;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "symrs.condmat.symmetry", symmetry::register)?;
    register_submodule(module, "symrs.condmat.kp", kp::register)?;
    register_submodule(module, "symrs.condmat.topology", topology::register)?;
    register_submodule(module, "symrs.condmat.response", response::register)?;
    register_submodule(module, "symrs.condmat.lattice", lattice::register)?;
    register_submodule(
        module,
        "symrs.condmat.topological_order",
        topological_order::register,
    )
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

/// Exact symbolic scalar, or the real and imaginary components of one.
#[derive(FromPyObject)]
enum ComplexInput {
    Cartesian((Scalar, Scalar)),
    Scalar(Scalar),
}

impl ComplexInput {
    fn into_expr(self) -> Expr {
        match self {
            Self::Cartesian((Scalar(real), Scalar(imaginary))) => {
                real + Expr::exact_constant(ExactConstant::ImaginaryUnit) * imaginary
            }
            Self::Scalar(Scalar(value)) => value,
        }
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

fn exact_input_rows(rows: Vec<Vec<Exact>>) -> Vec<Vec<GaussianRational>> {
    rows.into_iter()
        .map(|row| row.into_iter().map(|value| value.0).collect())
        .collect()
}
