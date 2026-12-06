//! FLRW perturbations, primordial wavefunction coefficients, and EdS kernels.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;

use super::PySecondOrderOde;

mod bootstrap;
mod conformal;
mod perturbations;
mod structure;

/// Registers the cosmology classes and functions on the gravity cosmology module.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySecondOrderOde>()?;
    perturbations::register(module)?;
    structure::register(module)?;
    conformal::register(module)?;
    bootstrap::register(module)?;
    module.add(
        "__doc__",
        "FLRW background and perturbation equations, slow-roll spectra, conformal and massless spectator wavefunction coefficients, bispectrum templates, equal-time correlators, and EdS kernels.",
    )?;
    Ok(())
}

/// Coerces a fixed-length Python iterable of exact expressions.
fn expression_array<const N: usize>(value: &Bound<'_, PyAny>, role: &str) -> PyResult<[Expr; N]> {
    let mut expressions = Vec::with_capacity(N);
    for item in crate::coerce::items(value)?.take(N + 1) {
        expressions.push(crate::coerce::expr(&item?)?);
    }
    let length = expressions.len();
    if length != N {
        let observed = if length > N {
            format!("more than {N}")
        } else {
            length.to_string()
        };
        return Err(PyValueError::new_err(format!(
            "{role} must contain exactly {N} expressions, got {observed}"
        )));
    }
    expressions
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{role} must contain exactly {N} expressions")))
}
