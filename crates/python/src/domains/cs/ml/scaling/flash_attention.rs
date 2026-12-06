//! Exact coefficient certificates for tiled online softmax.

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_ml::scaling::flash_attention::{
    VerifiedAttention, verify_tiled_attention as rust_verify_tiled_attention,
};

use crate::coerce::{fraction, items, rational, wrap_exprs};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyVerifiedAttention>()?;
    module.add_function(wrap_pyfunction!(verify_tiled_attention, module)?)
}

/// An exact identity of the tiled and dense masked attention polynomials.
#[pyclass(frozen, eq, name = "VerifiedAttention", module = "symrs.ml.scaling")]
#[derive(PartialEq)]
struct PyVerifiedAttention(VerifiedAttention);

#[pymethods]
impl PyVerifiedAttention {
    #[getter]
    fn maximum(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.maximum())
    }

    #[getter]
    fn exponential_step(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.exponential_step())
    }

    /// Returns `(numerators, denominator)` in `flash_attention_t = exp(-exponential_step)`.
    fn polynomial_ratio(&self) -> (Vec<PyExpr>, PyExpr) {
        let (numerators, denominator) = self.0.polynomial_ratio();
        (
            wrap_exprs(numerators.iter().cloned()),
            PyExpr::from_expr(denominator.clone()),
        )
    }
}

/// Verifies a partition of one query row; `None` logits are masked.
/// Empty or fully masked queries have no normalized value and return `None`.
#[pyfunction]
fn verify_tiled_attention(
    py: Python<'_>,
    logits: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    tiles: Vec<Vec<usize>>,
) -> PyResult<Option<PyVerifiedAttention>> {
    let logits = items(logits)?
        .map(|item| {
            let item = item?;
            (!item.is_none()).then(|| rational(&item)).transpose()
        })
        .collect::<PyResult<Vec<_>>>()?;
    let values = items(values)?
        .enumerate()
        .map(|(index, row)| {
            let masked = matches!(logits.get(index), Some(None));
            items(&row?)?
                .map(|entry| {
                    let entry = entry?;
                    // Masked rows still participate in shape validation, but their values are ignored.
                    if masked {
                        Ok(BigRational::default())
                    } else {
                        rational(&entry)
                    }
                })
                .collect::<PyResult<Vec<_>>>()
        })
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(|| {
        let tiles: Vec<_> = tiles.iter().map(Vec::as_slice).collect();
        rust_verify_tiled_attention(&logits, &values, &tiles)
    })
    .map(|state| state.map(PyVerifiedAttention))
    .map_err(symrs_error)
}
