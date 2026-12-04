//! Negacyclic multiplication by exact number theoretic transforms.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use symrs_crypto::cyclotomic::{CyclotomicError, CyclotomicRing};

use crate::support::symrs_error;

/// The quotient Z_q[x]/(x^n + 1) for a positive power of two n.
#[pyclass(frozen, eq, name = "CyclotomicRing", module = "symrs.crypto")]
#[derive(PartialEq)]
pub(super) struct PyCyclotomicRing(CyclotomicRing);

#[pymethods]
impl PyCyclotomicRing {
    #[new]
    fn new(dimension: usize, modulus: u64) -> PyResult<Self> {
        CyclotomicRing::new(dimension, modulus)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Multiply ascending coefficient sequences and return exactly n residues.
    /// Requires a prime modulus q congruent to 1 modulo 2n.
    /// At most candidate_limit candidates are tested for an NTT root.
    #[pyo3(signature = (left, right, *, candidate_limit=256))]
    fn multiply_ntt(
        &self,
        py: Python<'_>,
        left: Vec<u64>,
        right: Vec<u64>,
        candidate_limit: u64,
    ) -> PyResult<Vec<u64>> {
        py.detach(|| {
            let left = self.0.polynomial(&left)?;
            let right = self.0.polynomial(&right)?;
            let plan = self.0.ntt_plan(candidate_limit)?;
            plan.multiply(&left, &right)
                .map(|p| p.coefficients().to_vec())
        })
        .map_err(|error| match error {
            CyclotomicError::RootSearchExhausted { .. } => {
                PyRuntimeError::new_err(error.to_string())
            }
            _ => symrs_error(error),
        })
    }
}
