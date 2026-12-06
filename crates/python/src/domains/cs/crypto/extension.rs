//! Verified finite extension field presentations and their elements.

use num_bigint::BigUint;
use pyo3::exceptions::PyZeroDivisionError;
use pyo3::prelude::*;
use symrs_crypto::ext_field::{ExtFieldElem, ExtFieldError, FiniteExtField};

use crate::support::symrs_error;

/// The polynomial-basis field F_p[t]/(modulus), with an irreducible modulus.
#[pyclass(frozen, eq, name = "FiniteExtField", module = "symrs.crypto")]
#[derive(PartialEq)]
pub(super) struct PyFiniteExtField(pub(super) FiniteExtField);

/// A canonical element of a specific FiniteExtField presentation.
#[pyclass(frozen, eq, name = "ExtFieldElem", module = "symrs.crypto")]
#[derive(PartialEq)]
pub(super) struct PyExtFieldElem(pub(super) ExtFieldElem);

#[pymethods]
impl PyFiniteExtField {
    /// Construct a field from coefficients in ascending degree order.
    #[new]
    fn new(py: Python<'_>, characteristic: u64, modulus: Vec<u64>) -> PyResult<Self> {
        py.detach(|| FiniteExtField::new(characteristic, &modulus))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn characteristic(&self) -> u64 {
        self.0.characteristic()
    }

    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }

    #[getter]
    fn cardinality(&self) -> BigUint {
        self.0.cardinality()
    }

    /// Reduce ascending coefficients modulo the field modulus.
    fn element(&self, py: Python<'_>, coefficients: Vec<u64>) -> PyResult<PyExtFieldElem> {
        py.detach(|| self.0.element(&coefficients))
            .map(PyExtFieldElem)
            .map_err(symrs_error)
    }

    /// Embed an unsigned integer as a constant in the prime subfield.
    fn constant(&self, value: u64) -> PyExtFieldElem {
        PyExtFieldElem(self.0.constant(value))
    }

    fn __contains__(&self, element: &Bound<'_, PyAny>) -> bool {
        element
            .cast::<PyExtFieldElem>()
            .is_ok_and(|element| self.0.contains(&element.get().0))
    }
}

#[pymethods]
impl PyExtFieldElem {
    /// Canonical ascending coefficients, omitting trailing zeros.
    #[getter]
    fn coefficients(&self) -> Vec<u64> {
        self.0.coefficients().to_vec()
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __sub__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.sub(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __neg__(&self) -> Self {
        Self(self.0.neg())
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.mul(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Raise to a nonnegative integer power.
    fn pow(&self, py: Python<'_>, exponent: BigUint) -> PyResult<Self> {
        py.detach(|| self.0.pow(&exponent))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the multiplicative inverse; zero raises ZeroDivisionError.
    fn inverse(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.inverse())
            .map(Self)
            .map_err(|error| match error {
                ExtFieldError::InverseOfZero => PyZeroDivisionError::new_err(error.to_string()),
                _ => symrs_error(error),
            })
    }

    /// Apply the p-power Frobenius.
    fn frobenius(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.frobenius())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the trace as a residue in the prime subfield.
    fn trace(&self, py: Python<'_>) -> PyResult<u64> {
        py.detach(|| self.0.trace()).map_err(symrs_error)
    }

    /// Return the norm as a residue in the prime subfield.
    fn norm(&self, py: Python<'_>) -> PyResult<u64> {
        py.detach(|| self.0.norm()).map_err(symrs_error)
    }

    /// Return ascending coefficients of the monic minimal polynomial over F_p.
    fn minimal_polynomial(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        py.detach(|| {
            self.0
                .minimal_polynomial()
                .map(|poly| poly.coefficients().to_vec())
        })
        .map_err(symrs_error)
    }
}
