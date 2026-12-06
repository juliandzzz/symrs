//! Linear codes and Reed–Solomon evaluation codes over finite fields.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use symrs_algebra::modular::finite_field::PrimeField;
use symrs_crypto::coding::{
    DistanceBudget, LinearCode, LinearCodeError, ReedSolomonCode, ReedSolomonField,
};
use symrs_crypto::ext_field::{ExtFieldElem, FiniteExtField};

use super::extension::{PyExtFieldElem, PyFiniteExtField};

use crate::display::html;
use crate::support::symrs_error;

type Decoding<S> = (Vec<S>, Vec<(usize, S)>);

/// A linear code given by its generator row space over F_p.
/// Input symbols are canonical residues 0 <= x < p.
#[pyclass(frozen, eq, name = "LinearCode", module = "symrs.crypto")]
#[derive(PartialEq)]
pub(super) struct PyLinearCode(pub(super) LinearCode);

/// A generalized Reed–Solomon code evaluating degree < dimension polynomials.
/// Input symbols and evaluation points are canonical residues 0 <= x < p.
#[pyclass(frozen, name = "ReedSolomonCode", module = "symrs.crypto")]
pub(super) struct PyReedSolomonCode(pub(super) ReedSolomonCode<PrimeField>);

/// A Reed–Solomon code whose distinct evaluation points are extension-field elements.
#[pyclass(frozen, name = "ExtensionReedSolomonCode", module = "symrs.crypto")]
pub(super) struct PyExtensionReedSolomonCode(ReedSolomonCode<FiniteExtField>);

#[pymethods]
impl PyLinearCode {
    /// Construct a length-n row-space code; dependent generator rows are discarded.
    #[new]
    fn new(
        py: Python<'_>,
        characteristic: u64,
        length: usize,
        generator: Vec<Vec<u64>>,
    ) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        py.detach(|| LinearCode::from_generator(field, length, &generator))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn characteristic(&self) -> u64 {
        self.0.field().characteristic()
    }

    #[getter]
    fn length(&self) -> usize {
        self.0.length()
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    /// Return the exact minimum Hamming distance, or None for the zero code.
    #[pyo3(signature = (*, max_codewords=1_000_000))]
    fn minimum_distance(&self, py: Python<'_>, max_codewords: u64) -> PyResult<Option<usize>> {
        let budget = DistanceBudget::new(max_codewords);
        py.detach(|| self.0.minimum_distance(budget))
            .map_err(|error| match error {
                LinearCodeError::DistanceBudgetExceeded { .. } => {
                    PyRuntimeError::new_err(error.to_string())
                }
                _ => symrs_error(error),
            })
    }

    /// Return the full-rank reduced row echelon generator matrix.
    #[getter]
    fn generator_rref(&self, py: Python<'_>) -> Vec<Vec<u64>> {
        py.detach(|| self.0.generator_rref().to_vec())
    }

    /// Return a basis for the orthogonal complement of the code.
    fn parity_check(&self, py: Python<'_>) -> Vec<Vec<u64>> {
        py.detach(|| self.0.parity_check())
    }

    /// Construct the dual code.
    fn dual(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.dual()))
    }

    /// Encode coefficients in the canonical generator basis, not the original rows.
    fn encode(&self, py: Python<'_>, message: Vec<u64>) -> PyResult<Vec<u64>> {
        py.detach(|| self.0.encode(&message)).map_err(symrs_error)
    }

    /// Return parity-check products; all zero exactly when word belongs to the code.
    fn syndrome(&self, py: Python<'_>, word: Vec<u64>) -> PyResult<Vec<u64>> {
        py.detach(|| self.0.syndrome(&word)).map_err(symrs_error)
    }
}

#[pymethods]
impl PyReedSolomonCode {
    /// Construct an evaluation code at distinct points in the supplied order.
    #[new]
    fn new(
        py: Python<'_>,
        characteristic: u64,
        dimension: usize,
        evaluation_points: Vec<u64>,
    ) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        py.detach(|| ReedSolomonCode::new(field, dimension, &evaluation_points))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn characteristic(&self) -> u64 {
        self.0.field().characteristic()
    }

    #[getter]
    fn length(&self) -> usize {
        self.0.length()
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    #[getter]
    fn evaluation_points(&self) -> Vec<u64> {
        self.0.evaluation_points().to_vec()
    }

    #[getter]
    fn minimum_distance(&self) -> usize {
        self.0.minimum_distance()
    }

    #[getter]
    fn correction_radius(&self) -> usize {
        self.0.correction_radius()
    }

    fn _repr_html_(&self) -> String {
        reed_solomon_display(
            &self.0,
            "ReedSolomonCode",
            "Polynomial evaluation code over a prime field",
            self.0.field().characteristic().to_string(),
        )
    }

    /// Encode a message polynomial given by its ascending coefficient sequence.
    fn encode(&self, py: Python<'_>, coefficients: Vec<u64>) -> PyResult<Vec<u64>> {
        py.detach(|| self.0.encode(&coefficients))
            .map_err(symrs_error)
    }

    /// Encode so that the first dimension positions equal the message.
    fn encode_systematic(&self, py: Python<'_>, message: Vec<u64>) -> PyResult<Vec<u64>> {
        py.detach(|| self.0.encode_systematic(&message))
            .map_err(symrs_error)
    }

    /// Return moment syndromes; all zero exactly when word belongs to the code.
    fn syndrome(&self, py: Python<'_>, word: Vec<u64>) -> PyResult<Vec<u64>> {
        py.detach(|| self.0.syndrome(&word)).map_err(symrs_error)
    }

    /// Test membership for a full-length word of canonical field residues.
    fn contains(&self, py: Python<'_>, word: Vec<u64>) -> PyResult<bool> {
        py.detach(|| self.0.contains(&word)).map_err(symrs_error)
    }

    /// Use Berlekamp–Massey decoding. Return (codeword, corrections), where each
    /// correction is (position, received_symbol - corrected_symbol mod p).
    /// Raise ValueError if no codeword is certified within the correction radius.
    fn decode(&self, py: Python<'_>, received: Vec<u64>) -> PyResult<Decoding<u64>> {
        py.detach(|| {
            self.0.decode(&received).map(|result| {
                let corrections = result
                    .corrections()
                    .iter()
                    .map(|correction| (correction.position(), *correction.magnitude()))
                    .collect();
                (result.codeword().to_vec(), corrections)
            })
        })
        .map_err(symrs_error)
    }
}

#[pymethods]
impl PyExtensionReedSolomonCode {
    #[new]
    fn new(
        py: Python<'_>,
        field: &PyFiniteExtField,
        dimension: usize,
        evaluation_points: Vec<Py<PyExtFieldElem>>,
    ) -> PyResult<Self> {
        py.detach(|| ReedSolomonCode::new(field.0.clone(), dimension, &symbols(&evaluation_points)))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn field(&self) -> PyFiniteExtField {
        PyFiniteExtField(self.0.field().clone())
    }

    #[getter]
    fn length(&self) -> usize {
        self.0.length()
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    #[getter]
    fn evaluation_points(&self) -> Vec<PyExtFieldElem> {
        self.0
            .evaluation_points()
            .iter()
            .cloned()
            .map(PyExtFieldElem)
            .collect()
    }

    #[getter]
    fn minimum_distance(&self) -> usize {
        self.0.minimum_distance()
    }

    #[getter]
    fn correction_radius(&self) -> usize {
        self.0.correction_radius()
    }

    fn _repr_html_(&self) -> String {
        reed_solomon_display(
            &self.0,
            "ExtensionReedSolomonCode",
            "Polynomial evaluation code over a finite extension field",
            self.0.field().cardinality().to_string(),
        )
    }

    /// Encode a message polynomial given by its ascending coefficient sequence.
    fn encode(
        &self,
        py: Python<'_>,
        coefficients: Vec<Py<PyExtFieldElem>>,
    ) -> PyResult<Vec<PyExtFieldElem>> {
        py.detach(|| self.0.encode(&symbols(&coefficients)))
            .map(|symbols| symbols.into_iter().map(PyExtFieldElem).collect())
            .map_err(symrs_error)
    }

    /// Encode so that the first dimension positions equal the message.
    fn encode_systematic(
        &self,
        py: Python<'_>,
        message: Vec<Py<PyExtFieldElem>>,
    ) -> PyResult<Vec<PyExtFieldElem>> {
        py.detach(|| self.0.encode_systematic(&symbols(&message)))
            .map(|symbols| symbols.into_iter().map(PyExtFieldElem).collect())
            .map_err(symrs_error)
    }

    /// Return moment syndromes; all zero exactly when word belongs to the code.
    fn syndrome(
        &self,
        py: Python<'_>,
        word: Vec<Py<PyExtFieldElem>>,
    ) -> PyResult<Vec<PyExtFieldElem>> {
        py.detach(|| self.0.syndrome(&symbols(&word)))
            .map(|symbols| symbols.into_iter().map(PyExtFieldElem).collect())
            .map_err(symrs_error)
    }

    fn contains(&self, py: Python<'_>, word: Vec<Py<PyExtFieldElem>>) -> PyResult<bool> {
        py.detach(|| self.0.contains(&symbols(&word)))
            .map_err(symrs_error)
    }

    /// Return the corrected word and corrections (position, received_symbol - corrected_symbol).
    fn decode(
        &self,
        py: Python<'_>,
        received: Vec<Py<PyExtFieldElem>>,
    ) -> PyResult<Decoding<PyExtFieldElem>> {
        py.detach(|| {
            self.0.decode(&symbols(&received)).map(|result| {
                let codeword = result
                    .codeword()
                    .iter()
                    .cloned()
                    .map(PyExtFieldElem)
                    .collect();
                let corrections = result
                    .corrections()
                    .iter()
                    .map(|correction| {
                        (
                            correction.position(),
                            PyExtFieldElem(correction.magnitude().clone()),
                        )
                    })
                    .collect();
                (codeword, corrections)
            })
        })
        .map_err(symrs_error)
    }
}

fn symbols(values: &[Py<PyExtFieldElem>]) -> Vec<ExtFieldElem> {
    values.iter().map(|value| value.get().0.clone()).collect()
}

fn reed_solomon_display<F: ReedSolomonField>(
    code: &ReedSolomonCode<F>,
    name: &str,
    description: &str,
    cardinality: String,
) -> String {
    html::card(
        name,
        description,
        &[
            ("Field size", cardinality),
            ("Length", code.length().to_string()),
            ("Dimension", code.dimension().to_string()),
            ("Minimum distance", code.minimum_distance().to_string()),
            ("Correction radius", code.correction_radius().to_string()),
        ],
    )
}
