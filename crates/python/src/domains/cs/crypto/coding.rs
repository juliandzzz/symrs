//! Linear and Reed–Solomon evaluation codes over prime fields.

use pyo3::prelude::*;
use symrs_algebra::modular::finite_field::PrimeField;
use symrs_crypto::coding::{LinearCode, ReedSolomonCode};

use crate::display::html;
use crate::support::symrs_error;

type Decoding = (Vec<u64>, Vec<(usize, u64)>);

/// A linear code given by its generator row space over F_p.
/// Input symbols are canonical residues 0 <= x < p.
#[pyclass(frozen, eq, name = "LinearCode", module = "symrs.crypto")]
#[derive(PartialEq)]
pub(super) struct PyLinearCode(pub(super) LinearCode);

/// A generalized Reed–Solomon code evaluating degree < dimension polynomials.
/// Input symbols and evaluation points are canonical residues 0 <= x < p.
#[pyclass(frozen, name = "ReedSolomonCode", module = "symrs.crypto")]
pub(super) struct PyReedSolomonCode(pub(super) ReedSolomonCode<PrimeField>);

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
        html::card(
            "ReedSolomonCode",
            "Polynomial evaluation code over a prime field",
            &[
                (
                    "Characteristic",
                    self.0.field().characteristic().to_string(),
                ),
                ("Length", self.0.length().to_string()),
                ("Dimension", self.0.dimension().to_string()),
                ("Minimum distance", self.0.minimum_distance().to_string()),
                ("Correction radius", self.0.correction_radius().to_string()),
            ],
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
    fn decode(&self, py: Python<'_>, received: Vec<u64>) -> PyResult<Decoding> {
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
