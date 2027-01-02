//! Ordered SYMS frames share one transactional dictionary per direction.

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use symrs_distributed::wire::{
    ProofStreamDecoder, ProofStreamEncoder, StreamDecoder, StreamEncoder, StreamStats,
};
use symrs_verify::certificates::ProofWitness;

use crate::algebra::PyPolynomial;
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStreamEncoder>()?;
    module.add_class::<PyStreamDecoder>()
}

/// Encode one SYMS frame at a time, sharing names and nodes across values.
#[pyclass(name = "StreamEncoder", module = "symrs.interop")]
struct PyStreamEncoder(StreamEncoder);

#[pymethods]
impl PyStreamEncoder {
    #[new]
    fn new() -> Self {
        Self(StreamEncoder::new())
    }

    /// Encode exact structure and attached domain conditions.
    fn encode_expr<'py>(
        &mut self,
        py: Python<'py>,
        value: &PyExpr,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let frame = py
            .detach(|| self.0.encode_expr(&value.inner))
            .map_err(symrs_error)?;
        Ok(PyBytes::new(py, &frame))
    }

    /// Send the canonical polynomial, not the presentation order of Python variables.
    fn encode_polynomial<'py>(
        &mut self,
        py: Python<'py>,
        value: &PyPolynomial,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let frame = py
            .detach(|| self.0.encode_polynomial(value.as_polynomial()))
            .map_err(symrs_error)?;
        Ok(PyBytes::new(py, &frame))
    }

    /// Validate and encode witness JSON as returned by export_proof_witness.
    fn encode_proof<'py>(&mut self, py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyBytes>> {
        let frame = py.detach(|| {
            let proof = ProofWitness::from_json(text).map_err(symrs_error)?;
            self.0.encode_proof(&proof).map_err(symrs_error)
        })?;
        Ok(PyBytes::new(py, &frame))
    }

    fn _repr_html_(&self) -> String {
        summary("SYMS encoder", self.0.stats())
    }
}

/// Decode frames in transmission order. Rejected frames do not advance the dictionary.
#[pyclass(name = "StreamDecoder", module = "symrs.interop")]
struct PyStreamDecoder(StreamDecoder);

#[pymethods]
impl PyStreamDecoder {
    #[new]
    #[pyo3(signature = (*, max_json_bytes=None))]
    fn new(max_json_bytes: Option<usize>) -> Self {
        let mut decoder = StreamDecoder::new();
        if let Some(limit) = max_json_bytes {
            decoder = decoder.with_max_json_bytes(limit);
        }
        Self(decoder)
    }

    fn decode_expr(&mut self, py: Python<'_>, frame: &[u8]) -> PyResult<PyExpr> {
        py.detach(|| self.0.decode_expr(frame))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn decode_polynomial(&mut self, py: Python<'_>, frame: &[u8]) -> PyResult<PyPolynomial> {
        py.detach(|| {
            let polynomial = self.0.decode_polynomial(frame).map_err(symrs_error)?;
            let ring = polynomial.variables().to_vec();
            PyPolynomial::from_polynomial(polynomial, ring)
        })
    }

    /// Replay the witness and return canonical JSON for parse_proof_witness.
    fn decode_proof(&mut self, py: Python<'_>, frame: &[u8]) -> PyResult<String> {
        py.detach(|| {
            self.0
                .decode_proof(frame)
                .map_err(symrs_error)?
                .to_json()
                .map_err(symrs_error)
        })
    }

    fn _repr_html_(&self) -> String {
        summary("SYMS decoder", self.0.stats())
    }
}

fn summary(title: &str, stats: StreamStats) -> String {
    html::card(
        title,
        "Committed stream dictionary",
        &[
            ("Frames", stats.frames.to_string()),
            ("Nodes", stats.nodes.to_string()),
            ("Symbols", stats.symbols.to_string()),
        ],
    )
}
