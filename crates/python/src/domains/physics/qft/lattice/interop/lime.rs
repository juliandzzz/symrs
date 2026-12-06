use pyo3::{prelude::*, types::PyBytes};
use symrs_qft::lattice::interop::{self, LimeRecord};

use crate::{display::html::card, support::symrs_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLimeRecord>()?;
    module.add_function(wrap_pyfunction!(decode_lime, module)?)?;
    module.add_function(wrap_pyfunction!(encode_lime, module)?)
}

/// One LIME v1 record containing an opaque byte payload.
#[pyclass(frozen, eq, name = "LimeRecord", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyLimeRecord(LimeRecord);

#[pymethods]
impl PyLimeRecord {
    /// Construct a record. The type must be 1–127 printable ASCII bytes.
    #[new]
    #[pyo3(signature = (record_type, payload, message_begin=true, message_end=true))]
    fn new(
        py: Python<'_>,
        record_type: &str,
        payload: &[u8],
        message_begin: bool,
        message_end: bool,
    ) -> PyResult<Self> {
        py.detach(|| LimeRecord::new(record_type, payload, message_begin, message_end))
            .map(Self)
            .map_err(symrs_error)
    }

    /// LIME record name (str).
    #[getter]
    fn record_type(&self) -> &str {
        self.0.record_type()
    }

    /// Record data with no LIME header or padding (bytes).
    #[getter]
    fn payload<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.0.payload())
    }

    /// Whether this record starts a LIME message (bool).
    #[getter]
    fn message_begin(&self) -> bool {
        self.0.message_begin()
    }

    /// Whether this record ends a LIME message (bool).
    #[getter]
    fn message_end(&self) -> bool {
        self.0.message_end()
    }

    fn __repr__(&self) -> String {
        format!(
            "LimeRecord(type={:?}, payload_bytes={}, message_begin={}, message_end={})",
            self.record_type(),
            self.0.payload().len(),
            self.message_begin(),
            self.message_end()
        )
    }

    fn _repr_html_(&self) -> String {
        card(
            "LIME record",
            self.record_type(),
            &[
                ("Payload bytes", self.0.payload().len().to_string()),
                ("Message begin", self.message_begin().to_string()),
                ("Message end", self.message_end().to_string()),
            ],
        )
    }
}

/// Decode a complete LIME v1 stream from bytes and return list[LimeRecord].
/// Reject invalid headers, padding, and message boundaries with ValueError.
#[pyfunction]
fn decode_lime(py: Python<'_>, data: &[u8]) -> PyResult<Vec<PyLimeRecord>> {
    py.detach(|| interop::decode_lime(data))
        .map(|records| records.into_iter().map(PyLimeRecord).collect())
        .map_err(symrs_error)
}

/// Encode a sequence of LimeRecord into bytes (LIME v1).
/// Reject incomplete or nested messages with ValueError.
#[pyfunction]
fn encode_lime<'py>(
    py: Python<'py>,
    records: Vec<PyRef<'_, PyLimeRecord>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let records: Vec<_> = records.iter().map(|record| record.0.clone()).collect();
    let data = py
        .detach(|| interop::encode_lime(&records))
        .map_err(symrs_error)?;
    Ok(PyBytes::new(py, &data))
}
