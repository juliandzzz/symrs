use pyo3::prelude::*;
use symrs_qft::lattice::interop::{ChromaConfig, IldgFormat, ScidacChecksum};

use crate::{display::html::card, support::symrs_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyIldgFormat>()?;
    module.add_class::<PyScidacChecksum>()?;
    module.add_class::<PyChromaConfig>()
}

/// ILDG v1.0 su3gauge XML metadata with four lattice extents.
#[pyclass(frozen, eq, name = "IldgFormat", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyIldgFormat(IldgFormat);

#[pymethods]
impl PyIldgFormat {
    /// Construct metadata for 32- or 64-bit reals and [lx, ly, lz, lt].
    #[new]
    fn new(precision: u32, dimensions: [u32; 4]) -> PyResult<Self> {
        IldgFormat::new(precision, dimensions)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Read bounded ildgFormat XML and return IldgFormat. No schema is fetched.
    #[staticmethod]
    fn from_xml(py: Python<'_>, text: &str) -> PyResult<Self> {
        py.detach(|| IldgFormat::from_xml(text))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return ildgFormat v1.0 XML as str.
    fn to_xml(&self) -> String {
        self.0.to_xml()
    }

    /// Precision of a real component in bits (int).
    #[getter]
    fn precision(&self) -> u32 {
        self.0.precision()
    }

    /// Lattice extents [lx, ly, lz, lt] (list[int]).
    #[getter]
    fn dimensions(&self) -> Vec<u32> {
        self.0.dimensions().to_vec()
    }

    /// Expected byte length of ildg-binary-data, excluding LIME framing (int).
    #[getter]
    fn payload_bytes(&self) -> u64 {
        self.0.payload_bytes()
    }

    fn _repr_html_(&self) -> String {
        card(
            "ILDG format",
            "su3gauge version 1.0",
            &[
                ("Dimensions", format!("{:?}", self.0.dimensions())),
                ("Precision (bits)", self.precision().to_string()),
                ("Payload bytes", self.payload_bytes().to_string()),
            ],
        )
    }
}

/// SciDAC checksum metadata (two uint32 checksum words); does not verify payloads.
#[pyclass(frozen, eq, name = "ScidacChecksum", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyScidacChecksum(ScidacChecksum);

#[pymethods]
impl PyScidacChecksum {
    /// Construct SciDAC checksum metadata from two unsigned 32-bit words.
    #[new]
    fn new(suma: u32, sumb: u32) -> Self {
        Self(ScidacChecksum { suma, sumb })
    }

    /// Read scidacChecksum XML v1.0 and return ScidacChecksum.
    #[staticmethod]
    fn from_xml(py: Python<'_>, text: &str) -> PyResult<Self> {
        py.detach(|| ScidacChecksum::from_xml(text))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return scidacChecksum v1.0 XML as str, using hexadecimal words.
    fn to_xml(&self) -> String {
        self.0.to_xml()
    }

    /// First unsigned checksum word (int).
    #[getter]
    fn suma(&self) -> u32 {
        self.0.suma
    }

    /// Second unsigned checksum word (int).
    #[getter]
    fn sumb(&self) -> u32 {
        self.0.sumb
    }

    fn _repr_html_(&self) -> String {
        card(
            "SciDAC checksum",
            "XML metadata, not payload verification",
            &[
                ("suma", format!("{:08x}", self.suma())),
                ("sumb", format!("{:08x}", self.sumb())),
            ],
        )
    }
}

/// Chroma input metadata; opaque XML parameters are preserved, not executed.
#[pyclass(frozen, eq, name = "ChromaConfig", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyChromaConfig(ChromaConfig);

#[pymethods]
impl PyChromaConfig {
    /// Read Chroma input XML with Param/nrow and return ChromaConfig.
    /// An optional Cfg descriptor, action IDs, and inline measurements are indexed.
    /// Reject declarations such as DOCTYPE, external references, and unbounded input.
    /// The cfg_file is never opened.
    #[staticmethod]
    fn from_xml(py: Python<'_>, text: &str) -> PyResult<Self> {
        py.detach(|| ChromaConfig::from_xml(text))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return normalized XML as str (without comments or formatting whitespace).
    fn to_xml(&self) -> &str {
        self.0.to_xml()
    }

    /// Lattice extents [lx, ly, lz, lt] from Param/nrow (list[int]).
    #[getter]
    fn dimensions(&self) -> Vec<u32> {
        self.0.dimensions().to_vec()
    }

    /// Gauge configuration type, if recorded (str | None).
    #[getter]
    fn cfg_type(&self) -> Option<&str> {
        self.0.cfg_type()
    }

    /// Gauge configuration file label, if recorded (str | None).
    #[getter]
    fn cfg_file(&self) -> Option<&str> {
        self.0.cfg_file()
    }

    /// Ordered (Name, Frequency) pairs; absent frequencies are None.
    #[getter]
    fn inline_measurements(&self) -> Vec<(&str, Option<u32>)> {
        self.0
            .inline_measurements()
            .iter()
            .map(|m| (m.name.as_str(), m.frequency))
            .collect()
    }

    /// FermAct identifiers under FermionAction, in document order (list[str]).
    #[getter]
    fn fermion_actions(&self) -> Vec<&str> {
        self.0
            .fermion_actions()
            .iter()
            .map(String::as_str)
            .collect()
    }

    /// Name identifiers under GaugeAction, in document order (list[str]).
    #[getter]
    fn gauge_actions(&self) -> Vec<&str> {
        self.0.gauge_actions().iter().map(String::as_str).collect()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Chroma configuration",
            "Input metadata",
            &[
                ("Dimensions", format!("{:?}", self.0.dimensions())),
                ("Gauge actions", self.0.gauge_actions().join(", ")),
                ("Fermion actions", self.0.fermion_actions().join(", ")),
                (
                    "Inline measurements",
                    self.0.inline_measurements().len().to_string(),
                ),
            ],
        )
    }
}
