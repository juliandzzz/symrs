use pyo3::prelude::*;
use symrs_qft::lattice::interop::{
    CorrelatorSample, CorrelatorSeries, ExchangeOperator, LatticeExchange, parse_exchange_json,
    parse_exchange_xml, write_exchange_json, write_exchange_xml,
};

use super::super::{
    irreps::PyLatticeInterpolator,
    wick::{PyWickField, PyWickOperator},
};
use crate::{display::html::card, support::symrs_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLatticeExchange>()?;
    module.add_class::<PyExchangeOperator>()?;
    module.add_class::<PyCorrelatorSeries>()
}

/// Portable v1 operator/correlator exchange, not a native Grid/GPT or Redstar file.
#[pyclass(frozen, eq, name = "LatticeExchange", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyLatticeExchange(LatticeExchange);

#[pymethods]
impl PyLatticeExchange {
    /// Assemble a document from sequences of ExchangeOperator and CorrelatorSeries.
    /// All source/sink IDs must resolve to unique operators.
    #[new]
    fn new(
        py: Python<'_>,
        operators: Vec<PyRef<'_, PyExchangeOperator>>,
        correlators: Vec<PyRef<'_, PyCorrelatorSeries>>,
    ) -> PyResult<Self> {
        let operators = operators.iter().map(|op| op.0.clone()).collect();
        let correlators = correlators.iter().map(|series| series.0.clone()).collect();
        py.detach(|| LatticeExchange::new(operators, correlators))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return LatticeExchange from JSON carrying schema "symrs.lattice.exchange/1".
    /// Native Grid/GPT files are not supported.
    #[staticmethod]
    fn from_json(py: Python<'_>, text: &str) -> PyResult<Self> {
        py.detach(|| parse_exchange_json(text))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return LatticeExchange from portable <latticeExchange version="1"> XML.
    /// Native HadSpec Redstar files are not supported.
    #[staticmethod]
    fn from_xml(py: Python<'_>, text: &str) -> PyResult<Self> {
        py.detach(|| parse_exchange_xml(text))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return portable JSON as str, not native Grid/GPT serialization.
    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| write_exchange_json(&self.0))
            .map_err(symrs_error)
    }

    /// Return portable XML as str, not native HadSpec Redstar serialization.
    fn to_xml(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| write_exchange_xml(&self.0))
            .map_err(symrs_error)
    }

    /// Named operators in document order (list[ExchangeOperator]).
    #[getter]
    fn operators(&self) -> Vec<PyExchangeOperator> {
        self.0
            .operators()
            .iter()
            .cloned()
            .map(PyExchangeOperator)
            .collect()
    }

    /// Two-point correlators in document order (list[CorrelatorSeries]).
    #[getter]
    fn correlators(&self) -> Vec<PyCorrelatorSeries> {
        self.0
            .correlators()
            .iter()
            .cloned()
            .map(PyCorrelatorSeries)
            .collect()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Lattice exchange",
            "Portable v1",
            &[
                ("Operators", self.0.operators().len().to_string()),
                ("Correlators", self.0.correlators().len().to_string()),
            ],
        )
    }
}

/// An operator ID, integer momentum, and optional cubic and Wick data.
#[pyclass(frozen, eq, name = "ExchangeOperator", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyExchangeOperator(ExchangeOperator);

#[pymethods]
impl PyExchangeOperator {
    /// Construct a descriptor without a Wick word; use from_wick to attach one.
    #[new]
    #[pyo3(signature = (id, momentum, interpolator=None))]
    fn new(
        id: String,
        momentum: [i64; 3],
        interpolator: Option<&PyLatticeInterpolator>,
    ) -> PyResult<Self> {
        ExchangeOperator::new(id, momentum, interpolator.map(|i| i.0), None)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return ExchangeOperator carrying an exact Wick field word.
    /// Only a single unit-coefficient, tensor-free Wick monomial is supported.
    /// Momentum and cubic metadata are supplied independently.
    #[staticmethod]
    #[pyo3(signature = (id, momentum, operator, interpolator=None))]
    fn from_wick(
        id: String,
        momentum: [i64; 3],
        operator: &PyWickOperator,
        interpolator: Option<&PyLatticeInterpolator>,
    ) -> PyResult<Self> {
        ExchangeOperator::from_wick(id, momentum, interpolator.map(|i| i.0), &operator.0)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the exact WickOperator, or raise ValueError if fields are unspecified.
    fn to_wick(&self) -> PyResult<PyWickOperator> {
        self.0.to_wick().map(PyWickOperator).map_err(symrs_error)
    }

    /// Unique source/sink reference ID (str).
    #[getter]
    fn id(&self) -> &str {
        self.0.id()
    }

    /// Integer spatial momentum [px, py, pz] (list[int]).
    #[getter]
    fn momentum(&self) -> Vec<i64> {
        self.0.momentum().to_vec()
    }

    /// Exact cubic seed metadata (LatticeInterpolator | None), not an irrep label.
    #[getter]
    fn interpolator(&self) -> Option<PyLatticeInterpolator> {
        self.0.interpolator().map(PyLatticeInterpolator)
    }

    /// Ordered Wick word (list[WickField] | None); an empty list denotes the identity.
    #[getter]
    fn fields(&self) -> Option<Vec<PyWickField>> {
        self.0
            .fields()
            .map(|fields| fields.iter().cloned().map(PyWickField).collect())
    }

    fn _repr_html_(&self) -> String {
        card(
            "Exchange operator",
            self.id(),
            &[
                ("Momentum", format!("{:?}", self.0.momentum())),
                (
                    "Cubic seed",
                    if self.0.interpolator().is_some() {
                        "present"
                    } else {
                        "unspecified"
                    }
                    .into(),
                ),
                (
                    "Wick fields",
                    self.0
                        .fields()
                        .map_or_else(|| "unspecified".into(), |fields| fields.len().to_string()),
                ),
            ],
        )
    }
}

/// Ordered two-point correlator with finite complex time samples.
#[pyclass(frozen, eq, name = "CorrelatorSeries", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyCorrelatorSeries(CorrelatorSeries);

#[pymethods]
impl PyCorrelatorSeries {
    /// Construct from source/sink IDs and a sequence of (time, real, imag) triples.
    /// Time coordinates must strictly increase; real and imaginary parts are binary64.
    #[new]
    fn new(source: String, sink: String, samples: Vec<(u32, f64, f64)>) -> PyResult<Self> {
        let samples = samples
            .into_iter()
            .map(|(time, real, imag)| CorrelatorSample { time, real, imag })
            .collect();
        CorrelatorSeries::new(source, sink, samples)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Source operator ID (str).
    #[getter]
    fn source(&self) -> &str {
        self.0.source()
    }

    /// Sink operator ID (str).
    #[getter]
    fn sink(&self) -> &str {
        self.0.sink()
    }

    /// Ordered (time, real, imag) samples (list[tuple[int, float, float]]).
    #[getter]
    fn samples(&self) -> Vec<(u32, f64, f64)> {
        self.0
            .samples()
            .iter()
            .map(|s| (s.time, s.real, s.imag))
            .collect()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Two-point correlator",
            "Complex time series",
            &[
                ("Source", self.source().into()),
                ("Sink", self.sink().into()),
                ("Samples", self.0.samples().len().to_string()),
            ],
        )
    }
}
