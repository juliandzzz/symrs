//! Exact rational neural-network evaluation and property verification.

use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_ml::equivariance::robustness::{
    Activation, BoundOutcome, ExactOutcome, Halfspace, Interval, Layer, Network,
};
use symrs_verify::{SmtBackend, SmtSolver};

use super::{fractions, rational_rows, rationals};
use crate::coerce::{fraction, rational};
use crate::solvers::roots::RealRoot;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNetwork>()?;
    module.add_class::<PyLayer>()?;
    module.add_class::<PyActivation>()?;
    module.add_class::<PyInterval>()?;
    module.add_class::<PyHalfspace>()
}

/// A feedforward network of exact affine and ReLU layers.
#[pyclass(frozen, name = "Network", module = "symrs.ml.equivariance")]
struct PyNetwork(Network);

#[pymethods]
impl PyNetwork {
    #[new]
    fn new(layers: Vec<PyRef<'_, PyLayer>>) -> PyResult<Self> {
        Network::new(layers.iter().map(|layer| layer.0.clone()).collect())
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn input_dimension(&self) -> usize {
        self.0.input_dimension()
    }

    #[getter]
    fn output_dimension(&self) -> usize {
        self.0.output_dimension()
    }

    fn evaluate(&self, py: Python<'_>, input: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let input = rationals(input)?;
        let output = py.detach(|| self.0.evaluate(&input)).map_err(symrs_error)?;
        fractions(py, &output)
    }

    /// Propagate an exact interval enclosure. Return (certified, enclosure);
    /// a false status is inconclusive, not a counterexample.
    fn certify_box(
        &self,
        py: Python<'_>,
        input: Vec<PyRef<'_, PyInterval>>,
        property: &PyHalfspace,
    ) -> PyResult<(bool, PyInterval)> {
        let input: Vec<_> = input.iter().map(|axis| axis.0.clone()).collect();
        py.detach(|| self.0.certify_box(&input, &property.0))
            .map(bound_outcome)
            .map_err(symrs_error)
    }

    /// Enclose the linear output over an L-infinity ball via a Lipschitz bound.
    fn certify_l_infinity_ball(
        &self,
        py: Python<'_>,
        center: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        property: &PyHalfspace,
    ) -> PyResult<(bool, PyInterval)> {
        let (center, radius) = (rationals(center)?, rational(radius)?);
        py.detach(|| self.0.certify_l_infinity_ball(&center, radius, &property.0))
            .map(bound_outcome)
            .map_err(symrs_error)
    }

    /// Check for a strict violation on a closed polytope using exact real SMT.
    /// Return a status tag and an exact violating point, unknown reason, or None.
    #[pyo3(signature = (domain, property, *, backend = "cad"))]
    fn verify_polytope(
        &self,
        py: Python<'_>,
        domain: Vec<PyRef<'_, PyHalfspace>>,
        property: &PyHalfspace,
        backend: &str,
    ) -> PyResult<Py<PyAny>> {
        let backend = match backend {
            "cad" => SmtBackend::Cad,
            "nlsat" => SmtBackend::Nlsat,
            _ => return Err(PyValueError::new_err("backend must be cad or nlsat")),
        };
        let solver = SmtSolver::default().with_backend(backend);
        let domain: Vec<_> = domain.iter().map(|facet| facet.0.clone()).collect();
        let outcome = py
            .detach(|| self.0.verify_polytope(&domain, &property.0, &solver))
            .map_err(symrs_error)?;
        match outcome {
            ExactOutcome::Certified => ("certified", py.None()).into_py_any(py),
            ExactOutcome::Counterexample(point) => {
                let point: Vec<_> = point
                    .into_iter()
                    .map(|value| RealRoot {
                        value,
                        multiplicity: None,
                    })
                    .collect();
                ("counterexample", point).into_py_any(py)
            }
            ExactOutcome::Unknown(reason) => ("unknown", reason.to_string()).into_py_any(py),
        }
    }
}

/// A rectangular exact affine map followed by an optional componentwise ReLU.
#[pyclass(frozen, name = "Layer", module = "symrs.ml.equivariance")]
struct PyLayer(Layer);

#[pymethods]
impl PyLayer {
    #[new]
    fn new(
        py: Python<'_>,
        weights: &Bound<'_, PyAny>,
        biases: &Bound<'_, PyAny>,
        activation: PyActivation,
    ) -> PyResult<Self> {
        let weights = rational_rows(weights)?;
        let biases = rationals(biases)?;
        py.detach(|| Layer::new(weights, biases, activation.into()))
            .map(Self)
            .map_err(symrs_error)
    }
}

/// The componentwise function applied after the affine part of a layer.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "Activation",
    module = "symrs.ml.equivariance"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyActivation {
    Identity,
    Relu,
}

impl From<PyActivation> for Activation {
    fn from(value: PyActivation) -> Self {
        match value {
            PyActivation::Identity => Self::Identity,
            PyActivation::Relu => Self::Relu,
        }
    }
}

/// A nonempty closed interval with rational endpoints.
#[pyclass(frozen, eq, name = "Interval", module = "symrs.ml.equivariance")]
#[derive(PartialEq, Eq)]
struct PyInterval(Interval);

#[pymethods]
impl PyInterval {
    #[new]
    fn new(lower: &Bound<'_, PyAny>, upper: &Bound<'_, PyAny>) -> PyResult<Self> {
        Interval::new(rational(lower)?, rational(upper)?)
            .map(Self)
            .map_err(symrs_error)
    }

    fn endpoints(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (lower, upper) = self.0.endpoints();
        Ok((fraction(py, lower)?, fraction(py, upper)?))
    }
}

/// An inclusive linear bound usable as an input constraint or an output property.
#[pyclass(frozen, name = "Halfspace", module = "symrs.ml.equivariance")]
struct PyHalfspace(Halfspace);

#[pymethods]
impl PyHalfspace {
    #[new]
    fn new(coefficients: &Bound<'_, PyAny>, bound: &Bound<'_, PyAny>) -> PyResult<Self> {
        Halfspace::new(rationals(coefficients)?, rational(bound)?)
            .map(Self)
            .map_err(symrs_error)
    }
}

fn bound_outcome(outcome: BoundOutcome) -> (bool, PyInterval) {
    match outcome {
        BoundOutcome::Certified(range) => (true, PyInterval(range)),
        BoundOutcome::Unknown(range) => (false, PyInterval(range)),
    }
}
