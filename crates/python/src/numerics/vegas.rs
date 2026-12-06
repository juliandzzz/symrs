//! Adaptive VEGAS Monte Carlo integration over unit cubes and channel trees.

use std::cell::RefCell;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule};
use symrs::{IterationEstimate, NumericalIntegrator, Sample, VegasError, VegasResult, VegasRng};

use crate::display::html;

/// One draw from a VEGAS grid.
#[pyclass(frozen, name = "Sample", module = "symrs")]
pub struct PySample {
    pub(crate) inner: Sample,
}

impl PySample {
    fn new(inner: Sample) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySample {
    /// Continuous coordinates in the unit cube, in channel order.
    #[getter]
    fn c(&self) -> Vec<f64> {
        self.inner.c.clone()
    }

    /// Channel indices from the root to the selected leaf.
    #[getter]
    fn d(&self) -> Vec<usize> {
        self.inner.d.clone()
    }

    /// Inverse density of the importance map at this draw.
    #[getter]
    fn weight(&self) -> f64 {
        self.inner.weight
    }

    fn __repr__(&self) -> String {
        format!(
            "Sample(c={:?}, d={:?}, weight={})",
            self.inner.c, self.inner.d, self.inner.weight
        )
    }

    fn _repr_html_(&self) -> String {
        let coordinates = self
            .inner
            .c
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let channels = self
            .inner
            .d
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" → ");
        html::card(
            "VEGAS sample",
            "Draw from the importance map",
            &[
                ("Continuous coordinates", format!("({coordinates})")),
                (
                    "Channel path",
                    if channels.is_empty() {
                        "Root".to_owned()
                    } else {
                        channels
                    },
                ),
                ("Inverse density", self.inner.weight.to_string()),
            ],
        )
    }
}

/// Estimate from one batch of training samples.
#[pyclass(frozen, name = "IterationEstimate", module = "symrs")]
pub struct PyIterationEstimate {
    inner: IterationEstimate,
}

#[pymethods]
impl PyIterationEstimate {
    /// Mean of the Jacobian-weighted integrand.
    #[getter]
    fn avg(&self) -> f64 {
        self.inner.avg
    }

    /// Estimated standard error of the mean; infinite when a continuous
    /// iteration observed no variation and cannot certify a zero error.
    #[getter]
    fn err(&self) -> f64 {
        self.inner.err
    }

    /// Number of integrand evaluations in this batch.
    #[getter]
    fn evaluations(&self) -> usize {
        self.inner.evaluations
    }

    fn __repr__(&self) -> String {
        format!(
            "IterationEstimate(avg={}, err={}, evaluations={})",
            self.inner.avg, self.inner.err, self.inner.evaluations
        )
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "VEGAS iteration",
            "Estimate from one training batch",
            &[
                (
                    "Mean ± standard error",
                    format!("{} ± {}", self.inner.avg, self.inner.err),
                ),
                ("Evaluations", self.inner.evaluations.to_string()),
            ],
        )
    }
}

/// Inverse-variance weighted result over VEGAS iterations.
#[pyclass(frozen, name = "VegasResult", module = "symrs")]
pub struct PyVegasResult {
    inner: VegasResult,
}

#[pymethods]
impl PyVegasResult {
    /// Combined integral estimate.
    #[getter]
    fn avg(&self) -> f64 {
        self.inner.avg
    }

    /// Estimated standard error of the combined mean; infinite when no
    /// iteration produced a finite error estimate.
    #[getter]
    fn err(&self) -> f64 {
        self.inner.err
    }

    /// Chi-squared statistic for consistency between iterations.
    #[getter]
    fn chi_sq(&self) -> f64 {
        self.inner.chi_sq
    }

    /// Chi-squared per degree of freedom, zero when there is no degree of freedom.
    #[getter]
    fn chi_sq_per_dof(&self) -> f64 {
        self.inner.chi_sq_per_dof
    }

    /// Total number of integrand evaluations.
    #[getter]
    fn evaluations(&self) -> usize {
        self.inner.evaluations
    }

    fn __repr__(&self) -> String {
        format!(
            "VegasResult(avg={}, err={}, chi_sq={}, chi_sq_per_dof={}, evaluations={})",
            self.inner.avg,
            self.inner.err,
            self.inner.chi_sq,
            self.inner.chi_sq_per_dof,
            self.inner.evaluations
        )
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "VEGAS integration",
            "Adaptive Monte Carlo estimate",
            &[
                (
                    "Estimate ± standard error",
                    format!("{} ± {}", self.inner.avg, self.inner.err),
                ),
                (
                    "χ²/dof (0 if undefined)",
                    self.inner.chi_sq_per_dof.to_string(),
                ),
                ("χ²", self.inner.chi_sq.to_string()),
                ("Iterations", self.inner.iterations.len().to_string()),
                ("Evaluations", self.inner.evaluations.to_string()),
            ],
        )
    }
}

/// Adaptive importance sampling over a unit cube or a discrete channel tree.
///
/// A discrete node integrates the sum of its child integrals. Integrands
/// receive a [`Sample`] and return the unweighted value; the integrator applies
/// [`Sample::weight`] itself.
#[pyclass(name = "NumericalIntegrator", module = "symrs")]
pub struct PyNumericalIntegrator {
    inner: NumericalIntegrator,
    sample_rng: VegasRng,
}

impl PyNumericalIntegrator {
    fn from_inner(inner: NumericalIntegrator) -> Self {
        Self {
            inner,
            sample_rng: VegasRng::new(0),
        }
    }
}

#[pymethods]
impl PyNumericalIntegrator {
    /// Builds a uniform importance map on `[0, 1]^dims` with `bins` bins per axis.
    #[staticmethod]
    #[pyo3(signature = (dims, bins = 64))]
    fn continuous(dims: usize, bins: usize) -> PyResult<Self> {
        NumericalIntegrator::continuous(dims, bins)
            .map(Self::from_inner)
            .map_err(vegas_error)
    }

    /// Builds a discrete selector from a channel count or an iterable of channel integrators.
    ///
    /// An integer builds that many independent unit channels; any iterable
    /// supplies the channel integrators directly.
    #[staticmethod]
    fn discrete(bins: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(count) = bins.extract::<usize>() {
            let channels = (0..count).map(|_| NumericalIntegrator::unit()).collect();
            return NumericalIntegrator::discrete(channels)
                .map(Self::from_inner)
                .map_err(vegas_error);
        }
        let mut channels = Vec::new();
        for channel in bins.try_iter()? {
            let channel = channel?;
            let channel = channel.cast::<Self>().map_err(|_| {
                PyTypeError::new_err("channels must be NumericalIntegrator instances")
            })?;
            channels.push(channel.borrow().inner.clone());
        }
        NumericalIntegrator::discrete(channels)
            .map(Self::from_inner)
            .map_err(vegas_error)
    }

    /// Builds a unit leaf with no coordinates and integral equal to its value.
    #[staticmethod]
    fn unit() -> Self {
        Self::from_inner(NumericalIntegrator::unit())
    }

    /// Returns a copy seeded for integration and default manual sampling.
    fn with_seed(&self, seed: u64) -> Self {
        Self {
            inner: self.inner.clone().with_seed(seed),
            sample_rng: VegasRng::new(seed),
        }
    }

    /// Draws independent samples without training the map.
    ///
    /// With no explicit `seed`, draws advance this integrator's seeded sample
    /// stream, so successive calls differ; an explicit seed stays repeatable.
    #[pyo3(signature = (n_samples, seed = None))]
    fn sample(&mut self, n_samples: usize, seed: Option<u64>) -> PyResult<Vec<PySample>> {
        let mut explicit = seed.map(VegasRng::new);
        let rng = match explicit.as_mut() {
            Some(rng) => rng,
            None => &mut self.sample_rng,
        };
        self.inner
            .sample(n_samples, rng)
            .map(|samples| samples.into_iter().map(PySample::new).collect())
            .map_err(vegas_error)
    }

    /// Trains the current map with unweighted values and returns the batch estimate.
    fn add_training_samples(
        &mut self,
        samples: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<PyIterationEstimate> {
        let mut drawn = Vec::new();
        for sample in samples.try_iter()? {
            let sample = sample?;
            let sample = sample
                .cast::<PySample>()
                .map_err(|_| PyTypeError::new_err("samples must be Sample instances"))?;
            drawn.push(sample.borrow().inner.clone());
        }
        let mut weights = Vec::new();
        for value in values.try_iter()? {
            weights.push(value?.extract::<f64>()?);
        }
        self.inner
            .add_training_samples(&drawn, &weights)
            .map(|inner| PyIterationEstimate { inner })
            .map_err(vegas_error)
    }

    /// Refines the map using pending training, then clears the histograms.
    #[pyo3(signature = (damping = 1.5))]
    fn update(&mut self, damping: f64) -> PyResult<()> {
        self.inner.update(damping).map_err(vegas_error)
    }

    /// Integrates with per-iteration map refinement.
    ///
    /// A continuous run that observes no variation reports an infinite
    /// standard error: a finite sample cannot certify a zero integral, so
    /// increase the sample count or rescale the integrand when this occurs.
    ///
    /// For a one-dimensional continuous map, a first iteration with no
    /// variation probes the interior knots and seeds a narrow band around a
    /// detected feature. The callback budget stays `n_iter * n_samples`.
    #[pyo3(signature = (integrand, n_iter = 8, n_samples = 10_000, damping = 1.5))]
    fn integrate(
        &mut self,
        py: Python<'_>,
        integrand: &Bound<'_, PyAny>,
        n_iter: usize,
        n_samples: usize,
        damping: f64,
    ) -> PyResult<PyVegasResult> {
        if !integrand.is_callable() {
            return Err(PyTypeError::new_err("integrand must be callable"));
        }
        let failure = RefCell::new(None::<PyErr>);
        let result = self.inner.integrate(n_iter, n_samples, damping, |sample| {
            if failure.borrow().is_some() {
                return f64::NAN;
            }
            let value = Py::new(py, PySample::new(sample.clone()))
                .and_then(|sample| integrand.call1((sample,)))
                .and_then(|value| value.extract::<f64>());
            match value {
                Ok(value) => value,
                Err(error) => {
                    *failure.borrow_mut() = Some(error);
                    f64::NAN
                }
            }
        });
        if let Some(error) = failure.into_inner() {
            return Err(error);
        }
        result
            .map(|inner| PyVegasResult { inner })
            .map_err(vegas_error)
    }

    /// Exports the map, pending training, and driver RNG as versioned bytes.
    ///
    /// The manual sampling stream is not part of the kernel snapshot.
    fn export_grid<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.export_grid())
    }

    /// Restores a snapshot created by `export_grid`.
    #[staticmethod]
    fn import_grid(data: Vec<u8>) -> PyResult<Self> {
        NumericalIntegrator::import_grid(&data)
            .map(Self::from_inner)
            .map_err(vegas_error)
    }

    /// Merges pending training from an identical sampling map.
    fn merge(&mut self, other: PyRef<'_, Self>) -> PyResult<()> {
        self.inner.merge(&other.inner).map_err(vegas_error)
    }

    fn __repr__(&self) -> String {
        "NumericalIntegrator()".to_owned()
    }
}

fn vegas_error(error: VegasError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Registers the VEGAS classes on the extension module.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySample>()?;
    module.add_class::<PyIterationEstimate>()?;
    module.add_class::<PyVegasResult>()?;
    module.add_class::<PyNumericalIntegrator>()?;
    Ok(())
}
