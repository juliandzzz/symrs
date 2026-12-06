//! Linear diffusion schedules, their conditional Gaussian kernels, and score losses.

use pyo3::prelude::*;
use symrs_ml::generative::{self, DiffusionPath, GaussianKernel};

use crate::coerce::{Scalar, Variable, expressions, rational, scalars, variables};
use crate::core::PyExpr;
use crate::math::sde::SdeSystem;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDiffusionPath>()?;
    module.add_class::<PyGaussianKernel>()?;
    module.add_function(wrap_pyfunction!(denoising_score_loss, module)?)?;
    module.add_function(wrap_pyfunction!(implicit_score_loss, module)?)?;
    module.add_function(wrap_pyfunction!(sliced_score_loss, module)?)?;
    module.add_function(wrap_pyfunction!(likelihood_weighted_dsm, module)?)?;
    module.add_function(wrap_pyfunction!(standard_normal_terminal_kl, module)?)
}

/// An exact scalar schedule for a linear diffusion.
#[pyclass(eq, frozen, name = "DiffusionPath", module = "symrs.ml.generative")]
#[derive(PartialEq)]
struct PyDiffusionPath(DiffusionPath);

#[pymethods]
impl PyDiffusionPath {
    /// Variance preservation with linear beta on `[0, 1]`.
    #[staticmethod]
    fn vp(
        time: Variable,
        beta_start: &Bound<'_, PyAny>,
        beta_end: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        DiffusionPath::vp(time.0, rational(beta_start)?, rational(beta_end)?)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Variance exploding with exponential sigma on the nonnegative clock.
    #[staticmethod]
    fn ve(time: Variable, sigma_min: &Bound<'_, PyAny>, rate: &Bound<'_, PyAny>) -> PyResult<Self> {
        DiffusionPath::ve(time.0, rational(sigma_min)?, rational(rate)?)
            .map(Self)
            .map_err(symrs_error)
    }

    /// EDM corruption parameterized by the ascending noise level.
    #[staticmethod]
    fn edm(time: Variable) -> Self {
        Self(DiffusionPath::edm(time.0))
    }

    /// Straight data-to-noise interpolation on `[0, 1]`.
    #[staticmethod]
    fn rectified(time: Variable) -> Self {
        Self(DiffusionPath::rectified(time.0))
    }

    /// Kernel from time zero to the symbolic schedule clock.
    fn kernel(&self, py: Python<'_>) -> PyGaussianKernel {
        py.detach(|| PyGaussianKernel(self.0.kernel()))
    }

    /// Kernel for two ordered exact times within the schedule domain.
    fn transition(
        &self,
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
    ) -> PyResult<PyGaussianKernel> {
        let (start, end) = (rational(start)?, rational(end)?);
        py.detach(|| self.0.transition(&start, &end))
            .map(PyGaussianKernel)
            .map_err(symrs_error)
    }

    fn diffusion_variance(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.diffusion_variance())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn forward_sde(&self, py: Python<'_>, states: Vec<Variable>) -> PyResult<SdeSystem> {
        py.detach(|| self.0.forward_sde(&variables(states)))
            .map(SdeSystem::from_native)
            .map_err(symrs_error)
    }

    /// Reverses the dynamics in the increasing clock `u = terminal - t`.
    fn reverse_sde(
        &self,
        py: Python<'_>,
        states: Vec<Variable>,
        marginal_score: Vec<Scalar>,
        terminal: &Bound<'_, PyAny>,
        reverse_time: Variable,
    ) -> PyResult<SdeSystem> {
        let terminal = rational(terminal)?;
        py.detach(|| {
            self.0.reverse_sde(
                &variables(states),
                &scalars(marginal_score),
                &terminal,
                &reverse_time.0,
            )
        })
        .map(SdeSystem::from_native)
        .map_err(symrs_error)
    }

    /// Deterministic probability flow in the forward clock.
    fn probability_flow(
        &self,
        py: Python<'_>,
        states: Vec<Variable>,
        marginal_score: Vec<Scalar>,
    ) -> PyResult<SdeSystem> {
        py.detach(|| {
            self.0
                .probability_flow(&variables(states), &scalars(marginal_score))
        })
        .map(SdeSystem::from_native)
        .map_err(symrs_error)
    }
}

/// An isotropic Gaussian transition, or a Dirac mass at zero variance.
#[pyclass(eq, frozen, name = "GaussianKernel", module = "symrs.ml.generative")]
#[derive(PartialEq)]
struct PyGaussianKernel(GaussianKernel);

#[pymethods]
impl PyGaussianKernel {
    /// Returns the mean multiplier and per-coordinate variance.
    fn coefficients(&self) -> (PyExpr, PyExpr) {
        let (signal, variance) = self.0.coefficients();
        (
            PyExpr::from_expr(signal.clone()),
            PyExpr::from_expr(variance.clone()),
        )
    }

    fn signal_to_noise(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.signal_to_noise())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn log_density(
        &self,
        py: Python<'_>,
        observed: Vec<Scalar>,
        initial: Vec<Scalar>,
    ) -> PyResult<PyExpr> {
        py.detach(|| self.0.log_density(&scalars(observed), &scalars(initial)))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn conditional_score(
        &self,
        py: Python<'_>,
        observed: Vec<Scalar>,
        initial: Vec<Scalar>,
    ) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .conditional_score(&scalars(observed), &scalars(initial))
                .map(expressions)
        })
        .map_err(symrs_error)
    }

    fn tweedie_mean(
        &self,
        py: Python<'_>,
        observed: Vec<Scalar>,
        marginal_score: Vec<Scalar>,
    ) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .tweedie_mean(&scalars(observed), &scalars(marginal_score))
                .map(expressions)
        })
        .map_err(symrs_error)
    }
}

/// Squared error against the conditional score of one Gaussian-corrupted sample.
#[pyfunction]
fn denoising_score_loss(
    py: Python<'_>,
    kernel: &PyGaussianKernel,
    observed: Vec<Scalar>,
    initial: Vec<Scalar>,
    model_score: Vec<Scalar>,
) -> PyResult<PyExpr> {
    py.detach(|| {
        generative::denoising_score_loss(
            &kernel.0,
            &scalars(observed),
            &scalars(initial),
            &scalars(model_score),
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// The Hyvärinen integrand: half the squared score norm plus its divergence.
#[pyfunction]
fn implicit_score_loss(
    py: Python<'_>,
    states: Vec<Variable>,
    model_score: Vec<Scalar>,
) -> PyResult<PyExpr> {
    py.detach(|| generative::implicit_score_loss(&variables(states), &scalars(model_score)))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Sliced score loss along a state-independent probe.
#[pyfunction]
fn sliced_score_loss(
    py: Python<'_>,
    states: Vec<Variable>,
    model_score: Vec<Scalar>,
    probe: Vec<Scalar>,
) -> PyResult<PyExpr> {
    py.detach(|| {
        generative::sliced_score_loss(&variables(states), &scalars(model_score), &scalars(probe))
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Interior path-KL integrand, excluding the terminal and reconstruction terms.
#[pyfunction]
fn likelihood_weighted_dsm(
    py: Python<'_>,
    path: &PyDiffusionPath,
    observed: Vec<Scalar>,
    initial: Vec<Scalar>,
    model_score: Vec<Scalar>,
) -> PyResult<PyExpr> {
    py.detach(|| {
        generative::likelihood_weighted_dsm(
            &path.0,
            &scalars(observed),
            &scalars(initial),
            &scalars(model_score),
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// KL from the given conditional terminal law to the standard normal.
#[pyfunction]
fn standard_normal_terminal_kl(
    py: Python<'_>,
    kernel: &PyGaussianKernel,
    initial: Vec<Scalar>,
) -> PyResult<PyExpr> {
    py.detach(|| generative::standard_normal_terminal_kl(&kernel.0, &scalars(initial)))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
