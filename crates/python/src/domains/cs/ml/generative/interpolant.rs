//! Conditional flow matching and stochastic-interpolant marginal dynamics.

use pyo3::prelude::*;
use symrs_ml::generative::StochasticInterpolant;

use crate::coerce::{Scalar, Variable, expressions, scalars, variables};
use crate::core::PyExpr;
use crate::math::sde::SdeSystem;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStochasticInterpolant>()
}

/// A differentiable endpoint curve with Gaussian noise of symbolic amplitude.
#[pyclass(
    eq,
    frozen,
    name = "StochasticInterpolant",
    module = "symrs.ml.generative"
)]
#[derive(PartialEq)]
struct PyStochasticInterpolant(StochasticInterpolant);

#[pymethods]
impl PyStochasticInterpolant {
    #[new]
    fn new(py: Python<'_>, time: Variable, curve: Vec<Scalar>, gamma: Scalar) -> PyResult<Self> {
        py.detach(|| StochasticInterpolant::new(time.0, scalars(curve), gamma.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Linear endpoint interpolation; zero gamma gives the deterministic straight path.
    #[staticmethod]
    fn linear(
        py: Python<'_>,
        time: Variable,
        initial: Vec<Scalar>,
        terminal: Vec<Scalar>,
        gamma: Scalar,
    ) -> PyResult<Self> {
        py.detach(|| {
            StochasticInterpolant::linear(time.0, &scalars(initial), &scalars(terminal), gamma.0)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Returns the sample and velocity using the same fixed noise draw.
    fn sample_and_velocity(
        &self,
        py: Python<'_>,
        noise: Vec<Scalar>,
    ) -> PyResult<(Vec<PyExpr>, Vec<PyExpr>)> {
        py.detach(|| self.0.sample_and_velocity(&scalars(noise)))
            .map(|(sample, velocity)| (expressions(sample), expressions(velocity)))
            .map_err(symrs_error)
    }

    /// Velocity conditioned on endpoints and observed position; requires nonzero gamma.
    fn conditional_velocity(&self, py: Python<'_>, observed: Vec<Scalar>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .conditional_velocity(&scalars(observed))
                .map(expressions)
        })
        .map_err(symrs_error)
    }

    /// Dynamics with drift `velocity + diffusivity * score` and covariance `2 * diffusivity I`.
    fn marginal_dynamics(
        &self,
        py: Python<'_>,
        states: Vec<Variable>,
        velocity: Vec<Scalar>,
        score: Vec<Scalar>,
        diffusivity: Scalar,
    ) -> PyResult<SdeSystem> {
        py.detach(|| {
            self.0.marginal_dynamics(
                &variables(states),
                &scalars(velocity),
                &scalars(score),
                &diffusivity.0,
            )
        })
        .map(SdeSystem::from_native)
        .map_err(symrs_error)
    }
}
