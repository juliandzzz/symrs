//! Exact optimization guarantees and backward-error models.

use pyo3::prelude::*;
use symrs_ml::optim::SmoothClass;
use symrs_ml::optim::backward;
use symrs_ml::optim::methods::{
    self, DescentCertificate, HeavyBallCertificate, LocalSgdCertificate,
};

use crate::coerce::{Scalar, Variable, expressions, fraction, matrix, rational, variables};
use crate::core::PyExpr;
use crate::math::sde::SdeSystem;
use crate::support::symrs_error;

mod pep;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySmoothClass>()?;
    module.add_class::<PyDescentCertificate>()?;
    module.add_class::<PyHeavyBallCertificate>()?;
    module.add_class::<PyLocalSgdCertificate>()?;
    module.add_function(wrap_pyfunction!(gradient_descent, module)?)?;
    module.add_function(wrap_pyfunction!(nesterov_acceleration, module)?)?;
    module.add_function(wrap_pyfunction!(mirror_descent, module)?)?;
    module.add_function(wrap_pyfunction!(proximal_gradient_descent, module)?)?;
    module.add_function(wrap_pyfunction!(heavy_ball_quadratic, module)?)?;
    module.add_function(wrap_pyfunction!(local_sgd_quadratic, module)?)?;
    module.add_function(wrap_pyfunction!(implicit_regularizer, module)?)?;
    module.add_function(wrap_pyfunction!(modified_objective, module)?)?;
    module.add_function(wrap_pyfunction!(modified_gradient_flow, module)?)?;
    module.add_function(wrap_pyfunction!(modified_sgd, module)?)?;
    module.add_function(wrap_pyfunction!(quadratic_flow_rate, module)?)?;
    pep::register(module)
}

#[pyclass(frozen, name = "SmoothClass", module = "symrs.ml.optim")]
struct PySmoothClass(SmoothClass);

#[pymethods]
impl PySmoothClass {
    #[new]
    fn new(strong_convexity: &Bound<'_, PyAny>, smoothness: &Bound<'_, PyAny>) -> PyResult<Self> {
        SmoothClass::new(rational(strong_convexity)?, rational(smoothness)?)
            .map(Self)
            .map_err(symrs_error)
    }

    fn strong_convexity(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.strong_convexity())
    }

    fn smoothness(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.smoothness())
    }

    fn gradient_distance_factor(
        &self,
        py: Python<'_>,
        step: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let step = rational(step)?;
        let factor = py
            .detach(|| self.0.gradient_distance_factor(&step))
            .map_err(symrs_error)?;
        fraction(py, &factor)
    }

    fn optimal_gradient_distance_step(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (step, factor) = py.detach(|| self.0.optimal_gradient_distance_step());
        Ok((fraction(py, &step)?, fraction(py, &factor)?))
    }
}

#[pyclass(frozen, name = "DescentCertificate", module = "symrs.ml.optim")]
struct PyDescentCertificate(DescentCertificate);

#[pymethods]
impl PyDescentCertificate {
    /// Returns the certified decrease and its nonnegative terms.
    fn decomposition(&self) -> (PyExpr, Vec<PyExpr>) {
        let (decrease, terms) = self.0.decomposition();
        (
            PyExpr::from_expr(decrease.clone()),
            expressions(terms.iter().cloned()),
        )
    }
}

#[pyclass(frozen, name = "HeavyBallCertificate", module = "symrs.ml.optim")]
struct PyHeavyBallCertificate(HeavyBallCertificate);

#[pymethods]
impl PyHeavyBallCertificate {
    /// Returns the minimax step size and momentum, respectively.
    fn parameters(&self) -> (PyExpr, PyExpr) {
        let (step, momentum) = self.0.parameters();
        (
            PyExpr::from_expr(step.clone()),
            PyExpr::from_expr(momentum.clone()),
        )
    }

    fn spectral_radius(&self) -> PyExpr {
        PyExpr::from_expr(self.0.spectral_radius().clone())
    }
}

#[pyclass(frozen, name = "LocalSgdCertificate", module = "symrs.ml.optim")]
struct PyLocalSgdCertificate(LocalSgdCertificate);

#[pymethods]
impl PyLocalSgdCertificate {
    /// Returns the next conditional mean and second moment.
    fn conditional_moments(
        &self,
        py: Python<'_>,
        error: Scalar,
        variance: Scalar,
    ) -> (PyExpr, PyExpr) {
        let (mean, second) = py.detach(|| self.0.conditional_moments(error.0, variance.0));
        (PyExpr::from_expr(mean), PyExpr::from_expr(second))
    }
}

#[pyfunction]
fn gradient_descent(
    py: Python<'_>,
    l: &Bound<'_, PyAny>,
    step: &Bound<'_, PyAny>,
) -> PyResult<PyDescentCertificate> {
    let (l, step) = (rational(l)?, rational(step)?);
    py.detach(|| methods::gradient_descent(l, step))
        .map(PyDescentCertificate)
        .map_err(symrs_error)
}

#[pyfunction]
fn nesterov_acceleration(
    py: Python<'_>,
    l: &Bound<'_, PyAny>,
    theta: &Bound<'_, PyAny>,
) -> PyResult<PyDescentCertificate> {
    let (l, theta) = (rational(l)?, rational(theta)?);
    py.detach(|| methods::nesterov_acceleration(l, theta))
        .map(PyDescentCertificate)
        .map_err(symrs_error)
}

#[pyfunction]
fn mirror_descent(
    py: Python<'_>,
    sigma: &Bound<'_, PyAny>,
    step: &Bound<'_, PyAny>,
) -> PyResult<PyDescentCertificate> {
    let (sigma, step) = (rational(sigma)?, rational(step)?);
    py.detach(|| methods::mirror_descent(sigma, step))
        .map(PyDescentCertificate)
        .map_err(symrs_error)
}

#[pyfunction]
fn proximal_gradient_descent(
    py: Python<'_>,
    l: &Bound<'_, PyAny>,
    step: &Bound<'_, PyAny>,
) -> PyResult<PyDescentCertificate> {
    let (l, step) = (rational(l)?, rational(step)?);
    py.detach(|| methods::proximal_gradient_descent(l, step))
        .map(PyDescentCertificate)
        .map_err(symrs_error)
}

#[pyfunction]
fn heavy_ball_quadratic(
    py: Python<'_>,
    mu: &Bound<'_, PyAny>,
    l: &Bound<'_, PyAny>,
) -> PyResult<PyHeavyBallCertificate> {
    let (mu, l) = (rational(mu)?, rational(l)?);
    py.detach(|| methods::heavy_ball_quadratic(mu, l))
        .map(PyHeavyBallCertificate)
        .map_err(symrs_error)
}

#[pyfunction]
fn local_sgd_quadratic(
    py: Python<'_>,
    lambda_: &Bound<'_, PyAny>,
    step: &Bound<'_, PyAny>,
    local_steps: usize,
    workers: usize,
) -> PyResult<PyLocalSgdCertificate> {
    let (lambda, step) = (rational(lambda_)?, rational(step)?);
    py.detach(|| methods::local_sgd_quadratic(lambda, step, local_steps, workers))
        .map(PyLocalSgdCertificate)
        .map_err(symrs_error)
}

#[pyfunction]
fn implicit_regularizer(
    py: Python<'_>,
    objective: Scalar,
    states: Vec<Variable>,
) -> PyResult<PyExpr> {
    py.detach(|| backward::implicit_regularizer(&objective.0, &variables(states)))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn modified_objective(
    py: Python<'_>,
    objective: Scalar,
    states: Vec<Variable>,
    step: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| backward::modified_objective(&objective.0, &variables(states), &step.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn modified_gradient_flow(
    py: Python<'_>,
    objective: Scalar,
    states: Vec<Variable>,
    step: Scalar,
) -> PyResult<Vec<PyExpr>> {
    py.detach(|| backward::modified_gradient_flow(&objective.0, &variables(states), &step.0))
        .map(expressions)
        .map_err(symrs_error)
}

/// Returns the first weak modified Itô diffusion for additive-noise SGD.
#[pyfunction]
fn modified_sgd(
    py: Python<'_>,
    objective: Scalar,
    states: Vec<Variable>,
    step: Scalar,
    time: Variable,
    noise_factor: Vec<Vec<Scalar>>,
) -> PyResult<SdeSystem> {
    py.detach(|| {
        backward::modified_sgd(
            &objective.0,
            &variables(states),
            &step.0,
            time.0,
            &matrix(noise_factor)?,
        )
        .map(SdeSystem::from_native)
        .map_err(symrs_error)
    })
}

#[pyfunction]
fn quadratic_flow_rate(py: Python<'_>, curvature: Scalar, step: Scalar) -> PyResult<PyExpr> {
    py.detach(|| backward::quadratic_flow_rate(&curvature.0, &step.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
