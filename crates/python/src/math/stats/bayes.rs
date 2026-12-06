//! Conjugate updates for univariate Bayesian models.

use pyo3::prelude::*;
use symrs_stats::bayes;

use super::{Distribution, piecewise_result};
use crate::coerce::{Scalar, scalars};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NormalInverseGamma>()?;
    module.add_function(wrap_pyfunction!(beta_binomial, module)?)?;
    module.add_function(wrap_pyfunction!(gamma_poisson, module)?)?;
    module.add_function(wrap_pyfunction!(normal_normal, module)?)?;
    module.add_function(wrap_pyfunction!(normal_inverse_gamma, module)?)?;
    Ok(())
}

/// Updates a beta prior and returns its posterior beta distribution.
#[pyfunction]
fn beta_binomial(
    py: Python<'_>,
    alpha: Scalar,
    beta: Scalar,
    successes: u64,
    trials: u64,
) -> PyResult<Distribution> {
    py.detach(|| {
        bayes::BetaPrior::new(alpha.0, beta.0)
            .and_then(|prior| prior.observe_binomial(successes, trials))
            .map(|posterior| Distribution(posterior.distribution()))
            .map_err(symrs_error)
    })
}

/// Updates a gamma prior given the total count and the number of unit-exposure observations.
#[pyfunction]
fn gamma_poisson(
    py: Python<'_>,
    shape: Scalar,
    rate: Scalar,
    total: u64,
    observations: u64,
) -> PyResult<Distribution> {
    py.detach(|| {
        bayes::GammaPrior::new(shape.0, rate.0)
            .and_then(|prior| prior.observe_poisson(total, observations))
            .map(|posterior| Distribution(posterior.distribution()))
            .map_err(symrs_error)
    })
}

/// Updates a normal location prior for observations with known common variance.
#[pyfunction]
fn normal_normal(
    py: Python<'_>,
    mean: Scalar,
    variance: Scalar,
    observation_variance: Scalar,
    samples: Vec<Scalar>,
) -> PyResult<Distribution> {
    py.detach(|| {
        bayes::NormalKnownVariance::new(mean.0, variance.0, observation_variance.0)
            .and_then(|prior| prior.observe(&scalars(samples)))
            .map(|posterior| Distribution(posterior.distribution()))
            .map_err(symrs_error)
    })
}

/// Updates a joint prior with unknown location and variance.
#[pyfunction]
fn normal_inverse_gamma(
    py: Python<'_>,
    location: Scalar,
    kappa: Scalar,
    shape: Scalar,
    scale: Scalar,
    samples: Vec<Scalar>,
) -> PyResult<NormalInverseGamma> {
    py.detach(|| {
        bayes::NormalInverseGamma::new(location.0, kappa.0, shape.0, scale.0)
            .and_then(|prior| prior.observe(&scalars(samples)))
            .map(NormalInverseGamma)
            .map_err(symrs_error)
    })
}

#[pyclass(frozen, module = "symrs.systems")]
struct NormalInverseGamma(bayes::NormalInverseGamma);

#[pymethods]
impl NormalInverseGamma {
    fn _repr_latex_(&self) -> String {
        let [location, kappa, shape, scale] = self.0.parameters().map(latex);
        inline_math(&format!(
            r"\operatorname{{NormalInverseGamma}}\left({location}, {kappa}, {shape}, {scale}\right)"
        ))
    }

    fn mean(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.mean().map(PyExpr::from_expr).map_err(symrs_error))
    }

    fn variance(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .variance()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn variance_mean(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .variance_mean()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn variance_variance(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .variance_variance()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn predictive_mean(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .predictive_mean()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn predictive_variance(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .predictive_variance()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn predictive_pdf(&self, py: Python<'_>, x: Scalar) -> PyResult<Py<PyAny>> {
        let value = py.detach(|| self.0.predictive_pdf(&x.0).map_err(symrs_error))?;
        piecewise_result(py, value)
    }
}
