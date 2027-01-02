//! Symbolic likelihood, exponential-family inference, and GLM primitives.

use std::num::NonZeroU64;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_stats::inference::{self, glm};

use super::{Distribution, piecewise_result};
use crate::coerce::{
    Rows, Scalar, Variable, guarded_matrix_rows, matrix, scalars, variables, wrap_exprs,
};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SufficientFactorization>()?;
    module.add_class::<GlmFamily>()?;
    module.add_function(wrap_pyfunction!(log_likelihood, module)?)?;
    module.add_function(wrap_pyfunction!(score, module)?)?;
    module.add_function(wrap_pyfunction!(observed_fisher_information, module)?)?;
    module.add_function(wrap_pyfunction!(expected_fisher_information, module)?)?;
    module.add_function(wrap_pyfunction!(linear_regression_mle, module)?)?;
    module.add_function(wrap_pyfunction!(cramer_rao_bound, module)?)?;
    module.add_function(wrap_pyfunction!(sufficient_factorization, module)?)?;
    module.add_function(wrap_pyfunction!(normal_mle, module)?)?;
    module.add_function(wrap_pyfunction!(exponential_mle, module)?)?;
    module.add_function(wrap_pyfunction!(poisson_mle, module)?)?;
    module.add_function(wrap_pyfunction!(bernoulli_mle, module)?)?;
    module.add_function(wrap_pyfunction!(gamma_rate_mle, module)?)?;
    module.add_function(wrap_pyfunction!(likelihood_ratio_statistic, module)?)?;
    module.add_function(wrap_pyfunction!(wald_statistic, module)?)?;
    module.add_function(wrap_pyfunction!(score_statistic, module)?)?;
    module.add_function(wrap_pyfunction!(order_statistic_cdf, module)?)?;
    module.add_function(wrap_pyfunction!(order_statistic_pdf, module)?)?;
    module.add_function(wrap_pyfunction!(order_statistic_pmf, module)?)?;
    Ok(())
}

#[pyfunction]
fn log_likelihood(
    py: Python<'_>,
    log_density: Scalar,
    observation: Variable,
    sample: Vec<Scalar>,
) -> PyResult<PyExpr> {
    py.detach(|| inference::log_likelihood(&log_density.0, &observation.0, &scalars(sample)))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn score(py: Python<'_>, likelihood: Scalar, parameters: Vec<Variable>) -> PyResult<Vec<PyExpr>> {
    let result = py
        .detach(|| inference::score(&likelihood.0, &variables(parameters)))
        .map_err(symrs_error)?;
    Ok(guarded_matrix_rows(&result)?
        .into_iter()
        .flatten()
        .collect())
}

#[pyfunction]
fn observed_fisher_information(
    py: Python<'_>,
    likelihood: Scalar,
    parameters: Vec<Variable>,
) -> PyResult<Rows> {
    let result = py
        .detach(|| inference::observed_fisher_information(&likelihood.0, &variables(parameters)))
        .map_err(symrs_error)?;
    guarded_matrix_rows(&result)
}

#[pyfunction]
fn expected_fisher_information(
    py: Python<'_>,
    log_density: Scalar,
    observation: Variable,
    parameters: Vec<Variable>,
    sample_size: usize,
    expectation: Py<PyAny>,
) -> PyResult<Rows> {
    let (result, callback_error) = py.detach(|| {
        let mut callback_error = None;
        let result = inference::expected_fisher_information(
            &log_density.0,
            &observation.0,
            &variables(parameters),
            sample_size,
            |integrand| {
                Python::attach(|py| {
                    let result = expectation.call1(py, (PyExpr::from_expr(integrand.clone()),))?;
                    crate::coerce::expr(result.bind(py))
                })
                .map_err(|error| {
                    callback_error = Some(error);
                    inference::InferenceError::InvalidObservation("expectation callback failed")
                })
            },
        );
        (result, callback_error)
    });
    if let Some(error) = callback_error {
        return Err(error);
    }
    guarded_matrix_rows(&result.map_err(symrs_error)?)
}

type RegressionEstimate = (Vec<PyExpr>, PyExpr);

#[pyfunction]
fn linear_regression_mle(
    py: Python<'_>,
    design: Vec<Vec<Scalar>>,
    response: Vec<Scalar>,
) -> PyResult<RegressionEstimate> {
    let result = py
        .detach(|| {
            let design = design.into_iter().map(scalars).collect::<Vec<_>>();
            inference::linear_regression_mle(&design, &scalars(response))
        })
        .map_err(symrs_error)?;
    let coefficients = guarded_matrix_rows(result.coefficients())?
        .into_iter()
        .flatten()
        .collect();
    Ok((coefficients, PyExpr::from_expr(result.variance().clone())))
}

#[pyfunction]
fn cramer_rao_bound(py: Python<'_>, information: Vec<Vec<Scalar>>) -> PyResult<Rows> {
    let matrix = matrix(information)?;
    let result = py
        .detach(|| inference::cramer_rao_bound(&matrix))
        .map_err(symrs_error)?;
    guarded_matrix_rows(&result)
}

#[pyfunction]
fn sufficient_factorization(
    py: Python<'_>,
    law: &Distribution,
    sample: Vec<Scalar>,
    coordinates: Vec<Variable>,
) -> PyResult<SufficientFactorization> {
    py.detach(|| {
        inference::sufficient_factorization(&law.0, &scalars(sample), &variables(coordinates))
    })
    .map(SufficientFactorization)
    .map_err(symrs_error)
}

#[pyfunction]
fn normal_mle(py: Python<'_>, sample: Vec<Scalar>) -> PyResult<Distribution> {
    py.detach(|| inference::normal_mle(&scalars(sample)))
        .map(Distribution)
        .map_err(symrs_error)
}

#[pyfunction]
fn exponential_mle(py: Python<'_>, sample: Vec<Scalar>) -> PyResult<Distribution> {
    py.detach(|| inference::exponential_mle(&scalars(sample)))
        .map(Distribution)
        .map_err(symrs_error)
}

#[pyfunction]
fn poisson_mle(py: Python<'_>, sample: Vec<u64>) -> PyResult<Distribution> {
    py.detach(|| inference::poisson_mle(&sample))
        .map(Distribution)
        .map_err(symrs_error)
}

#[pyfunction]
fn bernoulli_mle(py: Python<'_>, sample: Vec<bool>) -> PyResult<Distribution> {
    py.detach(|| inference::bernoulli_mle(&sample))
        .map(Distribution)
        .map_err(symrs_error)
}

#[pyfunction]
fn gamma_rate_mle(py: Python<'_>, shape: Scalar, sample: Vec<Scalar>) -> PyResult<Distribution> {
    py.detach(|| inference::gamma_rate_mle(&shape.0, &scalars(sample)))
        .map(Distribution)
        .map_err(symrs_error)
}

#[pyfunction]
fn likelihood_ratio_statistic(py: Python<'_>, full: Scalar, null: Scalar) -> PyResult<PyExpr> {
    py.detach(|| inference::likelihood_ratio_statistic(&full.0, &null.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn wald_statistic(
    py: Python<'_>,
    vector: Vec<Scalar>,
    covariance_or_information: Vec<Vec<Scalar>>,
) -> PyResult<PyExpr> {
    let metric = matrix(covariance_or_information)?;
    py.detach(|| inference::wald_statistic(&scalars(vector), &metric))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn score_statistic(
    py: Python<'_>,
    vector: Vec<Scalar>,
    covariance_or_information: Vec<Vec<Scalar>>,
) -> PyResult<PyExpr> {
    let metric = matrix(covariance_or_information)?;
    py.detach(|| inference::score_statistic(&scalars(vector), &metric))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn order_statistic_cdf(
    py: Python<'_>,
    law: &Distribution,
    sample_size: u64,
    rank: u64,
    x: Scalar,
) -> PyResult<Py<PyAny>> {
    let result = py
        .detach(|| inference::order_statistic_cdf(&law.0, sample_size, rank, &x.0))
        .map_err(symrs_error)?;
    piecewise_result(py, result)
}

#[pyfunction]
fn order_statistic_pdf(
    py: Python<'_>,
    law: &Distribution,
    sample_size: u64,
    rank: u64,
    x: Scalar,
) -> PyResult<Py<PyAny>> {
    let result = py
        .detach(|| inference::order_statistic_pdf(&law.0, sample_size, rank, &x.0))
        .map_err(symrs_error)?;
    piecewise_result(py, result)
}

/// Mass at an integer of the given order statistic of iid discrete draws.
#[pyfunction]
fn order_statistic_pmf(
    py: Python<'_>,
    law: &Distribution,
    sample_size: u64,
    rank: u64,
    k: i64,
) -> PyResult<PyExpr> {
    py.detach(|| inference::order_statistic_pmf(&law.0, sample_size, rank, k))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyclass(frozen, module = "symrs.stats")]
struct SufficientFactorization(inference::SufficientFactorization);

#[pymethods]
impl SufficientFactorization {
    #[getter]
    fn statistics(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.statistics().iter().cloned())
    }
    #[getter]
    fn natural_parameters(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.natural_parameters().iter().cloned())
    }
    #[getter]
    fn log_partition(&self) -> PyExpr {
        PyExpr::from_expr(self.0.log_partition().clone())
    }
    #[getter]
    fn log_carrier(&self) -> PyExpr {
        PyExpr::from_expr(self.0.log_carrier().clone())
    }
    fn log_likelihood(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.log_likelihood())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn log_partition_derivatives(&self, py: Python<'_>) -> PyResult<(Rows, Rows)> {
        let (mean, covariance) = py
            .detach(|| self.0.log_partition_derivatives())
            .map_err(symrs_error)?;
        Ok((
            guarded_matrix_rows(&mean)?,
            guarded_matrix_rows(&covariance)?,
        ))
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"A(eta)={}", latex(self.0.log_partition())))
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Sufficient factorization",
            "Canonical exponential family",
            &[("Statistics", self.0.statistics().len().to_string())],
        )
    }
}

#[pyclass(frozen, module = "symrs.stats")]
struct GlmFamily(glm::GlmFamily);

#[pymethods]
impl GlmFamily {
    #[staticmethod]
    fn gaussian() -> Self {
        Self(glm::GlmFamily::Gaussian)
    }
    #[staticmethod]
    fn poisson() -> Self {
        Self(glm::GlmFamily::Poisson)
    }
    #[staticmethod]
    fn gamma() -> Self {
        Self(glm::GlmFamily::Gamma)
    }
    #[staticmethod]
    fn binomial(trials: u64) -> PyResult<Self> {
        let trials = NonZeroU64::new(trials)
            .ok_or_else(|| PyValueError::new_err("trial count must be positive"))?;
        Ok(Self(glm::GlmFamily::Binomial(trials)))
    }
    fn canonical_link(&self, py: Python<'_>, mean: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.canonical_link(&mean.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn inverse_link(&self, py: Python<'_>, predictor: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.inverse_link(&predictor.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn deviance(
        &self,
        py: Python<'_>,
        response: Vec<Scalar>,
        means: Vec<Scalar>,
    ) -> PyResult<PyExpr> {
        py.detach(|| self.0.deviance(&scalars(response), &scalars(means)))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "GLM family",
            "Canonical response model",
            &[("Family", format!("{:?}", self.0))],
        )
    }
}
