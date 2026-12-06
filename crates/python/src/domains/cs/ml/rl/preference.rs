//! Exact likelihood, regularized policy optima, and preference gradients.

use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_ml::rl::preference::{
    self, FiniteRewardProblem, GrpoSample, GrpoToken, KtoLabel, PearsonOptimum, ScoreLikelihood,
};

use super::{PyFraction, fractions, rationals};
use crate::coerce::{Rows, Scalar, expressions, exprs, fraction, rational};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScoreLikelihood>()?;
    module.add_class::<PyFiniteRewardProblem>()?;
    module.add_class::<PyPearsonOptimum>()?;
    module.add_class::<PyGrpoToken>()?;
    module.add_class::<PyGrpoSample>()?;
    module.add_function(wrap_pyfunction!(bradley_terry, module)?)?;
    module.add_function(wrap_pyfunction!(dpo_loss, module)?)?;
    module.add_function(wrap_pyfunction!(ipo_loss, module)?)?;
    module.add_function(wrap_pyfunction!(kto_loss, module)?)?;
    module.add_function(wrap_pyfunction!(grpo_loss, module)?)
}

#[pyclass(frozen, name = "ScoreLikelihood", module = "symrs.ml.rl")]
struct PyScoreLikelihood(ScoreLikelihood);

#[pymethods]
impl PyScoreLikelihood {
    #[getter]
    fn log_likelihood(&self) -> PyExpr {
        PyExpr::from_expr(self.0.log_likelihood.clone())
    }

    #[getter]
    fn score_gradient(&self) -> Vec<PyExpr> {
        expressions(self.0.score_gradient.iter().cloned())
    }

    fn likelihood(&self) -> PyExpr {
        PyExpr::from_expr(self.0.likelihood())
    }
}

#[pyclass(frozen, name = "FiniteRewardProblem", module = "symrs.ml.rl")]
struct PyFiniteRewardProblem(FiniteRewardProblem);

#[pymethods]
impl PyFiniteRewardProblem {
    #[new]
    fn new(
        py: Python<'_>,
        reward: &Bound<'_, PyAny>,
        reference: &Bound<'_, PyAny>,
        beta: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (reward, reference, beta) =
            (rationals(reward)?, rationals(reference)?, rational(beta)?);
        py.detach(|| FiniteRewardProblem::new(&reward, &reference, &beta))
            .map(Self)
            .map_err(symrs_error)
    }

    fn kl_optimum(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| expressions(self.0.kl_optimum()))
    }

    fn pearson_optimum(&self, py: Python<'_>) -> PyPearsonOptimum {
        py.detach(|| PyPearsonOptimum(self.0.pearson_optimum()))
    }
}

#[pyclass(frozen, name = "PearsonOptimum", module = "symrs.ml.rl")]
struct PyPearsonOptimum(PearsonOptimum);

#[pymethods]
impl PyPearsonOptimum {
    #[getter]
    fn policy(&self, py: Python<'_>) -> PyResult<Vec<PyFraction>> {
        fractions(py, &self.0.policy)
    }

    #[getter]
    fn multiplier(&self, py: Python<'_>) -> PyResult<PyFraction> {
        fraction(py, &self.0.multiplier)
    }
}

#[pyclass(frozen, name = "GrpoToken", module = "symrs.ml.rl")]
struct PyGrpoToken(GrpoToken);

#[pymethods]
impl PyGrpoToken {
    #[new]
    fn new(
        policy_over_old: &Bound<'_, PyAny>,
        reference_over_policy: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self(GrpoToken {
            policy_over_old: rational(policy_over_old)?,
            reference_over_policy: rational(reference_over_policy)?,
        }))
    }
}

#[pyclass(frozen, name = "GrpoSample", module = "symrs.ml.rl")]
struct PyGrpoSample {
    reward: BigRational,
    tokens: Vec<GrpoToken>,
}

#[pymethods]
impl PyGrpoSample {
    #[new]
    fn new(
        py: Python<'_>,
        reward: &Bound<'_, PyAny>,
        tokens: Vec<Py<PyGrpoToken>>,
    ) -> PyResult<Self> {
        let reward = rational(reward)?;
        Ok(py.detach(|| Self {
            reward,
            tokens: tokens.iter().map(|token| token.get().0.clone()).collect(),
        }))
    }
}

#[pyfunction]
fn bradley_terry(
    py: Python<'_>,
    scores: &Bound<'_, PyAny>,
    comparisons: Vec<(usize, usize)>,
    temperature: &Bound<'_, PyAny>,
) -> PyResult<PyScoreLikelihood> {
    let (scores, temperature) = (exprs(scores)?, rational(temperature)?);
    py.detach(|| preference::bradley_terry(&scores, &comparisons, &temperature))
        .map(PyScoreLikelihood)
        .map_err(symrs_error)
}

/// Returns (loss, (chosen gradient, rejected gradient)).
#[pyfunction]
fn dpo_loss(
    py: Python<'_>,
    chosen: Scalar,
    rejected: Scalar,
    beta: &Bound<'_, PyAny>,
) -> PyResult<(PyExpr, (PyExpr, PyExpr))> {
    let beta = rational(beta)?;
    let result = py
        .detach(|| preference::dpo_loss(&chosen.0, &rejected.0, &beta))
        .map_err(symrs_error)?;
    let [chosen, rejected] = result.gradient.map(PyExpr::from_expr);
    Ok((PyExpr::from_expr(result.loss), (chosen, rejected)))
}

/// Returns (loss, (chosen gradient, rejected gradient)).
#[pyfunction]
fn ipo_loss(
    py: Python<'_>,
    chosen: Scalar,
    rejected: Scalar,
    beta: &Bound<'_, PyAny>,
) -> PyResult<(PyExpr, (PyExpr, PyExpr))> {
    let beta = rational(beta)?;
    let result = py
        .detach(|| preference::ipo_loss(&chosen.0, &rejected.0, &beta))
        .map_err(symrs_error)?;
    let [chosen, rejected] = result.gradient.map(PyExpr::from_expr);
    Ok((PyExpr::from_expr(result.loss), (chosen, rejected)))
}

/// Returns (loss, log-ratio gradient) for one labeled completion.
#[pyfunction]
fn kto_loss(
    py: Python<'_>,
    log_ratio: Scalar,
    kl_baseline: &Bound<'_, PyAny>,
    label: &str,
    beta: &Bound<'_, PyAny>,
    weight: &Bound<'_, PyAny>,
) -> PyResult<(PyExpr, PyExpr)> {
    let label = match label {
        "desirable" => KtoLabel::Desirable,
        "undesirable" => KtoLabel::Undesirable,
        _ => {
            return Err(PyValueError::new_err(
                "label must be desirable or undesirable",
            ));
        }
    };
    let (kl_baseline, beta, weight) = (rational(kl_baseline)?, rational(beta)?, rational(weight)?);
    let result = py
        .detach(|| preference::kto_loss(&log_ratio.0, &kl_baseline, label, &beta, &weight))
        .map_err(symrs_error)?;
    Ok((
        PyExpr::from_expr(result.loss),
        PyExpr::from_expr(result.gradient),
    ))
}

/// Returns (loss, log-policy gradients in response/token order).
#[pyfunction]
fn grpo_loss(
    py: Python<'_>,
    group: Vec<Py<PyGrpoSample>>,
    epsilon: &Bound<'_, PyAny>,
    kl_weight: &Bound<'_, PyAny>,
) -> PyResult<(PyExpr, Rows)> {
    let (epsilon, kl_weight) = (rational(epsilon)?, rational(kl_weight)?);
    py.detach(|| {
        let group: Vec<_> = group
            .iter()
            .map(|sample| {
                let sample = sample.get();
                GrpoSample {
                    reward: &sample.reward,
                    tokens: &sample.tokens,
                }
            })
            .collect();
        let result = preference::grpo_loss(&group, &epsilon, &kl_weight).map_err(symrs_error)?;
        Ok((
            PyExpr::from_expr(result.loss),
            result.gradient.into_iter().map(expressions).collect(),
        ))
    })
}
