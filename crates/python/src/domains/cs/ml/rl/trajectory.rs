//! Exact sampled policy gradients, advantage targets, and importance corrections.

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_ml::rl::trajectory::{self, ActionRatio, ImportanceReturns, RetraceStep, ScoreStep};

use super::{PyFraction, fractions, rational_rows, rationals};
use crate::coerce::{fraction, rational};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScoreStep>()?;
    module.add_class::<PyActionRatio>()?;
    module.add_class::<PyRetraceStep>()?;
    module.add_class::<PyImportanceReturns>()?;
    module.add_function(wrap_pyfunction!(reinforce, module)?)?;
    module.add_function(wrap_pyfunction!(generalized_advantage, module)?)?;
    module.add_function(wrap_pyfunction!(retrace_targets, module)?)?;
    module.add_function(wrap_pyfunction!(importance_sampled_returns, module)?)?;
    module.add_function(wrap_pyfunction!(optimal_variance_baseline, module)?)
}

#[pyclass(frozen, name = "ScoreStep", module = "symrs.ml.rl")]
struct PyScoreStep {
    reward: BigRational,
    baseline: BigRational,
    score: Vec<BigRational>,
}

#[pymethods]
impl PyScoreStep {
    #[new]
    fn new(
        reward: &Bound<'_, PyAny>,
        baseline: &Bound<'_, PyAny>,
        score: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            reward: rational(reward)?,
            baseline: rational(baseline)?,
            score: rationals(score)?,
        })
    }
}

#[pyclass(frozen, name = "ActionRatio", module = "symrs.ml.rl")]
struct PyActionRatio(ActionRatio);

#[pymethods]
impl PyActionRatio {
    #[new]
    fn new(
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
        behavior: &Bound<'_, PyAny>,
        action: usize,
    ) -> PyResult<Self> {
        let (target, behavior) = (rationals(target)?, rationals(behavior)?);
        py.detach(|| ActionRatio::new(&target, &behavior, action))
            .map(Self)
            .map_err(symrs_error)
    }
}

#[pyclass(frozen, name = "RetraceStep", module = "symrs.ml.rl")]
struct PyRetraceStep {
    reward: BigRational,
    action_value: BigRational,
    next_expected_value: BigRational,
    ratio: Py<PyActionRatio>,
}

#[pymethods]
impl PyRetraceStep {
    #[new]
    fn new(
        reward: &Bound<'_, PyAny>,
        action_value: &Bound<'_, PyAny>,
        next_expected_value: &Bound<'_, PyAny>,
        ratio: Py<PyActionRatio>,
    ) -> PyResult<Self> {
        Ok(Self {
            reward: rational(reward)?,
            action_value: rational(action_value)?,
            next_expected_value: rational(next_expected_value)?,
            ratio,
        })
    }
}

#[pyclass(frozen, name = "ImportanceReturns", module = "symrs.ml.rl")]
struct PyImportanceReturns(ImportanceReturns);

#[pymethods]
impl PyImportanceReturns {
    fn trajectory(&self, py: Python<'_>) -> PyResult<PyFraction> {
        fraction(py, self.0.trajectory())
    }

    fn per_decision(&self, py: Python<'_>) -> PyResult<PyFraction> {
        fraction(py, self.0.per_decision())
    }
}

#[pyfunction]
fn reinforce(
    py: Python<'_>,
    gamma: &Bound<'_, PyAny>,
    steps: Vec<Py<PyScoreStep>>,
) -> PyResult<Vec<PyFraction>> {
    let gamma = rational(gamma)?;
    let result = py
        .detach(|| {
            let steps: Vec<_> = steps
                .iter()
                .map(|step| {
                    let step = step.get();
                    ScoreStep::new(&step.reward, &step.baseline, &step.score)
                })
                .collect();
            trajectory::reinforce(&gamma, &steps)
        })
        .map_err(symrs_error)?;
    fractions(py, &result)
}

#[pyfunction]
fn generalized_advantage(
    py: Python<'_>,
    gamma: &Bound<'_, PyAny>,
    lambda_: &Bound<'_, PyAny>,
    rewards: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
) -> PyResult<Vec<PyFraction>> {
    let (gamma, lambda, rewards, values) = (
        rational(gamma)?,
        rational(lambda_)?,
        rationals(rewards)?,
        rationals(values)?,
    );
    let result = py
        .detach(|| trajectory::generalized_advantage(&gamma, &lambda, &rewards, &values))
        .map_err(symrs_error)?;
    fractions(py, &result)
}

#[pyfunction]
fn retrace_targets(
    py: Python<'_>,
    gamma: &Bound<'_, PyAny>,
    lambda_: &Bound<'_, PyAny>,
    steps: Vec<Py<PyRetraceStep>>,
) -> PyResult<Vec<PyFraction>> {
    let (gamma, lambda) = (rational(gamma)?, rational(lambda_)?);
    let result = py
        .detach(|| {
            let steps: Vec<_> = steps
                .iter()
                .map(|step| {
                    let step = step.get();
                    RetraceStep::new(
                        &step.reward,
                        &step.action_value,
                        &step.next_expected_value,
                        &step.ratio.get().0,
                    )
                })
                .collect();
            trajectory::retrace_targets(&gamma, &lambda, &steps)
        })
        .map_err(symrs_error)?;
    fractions(py, &result)
}

#[pyfunction]
fn importance_sampled_returns(
    py: Python<'_>,
    gamma: &Bound<'_, PyAny>,
    rewards: &Bound<'_, PyAny>,
    ratios: Vec<Py<PyActionRatio>>,
) -> PyResult<PyImportanceReturns> {
    let (gamma, rewards) = (rational(gamma)?, rationals(rewards)?);
    py.detach(|| {
        let ratios: Vec<_> = ratios.iter().map(|ratio| ratio.get().0.clone()).collect();
        trajectory::importance_sampled_returns(&gamma, &rewards, &ratios)
    })
    .map(PyImportanceReturns)
    .map_err(symrs_error)
}

/// Returns None when every baseline minimizes variance.
#[pyfunction]
fn optimal_variance_baseline(
    py: Python<'_>,
    policy: &Bound<'_, PyAny>,
    scores: &Bound<'_, PyAny>,
    targets: &Bound<'_, PyAny>,
) -> PyResult<Option<PyFraction>> {
    let (policy, scores, targets) = (
        rationals(policy)?,
        rational_rows(scores)?,
        rationals(targets)?,
    );
    py.detach(|| trajectory::optimal_variance_baseline(&policy, &scores, &targets))
        .map_err(symrs_error)?
        .map(|value| fraction(py, &value))
        .transpose()
}
