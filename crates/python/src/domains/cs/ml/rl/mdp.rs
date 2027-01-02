//! Bellman evaluation, occupancy, and policy improvement for finite MDPs.

use num_traits::Zero;
use pyo3::prelude::*;
use symrs::{DomainCondition, Predicate};
use symrs_ml::rl::{
    Action, FiniteMdp, PolicyEvaluation, SymbolicAction, SymbolicFiniteMdp,
    SymbolicPolicyEvaluation, SymbolicStateActions,
};

use super::PyFraction;
use crate::coerce::{
    Rows, Scalar, expressions, exprs, fraction, fraction_rows, fractions, items, rational,
    rational_rows, rationals,
};
use crate::core::PyExpr;
use crate::display::svg::{Arrow, directed_graph_svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAction>()?;
    module.add_class::<PyFiniteMdp>()?;
    module.add_class::<PyPolicyEvaluation>()?;
    module.add_class::<PySymbolicAction>()?;
    module.add_class::<PySymbolicFiniteMdp>()?;
    module.add_class::<PySymbolicPolicyEvaluation>()?;
    module.add_class::<PySymbolicStateActions>()
}

#[pyclass(frozen, name = "Action", module = "symrs.ml.rl")]
struct PyAction(Action);

#[pymethods]
impl PyAction {
    #[new]
    fn new(
        py: Python<'_>,
        reward: &Bound<'_, PyAny>,
        transitions: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (reward, transitions) = (rational(reward)?, rationals(transitions)?);
        py.detach(|| Action::new(reward, transitions))
            .map(Self)
            .map_err(symrs_error)
    }
}

#[pyclass(frozen, name = "FiniteMdp", module = "symrs.ml.rl")]
struct PyFiniteMdp(FiniteMdp);

#[pymethods]
impl PyFiniteMdp {
    #[new]
    fn new(
        py: Python<'_>,
        actions: Vec<Vec<Py<PyAction>>>,
        gamma: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let gamma = rational(gamma)?;
        py.detach(|| {
            FiniteMdp::new(
                actions
                    .into_iter()
                    .map(|row| row.iter().map(|action| action.get().0.clone()).collect())
                    .collect(),
                gamma,
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let state_actions = self.0.state_actions();
            let nodes: Vec<_> = (0..state_actions.len()).map(|i| format!("s{i}")).collect();
            let mut edges = Vec::new();
            for (from, actions) in state_actions.enumerate() {
                for (i, action) in actions.iter().enumerate() {
                    let reward = action.reward();
                    for (to, probability) in action.transition_probabilities().iter().enumerate() {
                        if !probability.is_zero() {
                            let label = format!("a{i}: {probability}, reward {reward}");
                            edges.push((from, to, label, Arrow::Directed));
                        }
                    }
                }
            }
            let title = format!("Finite MDP (discount {})", self.0.discount());
            directed_graph_svg(&title, &nodes, &edges, &[])
        })
    }

    fn policy_backup(
        &self,
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyFraction>> {
        let (policy, values) = (rational_rows(policy)?, rationals(values)?);
        let result = py
            .detach(|| self.0.policy_backup(&policy, &values))
            .map_err(symrs_error)?;
        fractions(py, &result)
    }

    fn optimality_backup(
        &self,
        py: Python<'_>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyFraction>> {
        let values = rationals(values)?;
        let result = py
            .detach(|| self.0.optimality_backup(&values))
            .map_err(symrs_error)?;
        fractions(py, &result)
    }

    fn evaluate(&self, py: Python<'_>, policy: &Bound<'_, PyAny>) -> PyResult<PyPolicyEvaluation> {
        let policy = rational_rows(policy)?;
        py.detach(|| self.0.evaluate(&policy))
            .map(PyPolicyEvaluation)
            .map_err(symrs_error)
    }

    fn optimize(&self, py: Python<'_>) -> PyResult<(Vec<usize>, PyPolicyEvaluation)> {
        py.detach(|| self.0.optimize())
            .map(|(policy, evaluation)| (policy, PyPolicyEvaluation(evaluation)))
            .map_err(symrs_error)
    }

    fn discounted_occupancy(
        &self,
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        initial: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyFraction>> {
        let (policy, initial) = (rational_rows(policy)?, rationals(initial)?);
        let result = py
            .detach(|| self.0.discounted_occupancy(&policy, &initial))
            .map_err(symrs_error)?;
        fractions(py, &result)
    }

    fn discounted_state_action_occupancy(
        &self,
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        initial: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<PyFraction>>> {
        let (policy, initial) = (rational_rows(policy)?, rationals(initial)?);
        let result = py
            .detach(|| self.0.discounted_state_action_occupancy(&policy, &initial))
            .map_err(symrs_error)?;
        fraction_rows(py, &result)
    }

    fn performance_difference(
        &self,
        py: Python<'_>,
        reference: &Bound<'_, PyAny>,
        comparison: &Bound<'_, PyAny>,
        initial: &Bound<'_, PyAny>,
    ) -> PyResult<PyFraction> {
        let (reference, comparison, initial) = (
            rational_rows(reference)?,
            rational_rows(comparison)?,
            rationals(initial)?,
        );
        let result = py
            .detach(|| {
                self.0
                    .performance_difference(&reference, &comparison, &initial)
            })
            .map_err(symrs_error)?;
        fraction(py, &result)
    }

    fn policy_gradient(
        &self,
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        policy_derivative: &Bound<'_, PyAny>,
        initial: &Bound<'_, PyAny>,
    ) -> PyResult<PyFraction> {
        let (policy, derivative, initial) = (
            rational_rows(policy)?,
            rational_rows(policy_derivative)?,
            rationals(initial)?,
        );
        let result = py
            .detach(|| self.0.policy_gradient(&policy, &derivative, &initial))
            .map_err(symrs_error)?;
        fraction(py, &result)
    }

    fn softmax_policy_gradient(
        &self,
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        initial: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<PyFraction>>> {
        let (policy, initial) = (rational_rows(policy)?, rationals(initial)?);
        let result = py
            .detach(|| self.0.softmax_policy_gradient(&policy, &initial))
            .map_err(symrs_error)?;
        fraction_rows(py, &result)
    }
}

#[pyclass(frozen, name = "PolicyEvaluation", module = "symrs.ml.rl")]
struct PyPolicyEvaluation(PolicyEvaluation);

#[pymethods]
impl PyPolicyEvaluation {
    fn values(&self, py: Python<'_>) -> PyResult<Vec<PyFraction>> {
        fractions(py, self.0.values())
    }

    fn action_values(&self, py: Python<'_>) -> PyResult<Vec<Vec<PyFraction>>> {
        fraction_rows(py, self.0.action_values())
    }

    fn advantages(&self, py: Python<'_>) -> PyResult<Vec<Vec<PyFraction>>> {
        let result = py.detach(|| self.0.advantages());
        fraction_rows(py, &result)
    }
}

#[pyclass(frozen, name = "SymbolicAction", module = "symrs.ml.rl")]
struct PySymbolicAction(SymbolicAction);

#[pymethods]
impl PySymbolicAction {
    #[new]
    fn new(reward: Scalar, transitions: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(SymbolicAction::new(reward.0, exprs(transitions)?)))
    }
}

#[pyclass(frozen, name = "SymbolicFiniteMdp", module = "symrs.ml.rl")]
struct PySymbolicFiniteMdp(SymbolicFiniteMdp);

#[pymethods]
impl PySymbolicFiniteMdp {
    #[new]
    fn new(
        py: Python<'_>,
        actions: Vec<Vec<Py<PySymbolicAction>>>,
        gamma: Scalar,
    ) -> PyResult<Self> {
        py.detach(|| {
            SymbolicFiniteMdp::new(
                actions
                    .into_iter()
                    .map(|row| row.iter().map(|action| action.get().0.clone()).collect())
                    .collect(),
                gamma.0,
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    fn evaluate(
        &self,
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
    ) -> PyResult<PySymbolicPolicyEvaluation> {
        let policy = items(policy)?
            .map(|row| exprs(&row?))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| self.0.evaluate(&policy))
            .map(PySymbolicPolicyEvaluation)
            .map_err(symrs_error)
    }
}

#[pyclass(frozen, name = "SymbolicPolicyEvaluation", module = "symrs.ml.rl")]
struct PySymbolicPolicyEvaluation(SymbolicPolicyEvaluation);

#[pymethods]
impl PySymbolicPolicyEvaluation {
    /// Returns V and Q in state/action order, with undischarged hypotheses.
    fn values(&self, py: Python<'_>) -> PySymbolicStateActions {
        py.detach(|| PySymbolicStateActions(self.0.values().clone()))
    }

    fn advantages(&self, py: Python<'_>) -> Rows {
        py.detach(|| self.0.advantages().into_iter().map(expressions).collect())
    }

    fn discounted_occupancy(
        &self,
        py: Python<'_>,
        initial: &Bound<'_, PyAny>,
    ) -> PyResult<PySymbolicStateActions> {
        let initial = exprs(initial)?;
        py.detach(|| self.0.discounted_occupancy(&initial))
            .map(PySymbolicStateActions)
            .map_err(symrs_error)
    }
}

#[pyclass(frozen, name = "SymbolicStateActions", module = "symrs.ml.rl")]
struct PySymbolicStateActions(SymbolicStateActions);

type Hypothesis = (&'static str, PyExpr, Option<PyExpr>);

#[pymethods]
impl PySymbolicStateActions {
    fn states(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| expressions(self.0.states()))
    }

    fn actions(&self, py: Python<'_>) -> Rows {
        py.detach(|| self.0.actions().into_iter().map(expressions).collect())
    }

    /// Returns (relation, left argument, optional right argument).
    fn hypotheses(&self) -> PyResult<Vec<Hypothesis>> {
        self.0.hypotheses().iter().map(hypothesis).collect()
    }

    /// Returns (predicate name, arguments) for matrix-wide domain conditions.
    fn domain_conditions(&self) -> Vec<(String, Vec<PyExpr>)> {
        self.0
            .domain_conditions()
            .iter()
            .map(|condition| match condition {
                DomainCondition::NonZero(expr) => {
                    ("nonzero".to_owned(), vec![PyExpr::from_expr(expr.clone())])
                }
                DomainCondition::Predicate { name, args } => {
                    (name.as_ref().to_owned(), expressions(args.iter().cloned()))
                }
            })
            .collect()
    }
}

fn hypothesis(value: &Predicate) -> PyResult<Hypothesis> {
    let (kind, left, right) = match value {
        Predicate::Equal { left, right } => ("equal", left, Some(right)),
        Predicate::NonNegative(expr) => ("nonnegative", expr, None),
        Predicate::Positive(expr) => ("positive", expr, None),
        _ => return Err(symrs_error("unsupported symbolic MDP hypothesis")),
    };
    Ok((
        kind,
        PyExpr::from_expr(left.clone()),
        right.cloned().map(PyExpr::from_expr),
    ))
}
