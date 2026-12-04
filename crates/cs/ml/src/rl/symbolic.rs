use num_traits::One;
use symrs::{DomainCondition, Expr, Predicate, SymbolicExprMatrix};

use super::{RlError, discounted, in_unit_interval};

/// An exact expected reward and a row of successor-state probabilities.
#[derive(Debug, Clone)]
pub struct SymbolicAction {
    reward: Expr,
    transitions: Vec<Expr>,
}

impl SymbolicAction {
    pub fn new(reward: Expr, transitions: Vec<Expr>) -> Self {
        Self {
            reward,
            transitions,
        }
    }
}

/// Finite discounted MDP whose discount, rewards, and probabilities are exact rational functions.
/// The parameters are real. Unknown stochastic constraints are returned as hypotheses,
/// not automatically discharged. Symbolic comparisons to optimize a policy are not implied.
#[derive(Debug, Clone)]
pub struct SymbolicFiniteMdp {
    actions: Vec<Vec<SymbolicAction>>,
    gamma: Expr,
    hypotheses: Vec<Predicate>,
}

/// Fixed-policy Bellman solution, with its block operator retained for occupancy solves.
#[derive(Debug, Clone)]
pub struct SymbolicPolicyEvaluation {
    values: SymbolicStateActions,
    operator: SymbolicExprMatrix,
    continuation_normalizer: Expr,
}

/// State and action components of a symbolic solve, in their original model order.
/// A specialization is valid only on both [`Self::hypotheses`] and [`Self::domain_conditions`].
#[derive(Debug, Clone)]
pub struct SymbolicStateActions {
    column: SymbolicExprMatrix,
    offsets: Vec<usize>,
    hypotheses: Vec<Predicate>,
}

impl SymbolicFiniteMdp {
    /// Checks dimensions and constant stochastic constraints, recording undecided real sign
    /// and unit-mass constraints. Every state must have at least one action.
    pub fn new(actions: Vec<Vec<SymbolicAction>>, gamma: Expr) -> Result<Self, RlError> {
        let mut hypotheses = Vec::new();
        if let Some(value) = gamma.as_rational() {
            if !discounted(value) {
                return Err(RlError::Interval("discount"));
            }
        } else {
            hypotheses.extend([
                Predicate::nonnegative(gamma.clone()),
                Predicate::positive(1 - &gamma),
            ]);
        }
        if actions.is_empty() || actions.iter().any(|row| row.is_empty()) {
            return Err(RlError::Shape("actions"));
        }
        for action in actions.iter().flatten() {
            if action.transitions.len() != actions.len() {
                return Err(RlError::Shape("action transition"));
            }
            stochastic_row(&action.transitions, "action transition", &mut hypotheses)?;
        }
        Ok(Self {
            actions,
            gamma,
            hypotheses,
        })
    }

    /// Solves `V=W Q`, `Q=r+gamma T V` in one exact square system over rational functions.
    /// `W` mixes actions by `policy`; `T` maps state values to expected successor values.
    /// A well-defined stochastic specialization with `0 <= gamma < 1` is nonsingular.
    /// The output also preserves input restrictions and the determinant guard from elimination.
    /// Errors include invalid dimensions, known invalid probabilities, unsupported scalar algebra
    /// and the underlying symbolic matrix resource limits.
    pub fn evaluate(&self, policy: &[Vec<Expr>]) -> Result<SymbolicPolicyEvaluation, RlError> {
        if policy.len() != self.actions.len() {
            return Err(RlError::Shape("policy"));
        }
        let mut hypotheses = self.hypotheses.clone();
        let states = self.actions.len();
        let mut offsets = vec![states];
        for (row, actions) in policy.iter().zip(&self.actions) {
            if row.len() != actions.len() {
                return Err(RlError::Shape("policy"));
            }
            stochastic_row(row, "policy row", &mut hypotheses)?;
            offsets.push(
                offsets
                    .last()
                    .expect("offset vector begins with the state count")
                    + row.len(),
            );
        }
        let operator = self.bellman_operator(policy, &offsets)?;
        let rhs = column(
            (0..states).map(|_| Expr::integer(0)).chain(
                self.actions
                    .iter()
                    .flatten()
                    .map(|action| action.reward.clone()),
            ),
        )?;
        let solution = operator.solve(&rhs)?;
        Ok(SymbolicPolicyEvaluation {
            values: SymbolicStateActions {
                column: solution,
                offsets,
                hypotheses,
            },
            operator,
            continuation_normalizer: 1 - &self.gamma,
        })
    }

    fn bellman_operator(
        &self,
        policy: &[Vec<Expr>],
        offsets: &[usize],
    ) -> Result<SymbolicExprMatrix, RlError> {
        let size = *offsets
            .last()
            .expect("offset vector begins with the state count");
        let diagonal = (0..size).map(|i| (i, i, Expr::integer(1)));
        let weighted_actions =
            policy
                .iter()
                .zip(offsets)
                .enumerate()
                .flat_map(|(state, (row, start))| {
                    row.iter()
                        .enumerate()
                        .map(move |(action, p)| (state, start + action, -p))
                });
        let negative_gamma = -&self.gamma;
        let discounted_transitions =
            self.actions
                .iter()
                .flatten()
                .enumerate()
                .flat_map(|(a, action)| {
                    let action_row = self.actions.len() + a;
                    let negative_gamma = &negative_gamma;
                    action
                        .transitions
                        .iter()
                        .enumerate()
                        .map(move |(next, p)| (action_row, next, negative_gamma * p))
                });
        Ok(SymbolicExprMatrix::from_triplets(
            size,
            size,
            diagonal
                .chain(weighted_actions)
                .chain(discounted_transitions),
        )?)
    }
}

impl SymbolicPolicyEvaluation {
    /// Returns `V` in the state component and `Q` in the action component.
    pub fn values(&self) -> &SymbolicStateActions {
        &self.values
    }

    /// Returns `Q(s,a)-V(s)` in state/action order, with scalar domain guards preserved.
    pub fn advantages(&self) -> Vec<Vec<Expr>> {
        self.values
            .actions()
            .into_iter()
            .zip(self.values.states())
            .map(|(row, v)| row.into_iter().map(|q| q - &v).collect())
            .collect()
    }

    /// Returns normalized state and state-action occupancies from a symbolic initial law.
    /// The transposed block Bellman system shares the same nonsingularity condition.
    pub fn discounted_occupancy(&self, initial: &[Expr]) -> Result<SymbolicStateActions, RlError> {
        if initial.len() != self.values.offsets[0] {
            return Err(RlError::Shape("initial distribution"));
        }
        let mut hypotheses = self.values.hypotheses.clone();
        stochastic_row(initial, "initial distribution", &mut hypotheses)?;
        let rhs = column(
            initial
                .iter()
                .map(|p| &self.continuation_normalizer * p)
                .chain((initial.len()..self.operator.rows()).map(|_| Expr::integer(0))),
        )?;
        let solution = self.operator.transpose()?.solve(&rhs)?;
        Ok(SymbolicStateActions {
            column: solution,
            offsets: self.values.offsets.clone(),
            hypotheses,
        })
    }
}

impl SymbolicStateActions {
    /// State components in input state order; every entry retains the full scalar domain.
    pub fn states(&self) -> Vec<Expr> {
        (0..self.offsets[0])
            .map(|index| self.entry(index))
            .collect()
    }

    /// Action components grouped by state and preserving within-state action order.
    pub fn actions(&self) -> Vec<Vec<Expr>> {
        self.offsets
            .windows(2)
            .map(|row| (row[0]..row[1]).map(|index| self.entry(index)).collect())
            .collect()
    }

    /// Undischarged model and policy constraints, plus initial-law constraints for occupancy.
    pub fn hypotheses(&self) -> &[Predicate] {
        &self.hypotheses
    }

    /// Matrix-wide scalar restrictions, including nonzero denominators and the Bellman determinant.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        self.column.domain_conditions()
    }

    fn entry(&self, index: usize) -> Expr {
        self.column
            .entry(index, 0)
            .expect("state/action offsets index the solution column")
            .with_conditions(self.domain_conditions().iter().cloned())
    }
}

fn stochastic_row(
    probabilities: &[Expr],
    label: &'static str,
    hypotheses: &mut Vec<Predicate>,
) -> Result<(), RlError> {
    for p in probabilities {
        if let Some(value) = p.as_rational() {
            if !in_unit_interval(value) {
                return Err(RlError::Distribution(label));
            }
        } else {
            hypotheses.push(Predicate::nonnegative(p.clone()));
        }
    }
    let sum = Expr::add(probabilities.iter().cloned());
    if let Some(constant) = sum.as_rational() {
        if !constant.is_one() {
            return Err(RlError::Distribution(label));
        }
    } else {
        hypotheses.push(Predicate::equal(sum, Expr::integer(1)));
    }
    Ok(())
}

fn column(values: impl IntoIterator<Item = Expr>) -> Result<SymbolicExprMatrix, RlError> {
    Ok(SymbolicExprMatrix::from_rows(
        values.into_iter().map(|value| vec![value]).collect(),
    )?)
}
