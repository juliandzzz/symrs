use num_traits::One;
use symrs::{DomainCondition, Expr, Predicate, RationalFunction, SymbolicExprMatrix};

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

/// Finite discounted MDP with exact scalar rewards and rational-function dynamics.
/// The parameters are real. Unknown stochastic constraints are returned as hypotheses,
/// not automatically discharged. Symbolic comparisons to optimize a policy are not implied.
#[derive(Debug, Clone)]
pub struct SymbolicFiniteMdp {
    actions: Vec<Vec<SymbolicAction>>,
    gamma: Expr,
    hypotheses: Vec<Predicate>,
}

/// Fixed-policy Bellman solution, with its state resolvent retained for occupancy.
#[derive(Debug, Clone)]
pub struct SymbolicPolicyEvaluation {
    values: SymbolicStateActions,
    resolvent: SymbolicExprMatrix,
    policy: SymbolicExprMatrix,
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

    /// Solves `V=W Q`, `Q=r+gamma T V` by applying the state resolvent
    /// `(I - gamma W T)⁻¹` to the policy-weighted rewards `W r`. Only the
    /// transition operator enters field elimination, so rewards need not be rational functions.
    /// A well-defined stochastic specialization with `0 <= gamma < 1` is nonsingular.
    /// The output also preserves input restrictions and the determinant guard.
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
        let mixing = Self::policy_matrix(policy, &offsets)?;
        let continuation = self.continuation_matrix(offsets[offsets.len() - 1] - states)?;
        let averaged = mixing.mul(&continuation)?;
        let negative = averaged.try_map_entries(|entry| Ok(-entry))?;
        let resolvent = SymbolicExprMatrix::identity(states)?
            .add(&negative)?
            .inverse()?;
        let rewards = column(
            self.actions
                .iter()
                .flatten()
                .map(|action| action.reward.clone()),
        )?;
        let state_values = resolvent.mul(&mixing.mul(&rewards)?)?;
        let action_values = rewards
            .add(&continuation.mul(&state_values)?)?
            .try_map_entries(|entry| {
                let normalized = RationalFunction::from_expr_algebraic(entry)
                    .and_then(|rational| rational.to_expr())
                    .map(|expr| expr.with_conditions(entry.domain_conditions().iter().cloned()))
                    .unwrap_or_else(|_| entry.clone());
                Ok(normalized)
            })?;
        Ok(SymbolicPolicyEvaluation {
            values: SymbolicStateActions::from_blocks(
                &state_values,
                &action_values,
                offsets,
                hypotheses,
            )?,
            resolvent,
            policy: mixing,
            continuation_normalizer: 1 - &self.gamma,
        })
    }

    fn policy_matrix(
        policy: &[Vec<Expr>],
        offsets: &[usize],
    ) -> Result<SymbolicExprMatrix, RlError> {
        let states = policy.len();
        let actions = offsets[offsets.len() - 1] - states;
        let entries = policy
            .iter()
            .zip(offsets)
            .enumerate()
            .flat_map(|(state, (row, start))| {
                row.iter()
                    .enumerate()
                    .map(move |(action, p)| (state, start - states + action, p.clone()))
            });
        Ok(SymbolicExprMatrix::from_triplets(states, actions, entries)?)
    }

    fn continuation_matrix(&self, actions: usize) -> Result<SymbolicExprMatrix, RlError> {
        let entries = self
            .actions
            .iter()
            .flatten()
            .enumerate()
            .flat_map(|(action, model)| {
                model
                    .transitions
                    .iter()
                    .enumerate()
                    .map(move |(state, p)| (action, state, &self.gamma * p))
            });
        Ok(SymbolicExprMatrix::from_triplets(
            actions,
            self.actions.len(),
            entries,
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
    /// The state and state-action components are `(I - gamma W T)⁻ᵀ (1-gamma) d₀` and `Wᵀ d`.
    pub fn discounted_occupancy(&self, initial: &[Expr]) -> Result<SymbolicStateActions, RlError> {
        self.values.solve_occupancy(
            initial,
            &self.resolvent,
            &self.policy,
            &self.continuation_normalizer,
        )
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

    fn solve_occupancy(
        &self,
        initial: &[Expr],
        resolvent: &SymbolicExprMatrix,
        policy: &SymbolicExprMatrix,
        normalizer: &Expr,
    ) -> Result<Self, RlError> {
        if initial.len() != resolvent.rows() {
            return Err(RlError::Shape("initial distribution"));
        }
        let mut hypotheses = self.hypotheses.clone();
        stochastic_row(initial, "initial distribution", &mut hypotheses)?;
        let rhs = column(initial.iter().map(|p| normalizer * p))?;
        let state = resolvent.transpose()?.mul(&rhs)?;
        let action = policy.transpose()?.mul(&state)?;
        Self::from_blocks(&state, &action, self.offsets.clone(), hypotheses)
    }

    fn from_blocks(
        state: &SymbolicExprMatrix,
        action: &SymbolicExprMatrix,
        offsets: Vec<usize>,
        hypotheses: Vec<Predicate>,
    ) -> Result<Self, RlError> {
        let entries = [state, action].into_iter().flat_map(|block| {
            (0..block.rows()).map(|i| {
                block
                    .entry(i, 0)
                    .expect("index belongs to the result column")
            })
        });
        let conditions = state
            .domain_conditions()
            .iter()
            .chain(action.domain_conditions());
        let mut entries = entries;
        let first = entries.next().expect("an MDP has at least one state");
        let column =
            column(std::iter::once(first.with_conditions(conditions.cloned())).chain(entries))?;
        Ok(Self {
            column,
            offsets,
            hypotheses,
        })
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
