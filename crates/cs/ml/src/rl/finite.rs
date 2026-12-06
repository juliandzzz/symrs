use num_rational::BigRational as Q;
use num_traits::{One, Zero};
use symrs::{Expr, SymbolicExprMatrix};

use super::{RlError, discounted, unit_mass};

/// An action with an expected immediate reward and a distribution over successor states.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Action {
    reward: Q,
    transitions: Vec<Q>,
}

impl Action {
    pub fn new(reward: Q, transitions: Vec<Q>) -> Result<Self, RlError> {
        if !unit_mass(&transitions) {
            return Err(RlError::Distribution("action transition"));
        }
        Ok(Self {
            reward,
            transitions,
        })
    }

    /// Expected immediate reward conditional on this action.
    pub fn reward(&self) -> &Q {
        &self.reward
    }

    /// Successor-state probabilities in model state order.
    pub fn transition_probabilities(&self) -> &[Q] {
        &self.transitions
    }
}

/// Finite stationary discounted MDP, with at least one action per state and `0 <= gamma < 1`.
/// Action counts may differ by state. The reward on each action is its conditional expectation.
/// Exact solves and policy iteration inherit the size limits of [`SymbolicExprMatrix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FiniteMdp {
    actions: Vec<Vec<Action>>,
    gamma: Q,
}

/// Exact solution for a fixed stationary policy. Action-valued rows follow model action order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyEvaluation {
    values: Vec<Q>,
    action_values: Vec<Vec<Q>>,
}

impl PolicyEvaluation {
    pub fn values(&self) -> &[Q] {
        &self.values
    }

    pub fn action_values(&self) -> &[Vec<Q>] {
        &self.action_values
    }

    pub fn advantages(&self) -> Vec<Vec<Q>> {
        self.action_values
            .iter()
            .zip(&self.values)
            .map(|(row, v)| row.iter().map(|q| q - v).collect())
            .collect()
    }
}

impl FiniteMdp {
    pub fn new(actions: Vec<Vec<Action>>, gamma: Q) -> Result<Self, RlError> {
        if !discounted(&gamma) {
            return Err(RlError::Interval("discount"));
        }
        if actions.is_empty()
            || actions.iter().any(|row| {
                row.is_empty()
                    || row
                        .iter()
                        .any(|action| action.transitions.len() != actions.len())
            })
        {
            return Err(RlError::Shape("actions"));
        }
        Ok(Self { actions, gamma })
    }

    /// Available actions per state, in model state and action order.
    pub fn state_actions(&self) -> impl ExactSizeIterator<Item = &[Action]> + '_ {
        self.actions.iter().map(Vec::as_slice)
    }

    /// Discount applied to each successive step.
    pub fn discount(&self) -> &Q {
        &self.gamma
    }

    /// Fixed-policy Bellman backup `r_pi + gamma P_pi v`.
    pub fn policy_backup(&self, policy: &[Vec<Q>], values: &[Q]) -> Result<Vec<Q>, RlError> {
        self.validate_policy(policy)?;
        self.validate_states(values, "values")?;
        Ok(self
            .action_values(values)
            .iter()
            .zip(policy)
            .map(|(q, p)| dot(q, p))
            .collect())
    }

    /// Optimality backup `max_a [r(s,a) + gamma P(s,a) v]`.
    pub fn optimality_backup(&self, values: &[Q]) -> Result<Vec<Q>, RlError> {
        self.validate_states(values, "values")?;
        Ok(self
            .action_values(values)
            .into_iter()
            .map(|row| row.into_iter().max().expect("each state has an action"))
            .collect())
    }

    /// Solves `(I - gamma P_pi) V = r_pi` exactly, then computes `Q_pi`.
    pub fn evaluate(&self, policy: &[Vec<Q>]) -> Result<PolicyEvaluation, RlError> {
        self.validate_policy(policy)?;
        self.evaluate_policy(policy, &self.bellman_operator(policy)?)
    }

    /// Exact policy iteration. Returns one maximizing action index per state and its evaluation.
    /// Keeping the incumbent on ties ensures every nonterminal iteration strictly improves it.
    pub fn optimize(&self) -> Result<(Vec<usize>, PolicyEvaluation), RlError> {
        let mut selected = vec![0; self.actions.len()];
        loop {
            let policy: Vec<Vec<Q>> = self
                .actions
                .iter()
                .zip(&selected)
                .map(|(row, chosen)| {
                    (0..row.len())
                        .map(|i| Q::from_integer(u8::from(i == *chosen).into()))
                        .collect()
                })
                .collect();
            let evaluated = self.evaluate_policy(&policy, &self.bellman_operator(&policy)?)?;
            let mut improved = false;
            for (chosen, q) in selected.iter_mut().zip(evaluated.action_values()) {
                for (i, candidate) in q.iter().enumerate() {
                    if candidate > &q[*chosen] {
                        *chosen = i;
                        improved = true;
                    }
                }
            }
            if !improved {
                return Ok((selected, evaluated));
            }
        }
    }

    /// Normalized state occupancy `(1-gamma) sum_t gamma^t Pr_pi[S_t=s]` from `initial`.
    pub fn discounted_occupancy(
        &self,
        policy: &[Vec<Q>],
        initial: &[Q],
    ) -> Result<Vec<Q>, RlError> {
        self.validate_policy(policy)?;
        self.validate_initial(initial)?;
        self.occupancy(&self.bellman_operator(policy)?, initial)
    }

    /// Normalized state-action occupancy with rows in state order and columns in local action order.
    pub fn discounted_state_action_occupancy(
        &self,
        policy: &[Vec<Q>],
        initial: &[Q],
    ) -> Result<Vec<Vec<Q>>, RlError> {
        Ok(self
            .discounted_occupancy(policy, initial)?
            .into_iter()
            .zip(policy)
            .map(|(d, row)| row.iter().map(|p| p * &d).collect())
            .collect())
    }

    /// Kakade–Langford performance difference `J(comparison)-J(reference)` for the
    /// same MDP and initial law, with `J = E[sum_t gamma^t R_t]`.
    /// Uses comparison occupancy and reference advantage. No common action support is required.
    pub fn performance_difference(
        &self,
        reference: &[Vec<Q>],
        comparison: &[Vec<Q>],
        initial: &[Q],
    ) -> Result<Q, RlError> {
        let occupancy = self.discounted_occupancy(comparison, initial)?;
        let advantage = self.evaluate(reference)?.advantages();
        Ok(occupancy
            .iter()
            .zip(comparison.iter().zip(advantage))
            .map(|(d, (p, a))| d * dot(p, &a))
            .sum::<Q>()
            / (Q::one() - &self.gamma))
    }

    /// Directional derivative of the unnormalized discounted return for a fixed initial law.
    /// `policy_derivative` contains derivatives of probabilities, not log probabilities;
    /// rows must sum to zero. At a boundary this is the derivative of the smooth Bellman
    /// extension (and the one-sided derivative for a feasible inward direction).
    pub fn policy_gradient(
        &self,
        policy: &[Vec<Q>],
        policy_derivative: &[Vec<Q>],
        initial: &[Q],
    ) -> Result<Q, RlError> {
        self.validate_action_rows(policy_derivative, "policy derivative")?;
        if policy_derivative
            .iter()
            .any(|row| !row.iter().sum::<Q>().is_zero())
        {
            return Err(RlError::DerivativeMass);
        }
        let (visits, value) = self.policy_gradient_inputs(policy, initial)?;
        Ok(visits
            .iter()
            .zip(policy_derivative.iter().zip(value.action_values()))
            .map(|(d, (dp, q))| d * dot(dp, q))
            .sum())
    }

    /// Tabular softmax logit gradient of unnormalized discounted return.
    /// Every supplied probability must be positive, as required by finite logits.
    pub fn softmax_policy_gradient(
        &self,
        policy: &[Vec<Q>],
        initial: &[Q],
    ) -> Result<Vec<Vec<Q>>, RlError> {
        let (visits, value) = self.policy_gradient_inputs(policy, initial)?;
        if policy.iter().flatten().any(Zero::is_zero) {
            return Err(RlError::BoundaryPolicy);
        }
        Ok(visits
            .into_iter()
            .zip(policy.iter().zip(value.advantages()))
            .map(|(d, (p, a))| {
                p.iter()
                    .zip(a)
                    .map(|(p, advantage)| &d * p * advantage)
                    .collect()
            })
            .collect())
    }

    fn policy_gradient_inputs(
        &self,
        policy: &[Vec<Q>],
        initial: &[Q],
    ) -> Result<(Vec<Q>, PolicyEvaluation), RlError> {
        self.validate_policy(policy)?;
        self.validate_initial(initial)?;
        let operator = self.bellman_operator(policy)?;
        let visits = solve(&operator.transpose()?, initial.iter().cloned())?;
        let value = self.evaluate_policy(policy, &operator)?;
        Ok((visits, value))
    }

    fn action_values(&self, values: &[Q]) -> Vec<Vec<Q>> {
        self.actions
            .iter()
            .map(|row| {
                row.iter()
                    .map(|action| &action.reward + &self.gamma * dot(&action.transitions, values))
                    .collect()
            })
            .collect()
    }

    fn evaluate_policy(
        &self,
        policy: &[Vec<Q>],
        operator: &SymbolicExprMatrix,
    ) -> Result<PolicyEvaluation, RlError> {
        let rewards = self.actions.iter().zip(policy).map(|(row, weights)| {
            row.iter()
                .zip(weights)
                .map(|(action, p)| &action.reward * p)
                .sum()
        });
        let values = solve(operator, rewards)?;
        let action_values = self.action_values(&values);
        Ok(PolicyEvaluation {
            values,
            action_values,
        })
    }

    fn occupancy(&self, operator: &SymbolicExprMatrix, initial: &[Q]) -> Result<Vec<Q>, RlError> {
        let normalization = Q::one() - &self.gamma;
        solve(
            &operator.transpose()?,
            initial.iter().map(|p| &normalization * p),
        )
    }

    fn bellman_operator(&self, policy: &[Vec<Q>]) -> Result<SymbolicExprMatrix, RlError> {
        let n = self.actions.len();
        let rows = self
            .actions
            .iter()
            .zip(policy)
            .enumerate()
            .map(|(s, (row, weights))| {
                (0..n)
                    .map(|next| {
                        let transition: Q = row
                            .iter()
                            .zip(weights)
                            .map(|(action, p)| &action.transitions[next] * p)
                            .sum();
                        let diagonal = Q::from_integer(u8::from(s == next).into());
                        Expr::from_normalized_rational(diagonal - &self.gamma * transition)
                    })
                    .collect()
            })
            .collect();
        Ok(SymbolicExprMatrix::from_rows(rows)?)
    }

    fn validate_policy(&self, policy: &[Vec<Q>]) -> Result<(), RlError> {
        self.validate_action_rows(policy, "policy")?;
        if policy.iter().any(|row| !unit_mass(row)) {
            return Err(RlError::Distribution("policy row"));
        }
        Ok(())
    }

    fn validate_action_rows(&self, rows: &[Vec<Q>], label: &'static str) -> Result<(), RlError> {
        if rows.len() != self.actions.len()
            || rows
                .iter()
                .zip(&self.actions)
                .any(|(r, a)| r.len() != a.len())
        {
            return Err(RlError::Shape(label));
        }
        Ok(())
    }

    fn validate_initial(&self, initial: &[Q]) -> Result<(), RlError> {
        self.validate_states(initial, "initial distribution")?;
        if !unit_mass(initial) {
            return Err(RlError::Distribution("initial distribution"));
        }
        Ok(())
    }

    fn validate_states(&self, values: &[Q], label: &'static str) -> Result<(), RlError> {
        if values.len() != self.actions.len() {
            return Err(RlError::Shape(label));
        }
        Ok(())
    }
}

fn dot(a: &[Q], b: &[Q]) -> Q {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn solve(operator: &SymbolicExprMatrix, rhs: impl Iterator<Item = Q>) -> Result<Vec<Q>, RlError> {
    let rhs = SymbolicExprMatrix::from_rows(
        rhs.map(|x| vec![Expr::from_normalized_rational(x)])
            .collect(),
    )?;
    let solved = operator.solve(&rhs)?;
    (0..solved.rows())
        .map(|i| {
            Ok(solved
                .entry(i, 0)?
                .as_rational()
                .expect("linear system over Q")
                .clone())
        })
        .collect()
}
