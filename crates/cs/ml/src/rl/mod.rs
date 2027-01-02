//! Exact reinforcement learning for finite models, sampled trajectories, and continuous control.
//!
//! [`FiniteMdp`] uses exact rationals and supports policy optimization. [`SymbolicFiniteMdp`]
//! instead gives conditional exact policy evaluations over rational functions. [`trajectory`]
//! computes sample contributions rather than asserting unbiasedness or convergence.

pub mod bandit;
pub mod continuous;
mod finite;
pub mod preference;
mod symbolic;
pub mod trajectory;

pub use finite::{Action, FiniteMdp, PolicyEvaluation};
pub use symbolic::{
    SymbolicAction, SymbolicFiniteMdp, SymbolicPolicyEvaluation, SymbolicStateActions,
};

use num_rational::BigRational;
use num_traits::{One, Signed};
use thiserror::Error;

/// Invalid inputs to finite reinforcement-learning calculations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RlError {
    #[error("{0} has dimensions inconsistent with the model")]
    Shape(&'static str),
    #[error("{0} must be a nonnegative vector with unit mass")]
    Distribution(&'static str),
    #[error("each policy derivative row must sum to zero")]
    DerivativeMass,
    #[error("finite softmax logits require strictly positive action probabilities")]
    BoundaryPolicy,
    #[error("the policy-weighted score must have zero mean")]
    UncenteredScore,
    #[error("{0} is outside its permitted interval")]
    Interval(&'static str),
    #[error("behavior policy does not cover the target policy")]
    MissingSupport,
    #[error("trajectory contains an event with zero behavior probability")]
    ImpossibleSample,
    #[error("a suboptimal arm is required")]
    NotSuboptimal,
    #[error(transparent)]
    Matrix(#[from] symrs::math::SymbolicMatrixError),
}

fn unit_mass(weights: &[BigRational]) -> bool {
    !weights.iter().any(Signed::is_negative) && weights.iter().sum::<BigRational>().is_one()
}

fn in_unit_interval(value: &BigRational) -> bool {
    !value.is_negative() && value <= &BigRational::one()
}

fn discounted(gamma: &BigRational) -> bool {
    !gamma.is_negative() && gamma < &BigRational::one()
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational as Q;
    use symrs::{Expr, ln};

    use super::bandit::{
        Divergence, bernoulli_lai_robbins, discrete_kl, pinsker_kl_lower_bound, total_variation,
    };
    use super::trajectory::{
        ActionRatio, RetraceStep, ScoreStep, generalized_advantage, importance_sampled_returns,
        optimal_variance_baseline, reinforce, retrace_targets,
    };
    use super::{Action, FiniteMdp, RlError, SymbolicAction, SymbolicFiniteMdp};

    #[test]
    fn exact_bellman_optimality_and_occupancies() {
        let model = example_mdp();
        let policy = vec![vec![q(1, 2), q(1, 2)], vec![int(1)]];
        let initial = [int(1), int(0)];
        let evaluation = model.evaluate(&policy).unwrap();
        assert_eq!(evaluation.values(), &[int(4), int(6)]);
        assert_eq!(
            evaluation.action_values(),
            &[vec![int(3), int(5)], vec![int(6)]]
        );
        assert_eq!(
            evaluation.advantages(),
            vec![vec![int(-1), int(1)], vec![int(0)]]
        );
        assert_eq!(
            model.policy_backup(&policy, evaluation.values()).unwrap(),
            evaluation.values()
        );
        assert_eq!(
            model.discounted_occupancy(&policy, &initial).unwrap(),
            [q(2, 3), q(1, 3)]
        );
        assert_eq!(
            model
                .discounted_state_action_occupancy(&policy, &initial)
                .unwrap(),
            vec![vec![q(1, 3), q(1, 3)], vec![q(1, 3)]]
        );
        let (actions, optimal) = model.optimize().unwrap();
        assert_eq!(actions, [1, 0]);
        assert_eq!(optimal.values(), &[int(5), int(6)]);
        assert_eq!(
            model.optimality_backup(optimal.values()).unwrap(),
            optimal.values()
        );
    }

    #[test]
    fn policy_performance_identity_and_gradients() {
        let model = example_mdp();
        let reference = vec![vec![q(1, 2), q(1, 2)], vec![int(1)]];
        let target = vec![vec![int(0), int(1)], vec![int(1)]];
        let initial = [int(1), int(0)];
        let exact = &model.evaluate(&target).unwrap().values()[0]
            - &model.evaluate(&reference).unwrap().values()[0];
        assert_eq!(
            model
                .performance_difference(&reference, &target, &initial)
                .unwrap(),
            exact
        );
        assert_eq!(
            model
                .performance_difference(&target, &reference, &initial)
                .unwrap(),
            -exact
        );
        assert_eq!(
            model
                .policy_gradient(&reference, &[vec![int(-1), int(1)], vec![int(0)]], &initial)
                .unwrap(),
            q(8, 3)
        );
        assert_eq!(
            model.softmax_policy_gradient(&reference, &initial).unwrap(),
            vec![vec![q(-2, 3), q(2, 3)], vec![int(0)]]
        );
        assert!(matches!(
            model.softmax_policy_gradient(&target, &initial),
            Err(RlError::BoundaryPolicy)
        ));
        assert!(matches!(
            model.policy_gradient(&reference, &[vec![int(0), int(1)], vec![int(0)]], &initial),
            Err(RlError::DerivativeMass)
        ));
    }

    #[test]
    fn discounted_model_rejects_bad_boundaries_and_retains_ties() {
        assert!(matches!(
            Action::new(int(0), vec![int(-1), int(2)]),
            Err(RlError::Distribution(_))
        ));
        assert!(matches!(
            FiniteMdp::new(Vec::new(), int(1)),
            Err(RlError::Interval(_))
        ));
        let a = Action::new(int(2), vec![int(1)]).unwrap();
        let model = FiniteMdp::new(vec![vec![a.clone(), a]], int(0)).unwrap();
        let (actions, exact) = model.optimize().unwrap();
        assert_eq!(actions, [0]);
        assert_eq!(exact.values(), [int(2)]);
        assert!(matches!(
            model.evaluate(&[vec![int(1)]]),
            Err(RlError::Shape(_))
        ));
        assert!(matches!(
            model.evaluate(&[vec![int(1), int(1)]]),
            Err(RlError::Distribution(_))
        ));
    }

    #[test]
    fn one_step_reinforce_expectation_recovers_the_softmax_bellman_gradient() {
        let action_probabilities = [q(1, 3), q(2, 3)];
        let rewards = [int(-2), int(7)];
        let actions = rewards
            .iter()
            .map(|reward| Action::new(reward.clone(), vec![int(1)]).unwrap())
            .collect();
        let model = FiniteMdp::new(vec![actions], int(0)).unwrap();
        let gradient = model
            .softmax_policy_gradient(&[action_probabilities.to_vec()], &[int(1)])
            .unwrap();
        let baseline = int(13);
        let mut expected = [int(0), int(0)];
        for (action, probability) in action_probabilities.iter().enumerate() {
            let mut score = action_probabilities.each_ref().map(|p| -p);
            score[action] += int(1);
            let sample = reinforce(
                &int(0),
                &[ScoreStep::new(&rewards[action], &baseline, &score)],
            )
            .unwrap();
            for (sum, component) in expected.iter_mut().zip(sample) {
                *sum += probability * component;
            }
        }
        assert_eq!(expected, gradient[0].as_slice());
    }

    #[test]
    fn policy_iteration_propagates_a_delayed_greedy_improvement() {
        let actions = vec![
            vec![
                Action::new(int(1), vec![int(1), int(0)]).unwrap(),
                Action::new(int(0), vec![int(0), int(1)]).unwrap(),
            ],
            vec![
                Action::new(int(0), vec![int(0), int(1)]).unwrap(),
                Action::new(int(5), vec![int(0), int(1)]).unwrap(),
            ],
        ];
        let model = FiniteMdp::new(actions, q(1, 2)).unwrap();
        let initial_policy = vec![vec![int(1), int(0)], vec![int(1), int(0)]];
        let first = model.evaluate(&initial_policy).unwrap();
        assert!(first.action_values()[0][0] > first.action_values()[0][1]);
        let (policy, optimal) = model.optimize().unwrap();
        assert_eq!(policy, [1, 1]);
        assert_eq!(optimal.values(), &[int(5), int(10)]);
    }

    #[test]
    fn reinforce_and_gae_have_distinct_discount_and_bootstrap_semantics() {
        let rewards = [int(2), int(3)];
        let baselines = [int(1), int(0)];
        let scores = [vec![int(2)], vec![int(-1)]];
        let steps = [
            ScoreStep::new(&rewards[0], &baselines[0], &scores[0]),
            ScoreStep::new(&rewards[1], &baselines[1], &scores[1]),
        ];
        let values = [int(1), int(2), int(4)];
        assert_eq!(reinforce(&q(1, 2), &steps).unwrap(), [q(7, 2)]);
        assert_eq!(
            generalized_advantage(&q(1, 2), &q(1, 2), &rewards, &values).unwrap(),
            [q(11, 4), int(3)]
        );
        assert_eq!(
            generalized_advantage(&q(1, 2), &int(0), &rewards, &values).unwrap(),
            [int(2), int(3)]
        );
        assert_eq!(
            generalized_advantage(&q(1, 2), &int(1), &rewards, &values).unwrap(),
            [q(7, 2), int(3)]
        );
        assert!(generalized_advantage(&q(1, 2), &int(1), &rewards, &values[..2]).is_err());
    }

    #[test]
    fn importance_weights_and_retrace_use_correct_time_indices() {
        let behavior = [q(1, 2), q(1, 2)];
        let ratios = [
            ActionRatio::new(&[int(1), int(0)], &behavior, 0).unwrap(),
            ActionRatio::new(&[q(1, 4), q(3, 4)], &behavior, 0).unwrap(),
        ];
        let rewards = [int(2), int(3)];
        let estimates = importance_sampled_returns(&q(1, 2), &rewards, &ratios).unwrap();
        assert_eq!(estimates.trajectory(), &q(7, 2));
        assert_eq!(estimates.per_decision(), &q(11, 2));
        let q_values = [int(1), int(2)];
        let next_values = [int(2), int(4)];
        let steps = [
            RetraceStep::new(&rewards[0], &q_values[0], &next_values[0], &ratios[0]),
            RetraceStep::new(&rewards[1], &q_values[1], &next_values[1], &ratios[1]),
        ];
        assert_eq!(
            retrace_targets(&q(1, 2), &q(1, 2), &steps).unwrap(),
            [q(27, 8), int(5)]
        );
        assert_eq!(
            retrace_targets(&q(1, 2), &int(0), &steps).unwrap(),
            [int(3), int(5)]
        );
        let clipped = [
            steps[0],
            RetraceStep::new(&rewards[1], &q_values[1], &next_values[1], &ratios[0]),
        ];
        assert_eq!(
            retrace_targets(&q(1, 2), &q(1, 2), &clipped).unwrap(),
            [q(15, 4), int(5)]
        );
        assert!(matches!(
            ActionRatio::new(&behavior, &[int(1), int(0)], 0),
            Err(RlError::MissingSupport)
        ));
        assert!(matches!(
            ActionRatio::new(&[int(1), int(0)], &[int(1), int(0)], 1),
            Err(RlError::ImpossibleSample)
        ));
    }

    #[test]
    fn variance_baseline_is_score_weighted_and_handles_degeneracy() {
        let p = [q(1, 3), q(2, 3)];
        let scores = [vec![int(2)], vec![int(-1)]];
        let returns = [int(1), int(7)];
        assert_eq!(
            optimal_variance_baseline(&p, &scores, &returns).unwrap(),
            Some(int(3))
        );
        let squared_norm = |baseline: Q| {
            p.iter()
                .zip(&scores)
                .zip(&returns)
                .map(|((p, score), g)| {
                    let sample = &score[0] * (g - &baseline);
                    p * &sample * sample
                })
                .sum::<Q>()
        };
        assert!(squared_norm(int(3)) < squared_norm(int(5)));
        assert_eq!(
            optimal_variance_baseline(&p, &[vec![int(0)], vec![int(0)]], &returns).unwrap(),
            None
        );
        assert!(matches!(
            optimal_variance_baseline(&[q(1, 2), q(1, 2)], &scores, &returns),
            Err(RlError::UncenteredScore)
        ));
    }

    #[test]
    fn bernoulli_information_and_asymptotic_coefficients_are_exact() {
        let p = [int(0), int(1)];
        let reference = [q(1, 2), q(1, 2)];
        let ln_two = ln(Expr::integer(2));
        assert_eq!(
            discrete_kl(&p, &reference).unwrap(),
            Divergence::Finite(ln_two.clone())
        );
        assert_eq!(
            discrete_kl(&reference, &p).unwrap(),
            Divergence::PositiveInfinity
        );
        assert_eq!(
            discrete_kl(&p, &p).unwrap(),
            Divergence::Finite(Expr::integer(0))
        );
        assert_eq!(total_variation(&p, &reference).unwrap(), q(1, 2));
        assert_eq!(pinsker_kl_lower_bound(&p, &reference).unwrap(), q(1, 2));
        let bound = bernoulli_lai_robbins(&int(0), &q(1, 2)).unwrap();
        let coefficient = Expr::pow(ln_two, -1).unwrap();
        assert_eq!(bound.pulls_per_log_rounds(), &coefficient);
        assert_eq!(
            bound.regret_per_log_rounds(),
            Expr::mul([Expr::rational(1, 2).unwrap(), coefficient])
        );
        assert!(matches!(
            bernoulli_lai_robbins(&int(0), &int(1)),
            Err(RlError::Interval(_))
        ));
        assert!(matches!(
            bernoulli_lai_robbins(&q(1, 2), &q(1, 2)),
            Err(RlError::NotSuboptimal)
        ));
    }

    #[test]
    fn symbolic_bellman_and_occupancy_satisfy_exact_primal_and_dual_equations() {
        let a = Expr::symbol("odds");
        let p = a.div(&(1 + &a)).unwrap();
        let u = Expr::symbol("policy");
        let g = Expr::symbol("discount");
        let r = Expr::symbol("reward");
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let exit = Expr::integer(2);
        let model = SymbolicFiniteMdp::new(
            vec![
                vec![
                    SymbolicAction::new(r.clone(), vec![p.clone(), 1 - &p]),
                    SymbolicAction::new(exit.clone(), vec![zero.clone(), one.clone()]),
                ],
                vec![SymbolicAction::new(
                    zero.clone(),
                    vec![zero.clone(), one.clone()],
                )],
            ],
            g.clone(),
        )
        .unwrap();
        let result = model
            .evaluate(&[vec![u.clone(), 1 - &u], vec![one.clone()]])
            .unwrap();
        let v = result.values().states();
        let q = result.values().actions();
        let guard = result.values().domain_conditions();
        assert!(
            p.domain_conditions()
                .iter()
                .all(|domain| guard.contains(domain))
        );
        assert!(
            guard.len() > p.domain_conditions().len(),
            "Bellman determinant introduces an additional guard"
        );
        assert!(
            result
                .values()
                .hypotheses()
                .contains(&symrs::Predicate::positive(1 - &g))
        );
        assert_expr_zero(&v[0] - &u * &q[0][0] - (1 - &u) * &q[0][1]);
        assert_expr_zero(&q[0][0] - r - &g * (&p * &v[0] + (1 - &p) * &v[1]));
        assert_expr_zero(&q[0][1] - exit - &g * &v[1]);
        assert_expr_zero(v[1].clone());
        assert_expr_zero(&result.advantages()[0][0] - &q[0][0] + &v[0]);
        let occupancy = result.discounted_occupancy(&[one, zero]).unwrap();
        let d = occupancy.states();
        let d_actions = occupancy.actions();
        assert_expr_zero(&d[0] * (1 - &g * &u * &p) - (1 - &g));
        assert_expr_zero(&d[0] + &d[1] - 1);
        assert_expr_zero(&d_actions[0][0] - u * &d[0]);
    }

    #[test]
    fn symbolic_bellman_applies_the_resolvent_to_transcendental_rewards() {
        let gamma = Expr::symbol("gamma");
        let reward = symrs::exp(Expr::symbol("x"));
        let one = Expr::integer(1);
        let model = SymbolicFiniteMdp::new(
            vec![vec![SymbolicAction::new(reward.clone(), vec![one.clone()])]],
            gamma.clone(),
        )
        .unwrap();
        let result = model.evaluate(&[vec![one.clone()]]).unwrap();
        let value = result.values().states().pop().unwrap();
        for (gamma, factor) in [(0, 1), (1, 2), (2, 3)] {
            let binding = std::collections::HashMap::from([(
                symrs::Symbol::new("gamma"),
                Expr::rational(gamma, factor).unwrap(),
            )]);
            let specialized =
                symrs::traversal::substitute_symbols(&value, &binding, |name, args| {
                    Ok(Expr::apply(name, args))
                })
                .unwrap();
            assert_eq!(specialized.without_conditions(), factor * &reward);
        }
        assert!(!result.values().domain_conditions().is_empty());
        let occupancy = result
            .discounted_occupancy(std::slice::from_ref(&one))
            .unwrap();
        assert_expr_zero(&occupancy.states()[0] - one);
    }

    #[test]
    fn symbolic_rows_do_not_assume_unproved_normalizations_or_accept_bad_constants() {
        let left = Expr::symbol("left");
        let right = Expr::symbol("right");
        let one = Expr::integer(1);
        let action = SymbolicAction::new(Expr::symbol("reward"), vec![one.clone()]);
        let model =
            SymbolicFiniteMdp::new(vec![vec![action.clone(), action]], Expr::integer(0)).unwrap();
        let evaluation = model
            .evaluate(&[vec![left.clone(), right.clone()]])
            .unwrap();
        let v = evaluation.values().states();
        let q = evaluation.values().actions();
        assert_expr_zero(&v[0] - &left * &q[0][0] - &right * &q[0][1]);
        assert!(
            evaluation
                .values()
                .hypotheses()
                .contains(&symrs::Predicate::equal(left + right, one.clone()))
        );
        assert!(matches!(
            model.evaluate(&[vec![one.clone(), one]]),
            Err(RlError::Distribution("policy row"))
        ));
    }

    fn assert_expr_zero(residual: Expr) {
        let rhs = symrs::SymbolicExprMatrix::from_rows(vec![vec![residual]]).unwrap();
        let reduced = symrs::SymbolicExprMatrix::identity(1)
            .unwrap()
            .solve(&rhs)
            .unwrap();
        assert_eq!(
            reduced.stored_entries(),
            0,
            "nonzero exact Bellman residual {reduced:?}"
        );
    }

    fn example_mdp() -> FiniteMdp {
        let stay = Action::new(int(1), vec![int(1), int(0)]).unwrap();
        let leave = Action::new(int(2), vec![int(0), int(1)]).unwrap();
        let absorb = Action::new(int(3), vec![int(0), int(1)]).unwrap();
        FiniteMdp::new(vec![vec![stay, leave], vec![absorb]], q(1, 2)).unwrap()
    }

    fn int(n: i64) -> Q {
        Q::from_integer(n.into())
    }

    fn q(n: i64, d: i64) -> Q {
        Q::new(n.into(), d.into())
    }
}
