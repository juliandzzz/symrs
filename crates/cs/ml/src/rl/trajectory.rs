use num_rational::BigRational as Q;
use num_traits::{One, Zero};

use super::{RlError, in_unit_interval, unit_mass};

/// One on-policy reward, action-independent baseline, and sampled `grad log pi(a|history)`.
#[derive(Debug, Clone, Copy)]
pub struct ScoreStep<'a> {
    reward: &'a Q,
    baseline: &'a Q,
    score: &'a [Q],
}

impl<'a> ScoreStep<'a> {
    pub fn new(reward: &'a Q, baseline: &'a Q, score: &'a [Q]) -> Self {
        Self {
            reward,
            baseline,
            score,
        }
    }
}

/// A sampled action likelihood ratio for distributions on a common action set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionRatio(Q);

impl ActionRatio {
    pub fn new(target: &[Q], behavior: &[Q], action: usize) -> Result<Self, RlError> {
        if target.len() != behavior.len() || action >= target.len() {
            return Err(RlError::Shape("off-policy actions"));
        }
        if !unit_mass(target) || !unit_mass(behavior) {
            return Err(RlError::Distribution("off-policy action row"));
        }
        if target
            .iter()
            .zip(behavior)
            .any(|(p, b)| b.is_zero() && !p.is_zero())
        {
            return Err(RlError::MissingSupport);
        }
        if behavior[action].is_zero() {
            return Err(RlError::ImpossibleSample);
        }
        Ok(Self(&target[action] / &behavior[action]))
    }
}

/// One transition contributing to a Retrace target, with `Q(s,a)` and `E_pi Q(s',a')`.
#[derive(Debug, Clone, Copy)]
pub struct RetraceStep<'a> {
    reward: &'a Q,
    action_value: &'a Q,
    next_expected_value: &'a Q,
    ratio: &'a ActionRatio,
}

impl<'a> RetraceStep<'a> {
    pub fn new(
        reward: &'a Q,
        action_value: &'a Q,
        next_expected_value: &'a Q,
        ratio: &'a ActionRatio,
    ) -> Self {
        Self {
            reward,
            action_value,
            next_expected_value,
            ratio,
        }
    }
}

/// REINFORCE contribution `sum_t gamma^t score_t (G_t - baseline_t)` for a complete episode.
/// Returns an exact sample, not the expectation. Unbiasedness assumes on-policy samples,
/// a differentiable policy with regular support, policy-independent environment and start law,
/// and integrability sufficient to differentiate under expectation. A baseline can depend on
/// the pre-action history (and be stop-gradient); it cannot depend on the sampled action.
pub fn reinforce(gamma: &Q, steps: &[ScoreStep<'_>]) -> Result<Vec<Q>, RlError> {
    validate_interval(gamma, "discount")?;
    let dimension = steps.first().map_or(0, |step| step.score.len());
    if steps.iter().any(|step| step.score.len() != dimension) {
        return Err(RlError::Shape("score vectors"));
    }
    let mut return_to_go = Q::zero();
    let mut gradient = vec![Q::zero(); dimension];
    for step in steps.iter().rev() {
        return_to_go = step.reward + gamma * return_to_go;
        let advantage = &return_to_go - step.baseline;
        for (sum, score) in gradient.iter_mut().zip(step.score) {
            *sum = gamma * &*sum + score * &advantage;
        }
    }
    Ok(gradient)
}

/// Finite-window GAE: `A_t = delta_t + gamma lambda A_{t+1}` with zero tail advantage.
/// `values` contains one more entry than `rewards`: the final state value (zero at termination).
/// An approximate critic or a truncated window need not yield an unbiased advantage estimate.
pub fn generalized_advantage(
    gamma: &Q,
    lambda: &Q,
    rewards: &[Q],
    values: &[Q],
) -> Result<Vec<Q>, RlError> {
    validate_interval(gamma, "discount")?;
    validate_interval(lambda, "trace decay")?;
    if values.len().checked_sub(1) != Some(rewards.len()) {
        return Err(RlError::Shape("critic values"));
    }
    let decay = gamma * lambda;
    let mut tail = Q::zero();
    let mut advantages = Vec::with_capacity(rewards.len());
    for (reward, window) in rewards.iter().zip(values.windows(2)).rev() {
        tail = reward + gamma * &window[1] - &window[0] + &decay * tail;
        advantages.push(tail.clone());
    }
    advantages.reverse();
    Ok(advantages)
}

/// Finite-window Retrace targets: `Q_t + delta_t + gamma c_{t+1}(target_{t+1}-Q_{t+1})`
/// where `c_t = lambda min(1, pi_t/mu_t)` and `delta_t = r_t + gamma E_pi Q_{t+1} - Q_t`.
/// Set the final `E_pi Q` to zero at termination or supply the target-policy bootstrap
/// at truncation. These are sample targets, not a certificate of convergence.
pub fn retrace_targets(
    gamma: &Q,
    lambda: &Q,
    steps: &[RetraceStep<'_>],
) -> Result<Vec<Q>, RlError> {
    validate_interval(gamma, "discount")?;
    validate_interval(lambda, "trace decay")?;
    let decay = gamma * lambda;
    let mut continuation = Q::zero();
    let mut targets = Vec::with_capacity(steps.len());
    for step in steps.iter().rev() {
        let target = step.reward + gamma * step.next_expected_value + continuation;
        continuation = &decay * (&step.ratio.0).min(&Q::one()) * (&target - step.action_value);
        targets.push(target);
    }
    targets.reverse();
    Ok(targets)
}

/// Importance-sampling contributions for one finite trajectory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportanceReturns {
    trajectory: Q,
    per_decision: Q,
}

impl ImportanceReturns {
    pub fn trajectory(&self) -> &Q {
        &self.trajectory
    }

    pub fn per_decision(&self) -> &Q {
        &self.per_decision
    }
}

/// Ordinary trajectory and per-decision importance sampling (not self-normalized).
/// Full-trajectory IS applies the complete product to every reward; per-decision IS
/// applies only the ratio product through each reward's action. For fixed-horizon
/// return expectations both require shared start law and transition/reward kernels,
/// global target-over-behavior coverage (not just coverage on sampled histories),
/// and integrability. This function checks the supplied sample, not those global assumptions.
pub fn importance_sampled_returns(
    gamma: &Q,
    rewards: &[Q],
    ratios: &[ActionRatio],
) -> Result<ImportanceReturns, RlError> {
    validate_interval(gamma, "discount")?;
    if rewards.len() != ratios.len() {
        return Err(RlError::Shape("importance ratios"));
    }
    let mut discount = Q::one();
    let mut weight = Q::one();
    let mut ordinary = Q::zero();
    let mut per_decision = Q::zero();
    for (reward, ratio) in rewards.iter().zip(ratios) {
        let discounted = &discount * reward;
        weight *= &ratio.0;
        per_decision += &weight * &discounted;
        ordinary += discounted;
        discount *= gamma;
    }
    Ok(ImportanceReturns {
        trajectory: weight * ordinary,
        per_decision,
    })
}

/// Minimizes the conditional trace of covariance of `score(A) (G-b)` over scalar `b`.
/// Provide a single state or pre-action history, its policy probabilities, action scores,
/// and the conditional target means `E[G|s,a]` (finite second moment assumed).
/// This is not a minimizer of the full-trajectory variance with cross-time covariances.
/// `None` means all supported scores vanish, so every baseline minimizes variance.
pub fn optimal_variance_baseline(
    policy: &[Q],
    scores: &[Vec<Q>],
    targets: &[Q],
) -> Result<Option<Q>, RlError> {
    if !unit_mass(policy) {
        return Err(RlError::Distribution("baseline policy"));
    }
    if scores.len() != policy.len() || targets.len() != policy.len() {
        return Err(RlError::Shape("baseline action data"));
    }
    let dimension = scores[0].len();
    if scores.iter().any(|score| score.len() != dimension) {
        return Err(RlError::Shape("score vectors"));
    }
    if (0..dimension).any(|i| {
        !policy
            .iter()
            .zip(scores)
            .map(|(p, s)| p * &s[i])
            .sum::<Q>()
            .is_zero()
    }) {
        return Err(RlError::UncenteredScore);
    }
    let mut numerator = Q::zero();
    let mut denominator = Q::zero();
    for ((probability, score), target) in policy.iter().zip(scores).zip(targets) {
        let weighted_norm = probability * score.iter().map(|x| x * x).sum::<Q>();
        numerator += &weighted_norm * target;
        denominator += weighted_norm;
    }
    Ok((!denominator.is_zero()).then(|| numerator / denominator))
}

fn validate_interval(value: &Q, label: &'static str) -> Result<(), RlError> {
    if !in_unit_interval(value) {
        return Err(RlError::Interval(label));
    }
    Ok(())
}
