//! Exact finite preference models and policy objectives.
//!
//! [`FiniteRewardProblem`] solves distribution-level reward maximization over a
//! finite reference support. Bradley–Terry fits preference scores; DPO, IPO,
//! KTO and GRPO are empirical objectives, not finite policy solvers. Symbolic
//! scores and log ratios are interpreted at finite real values and retain any
//! domain conditions on the input expressions. Logarithms are natural.
//! The certified evaluator may leave a transcendental logarithm argument’s
//! positivity undecided even when it follows analytically from these formulas.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{Expr, exp, ln, sqrt};
use thiserror::Error;

/// Invalid input to a preference calculation.
#[derive(Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreferenceError {
    #[error("{0} is not a finite rational")]
    InvalidRational(&'static str),
    #[error("{0} must be positive")]
    NonPositive(&'static str),
    #[error("{0} must be nonnegative")]
    Negative(&'static str),
    #[error("the reference distribution must be nonnegative with unit mass")]
    ReferenceDistribution,
    #[error("reward and reference lengths must match")]
    RewardShape,
    #[error("comparison {row} has invalid winner/loser indices ({winner}, {loser})")]
    Comparison {
        row: usize,
        winner: usize,
        loser: usize,
    },
    #[error("GRPO clipping radius must be in [0, 1)")]
    ClippingRadius,
    #[error("GRPO requires a nonempty group")]
    EmptyGroup,
    #[error("GRPO sample {0} has no tokens")]
    EmptyResponse(usize),
}

/// Bradley–Terry likelihood in log space and its score gradient.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScoreLikelihood {
    /// Sum of the observed log win probabilities.
    pub log_likelihood: Expr,
    /// Partial derivatives of the log likelihood in input score order.
    pub score_gradient: Vec<Expr>,
}

/// An empirical loss and its partial derivatives in the objective's input coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LossAndGradient<G> {
    pub loss: Expr,
    pub gradient: G,
}

/// Finite maximization of `p · reward - beta * D(p || reference)`.
///
/// Policies are restricted to the support of the reference; the directed KL
/// and Pearson chi-square divergences are infinite for mass outside it.
///
/// For a convex generator `f`, differentiable on `(0, ∞)`, the separable
/// divergence on this fixed support is `sum q_i f(p_i/q_i)`. The KKT condition
/// uses one multiplier `nu`: `r_i - beta f'(p_i/q_i) = nu` for `p_i > 0`,
/// and `r_i - beta f'(0+) <= nu` for `p_i = 0` when the right derivative is
/// finite. For KL (`f(t) = t log t`) it tends to negative infinity, forcing
/// positive mass on every supported action. For Pearson (`f(t) = (t-1)^2`)
/// it is finite, allowing a clipped support.
#[derive(Debug, Clone)]
pub struct FiniteRewardProblem {
    reward: Vec<BigRational>,
    reference: Vec<BigRational>,
    beta: BigRational,
}

/// Exact Pearson policy and its simplex KKT multiplier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PearsonOptimum {
    /// Policy in the input order, including zeros on excluded actions.
    pub policy: Vec<BigRational>,
    /// On `q_i > 0`, `r_i - 2*beta*(p_i/q_i - 1)` equals this value
    /// or is at most this value if `p_i = 0`.
    pub multiplier: BigRational,
}

/// Binary feedback on one KTO sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KtoLabel {
    Desirable,
    Undesirable,
}

/// One completion's fixed reward and token ratios for a GRPO group.
#[derive(Debug, Clone, Copy)]
pub struct GrpoSample<'a> {
    pub reward: &'a BigRational,
    pub tokens: &'a [GrpoToken],
}

/// Ratios at the point where a token's GRPO loss and gradient are evaluated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrpoToken {
    pub policy_over_old: BigRational,
    pub reference_over_policy: BigRational,
}

impl ScoreLikelihood {
    /// Product of the observed win probabilities.
    #[must_use]
    pub fn likelihood(&self) -> Expr {
        exponential(&self.log_likelihood)
    }
}

/// Bradley–Terry likelihood for independent `(winner, loser)` comparisons.
///
/// A win has probability `sigmoid((score[winner] - score[loser])/temperature)`.
/// Repeated comparisons are counted with multiplicity; an empty set has unit
/// likelihood and zero gradient.
///
/// # Errors
/// Returns an error for an invalid temperature or an out-of-range or self comparison.
pub fn bradley_terry(
    scores: &[Expr],
    comparisons: &[(usize, usize)],
    temperature: &BigRational,
) -> Result<ScoreLikelihood, PreferenceError> {
    let scale = Expr::from_normalized_rational(positive(temperature, "temperature")?.recip());
    let mut terms = Vec::with_capacity(comparisons.len());
    let mut contributions = vec![Vec::new(); scores.len()];
    for (row, &(winner, loser)) in comparisons.iter().enumerate() {
        if winner >= scores.len() || loser >= scores.len() || winner == loser {
            return Err(PreferenceError::Comparison { row, winner, loser });
        }
        let logit = &scale * (&scores[winner] - &scores[loser]);
        terms.push(log_sigmoid(&logit));
        let gradient = &scale * sigmoid(&(-logit));
        contributions[loser].push(-&gradient);
        contributions[winner].push(gradient);
    }
    Ok(ScoreLikelihood {
        log_likelihood: Expr::add(terms),
        score_gradient: contributions.into_iter().map(Expr::add).collect(),
    })
}

impl FiniteRewardProblem {
    /// Checks and stores the reward vector, reference policy and regularization strength.
    ///
    /// # Errors
    /// Rejects unequal lengths, non-finite rationals, a reference that is not a
    /// probability distribution, or nonpositive `beta`.
    pub fn new(
        reward: &[BigRational],
        reference: &[BigRational],
        beta: &BigRational,
    ) -> Result<Self, PreferenceError> {
        if reward.len() != reference.len() {
            return Err(PreferenceError::RewardShape);
        }
        let reference = reference
            .iter()
            .map(|probability| checked_rational(probability, "reference probability"))
            .collect::<Result<Vec<_>, _>>()?;
        if reference.iter().any(Signed::is_negative)
            || !reference.iter().sum::<BigRational>().is_one()
        {
            return Err(PreferenceError::ReferenceDistribution);
        }
        let reward = reward
            .iter()
            .map(|reward| checked_rational(reward, "reward"))
            .collect::<Result<Vec<_>, _>>()?;
        let beta = positive(beta, "beta")?;
        Ok(Self {
            reward,
            reference,
            beta,
        })
    }

    /// Unique directed-KL optimum in input order: `q_i exp(r_i/beta) / Z`.
    ///
    /// The difference from the optimal objective is `beta * KL(p || p*)`.
    /// The expression uses centered log normalization over the reference support.
    #[must_use]
    pub fn kl_optimum(&self) -> Vec<Expr> {
        let max_reward = self
            .support()
            .map(|(reward, _)| reward)
            .max()
            .expect("a unit-mass reference has nonempty support");
        let center = |reward: &BigRational| {
            Expr::from_normalized_rational((reward - max_reward) / &self.beta)
        };
        let partition = Expr::add(self.support().map(|(reward, q)| {
            Expr::from_normalized_rational(q.clone()) * exponential(&center(reward))
        }));
        let log_partition = if partition.as_rational().is_some_and(One::is_one) {
            Expr::integer(0)
        } else {
            ln(&partition)
        };
        self.reward
            .iter()
            .zip(&self.reference)
            .map(|(reward, q)| {
                if q.is_zero() {
                    Expr::integer(0)
                } else {
                    Expr::from_normalized_rational(q.clone())
                        * exponential(&(center(reward) - &log_partition))
                }
            })
            .collect()
    }

    /// Unique optimum for Pearson chi-square, `D(p || q) = sum (p_i-q_i)^2/q_i`
    /// over `q_i > 0`.
    ///
    /// The nonnegative KKT solution is `p_i = q_i max(r_i - cutoff, 0)/(2 beta)`.
    /// Sorting rewards identifies the positive prefix; unit mass fixes the cutoff.
    /// Strict concavity on the reference support makes this certificate sufficient.
    #[must_use]
    pub fn pearson_optimum(&self) -> PearsonOptimum {
        let slope = &self.beta + &self.beta;
        let mut support = self.support().collect::<Vec<_>>();
        support.sort_unstable_by(|(left, _), (right, _)| right.cmp(left));
        let (&(first_reward, first_q), rest) = support
            .split_first()
            .expect("a unit-mass reference has nonempty support");
        let mut mass = first_q.clone();
        let mut weighted_reward = first_q * first_reward;
        let mut cutoff = (&weighted_reward - &slope) / &mass;
        for &(reward, q) in rest {
            if reward <= &cutoff {
                break;
            }
            mass += q;
            weighted_reward += q * reward;
            cutoff = (&weighted_reward - &slope) / &mass;
        }
        let policy = self
            .reward
            .iter()
            .zip(&self.reference)
            .map(|(reward, q)| {
                if q.is_zero() || reward <= &cutoff {
                    BigRational::zero()
                } else {
                    q * (reward - &cutoff) / &slope
                }
            })
            .collect();
        PearsonOptimum {
            policy,
            multiplier: cutoff + slope,
        }
    }

    fn support(&self) -> impl Iterator<Item = (&BigRational, &BigRational)> {
        self.reward
            .iter()
            .zip(&self.reference)
            .filter(|(_, q)| q.is_positive())
    }
}

/// DPO loss for one pair: `-log sigmoid(beta * (chosen - rejected))`.
///
/// Inputs are `log(pi/pi_ref)` for the two completions. The gradient is in
/// `[chosen, rejected]` log-ratio order, with the reference and `beta` fixed.
///
/// # Errors
/// Returns an error if `beta` is not a positive finite rational.
pub fn dpo_loss(
    chosen: &Expr,
    rejected: &Expr,
    beta: &BigRational,
) -> Result<LossAndGradient<[Expr; 2]>, PreferenceError> {
    let beta = Expr::from_normalized_rational(positive(beta, "beta")?);
    let logit = &beta * (chosen - rejected);
    let loss = -log_sigmoid(&logit);
    let gradient = -beta * sigmoid(&(-logit));
    Ok(LossAndGradient {
        loss,
        gradient: [gradient.clone(), -gradient],
    })
}

/// IPO loss for one pair: `(chosen - rejected - 1/(2 beta))^2`.
///
/// Inputs are `log(pi/pi_ref)` for the two completions. The gradient is in
/// `[chosen, rejected]` log-ratio order, with the reference and `beta` fixed.
///
/// # Errors
/// Returns an error if `beta` is not a positive finite rational.
pub fn ipo_loss(
    chosen: &Expr,
    rejected: &Expr,
    beta: &BigRational,
) -> Result<LossAndGradient<[Expr; 2]>, PreferenceError> {
    let beta = positive(beta, "beta")?;
    let target = Expr::from_normalized_rational((&beta + &beta).recip());
    let residual = chosen - rejected - target;
    let gradient = 2 * &residual;
    Ok(LossAndGradient {
        loss: &residual * &residual,
        gradient: [gradient.clone(), -gradient],
    })
}

/// KTO loss for one labeled completion: `weight * sigmoid(-s * beta * (log_ratio - kl_baseline))`.
///
/// `s` is +1 for desirable feedback and -1 for undesirable feedback. Supply the
/// frozen nonnegative KL baseline in unscaled log-ratio units. `weight` is the
/// selected label's weight. The gradient is only with respect to `log(pi/pi_ref)`.
///
/// # Errors
/// Rejects invalid rationals, nonpositive `beta`, or negative `weight` or baseline.
pub fn kto_loss(
    log_ratio: &Expr,
    kl_baseline: &BigRational,
    label: KtoLabel,
    beta: &BigRational,
    weight: &BigRational,
) -> Result<LossAndGradient<Expr>, PreferenceError> {
    let beta = positive(beta, "beta")?;
    let scale = Expr::from_normalized_rational(match label {
        KtoLabel::Desirable => -beta,
        KtoLabel::Undesirable => beta,
    });
    let weight = Expr::from_normalized_rational(nonnegative(weight, "weight")?);
    let baseline = Expr::from_normalized_rational(nonnegative(kl_baseline, "KL baseline")?);
    let logit = &scale * (log_ratio - baseline);
    let loss = weight * sigmoid(&logit);
    let gradient = &loss * scale * sigmoid(&(-logit));
    Ok(LossAndGradient { loss, gradient })
}

/// Token-average GRPO loss for responses to one prompt.
///
/// Rewards are centered and divided by their population standard deviation;
/// a constant-reward group has zero advantages. Each token contributes
/// `-min(r A, clip(r, 1-epsilon, 1+epsilon) A) + kl_weight * (k - 1 - log k)`,
/// with `r = pi/pi_old` and `k = pi_ref/pi`. Average tokens within each response
/// and then responses uniformly. The gradient, in the same nested order, is
/// with respect to current token `log(pi)`, with old/reference policies and
/// advantages fixed. At a clipping kink the unclipped one-sided derivative is returned.
///
/// # Errors
/// Rejects empty groups or responses, non-finite rationals, nonpositive ratios,
/// negative KL weight, or a clipping radius outside `[0, 1)`.
pub fn grpo_loss(
    group: &[GrpoSample<'_>],
    epsilon: &BigRational,
    kl_weight: &BigRational,
) -> Result<LossAndGradient<Vec<Vec<Expr>>>, PreferenceError> {
    if group.is_empty() {
        return Err(PreferenceError::EmptyGroup);
    }
    let epsilon = checked_rational(epsilon, "GRPO clipping radius")?;
    if epsilon.is_negative() || epsilon >= BigRational::one() {
        return Err(PreferenceError::ClippingRadius);
    }
    let kl_weight = nonnegative(kl_weight, "KL weight")?;
    let lower = BigRational::one() - &epsilon;
    let upper = BigRational::one() + epsilon;
    let count = BigRational::from_integer(group.len().into());
    let (deviations, inverse_std) = group_reward_scale(group, &count)?;
    let mut terms = Vec::new();
    let mut gradient = Vec::with_capacity(group.len());
    for (index, (sample, deviation)) in group.iter().zip(deviations).enumerate() {
        if sample.tokens.is_empty() {
            return Err(PreferenceError::EmptyResponse(index));
        }
        let size = BigRational::from_integer(sample.tokens.len().into());
        let weight = (&count * size).recip();
        let weighted_advantage =
            Expr::from_normalized_rational(&weight * &deviation) * &inverse_std;
        let weighted_kl = &weight * &kl_weight;
        let mut response_gradient = Vec::with_capacity(sample.tokens.len());
        for token in sample.tokens {
            let ratio = positive(&token.policy_over_old, "policy/old ratio")?;
            let reference = positive(&token.reference_over_policy, "reference/policy ratio")?;
            let clipping = if deviation.is_positive() && ratio > upper {
                Some(&upper)
            } else if deviation.is_negative() && ratio < lower {
                Some(&lower)
            } else {
                None
            };
            let surrogate = -&weighted_advantage
                * Expr::from_normalized_rational(clipping.unwrap_or(&ratio).clone());
            let (penalty, penalty_gradient) = grpo_kl(reference, &weighted_kl);
            response_gradient.push(if clipping.is_some() {
                penalty_gradient
            } else {
                &surrogate + penalty_gradient
            });
            terms.push(surrogate + penalty);
        }
        gradient.push(response_gradient);
    }
    Ok(LossAndGradient {
        loss: Expr::add(terms),
        gradient,
    })
}

fn log_sigmoid(value: &Expr) -> Expr {
    -ln(1 + exponential(&(-value)))
}

fn sigmoid(value: &Expr) -> Expr {
    if value.is_zero() {
        Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()))
            .with_conditions(value.domain_conditions().iter().cloned())
    } else {
        exp(log_sigmoid(value))
    }
}

fn exponential(value: &Expr) -> Expr {
    if value.is_zero() {
        Expr::integer(1).with_conditions(value.domain_conditions().iter().cloned())
    } else {
        exp(value)
    }
}

fn group_reward_scale(
    group: &[GrpoSample<'_>],
    count: &BigRational,
) -> Result<(Vec<BigRational>, Expr), PreferenceError> {
    let mut deviations = group
        .iter()
        .map(|sample| checked_rational(sample.reward, "GRPO reward"))
        .collect::<Result<Vec<_>, _>>()?;
    let mean = deviations.iter().sum::<BigRational>() / count;
    for deviation in &mut deviations {
        *deviation -= &mean;
    }
    let variance = deviations
        .iter()
        .map(|delta| delta * delta)
        .sum::<BigRational>()
        / count;
    let inverse_std = if variance.is_zero() || variance.is_one() {
        Expr::integer(1)
    } else {
        sqrt(Expr::from_normalized_rational(variance.recip()))
    };
    Ok((deviations, inverse_std))
}

fn grpo_kl(reference: BigRational, weight: &BigRational) -> (Expr, Expr) {
    if reference.is_one() || weight.is_zero() {
        return (Expr::integer(0), Expr::integer(0));
    }
    let gradient = Expr::from_normalized_rational(weight * (BigRational::one() - &reference));
    let penalty = -&gradient
        - Expr::from_normalized_rational(weight.clone())
            * ln(Expr::from_normalized_rational(reference));
    (penalty, gradient)
}

fn positive(value: &BigRational, name: &'static str) -> Result<BigRational, PreferenceError> {
    let value = checked_rational(value, name)?;
    if value.is_positive() {
        Ok(value)
    } else {
        Err(PreferenceError::NonPositive(name))
    }
}

fn nonnegative(value: &BigRational, name: &'static str) -> Result<BigRational, PreferenceError> {
    let value = checked_rational(value, name)?;
    if value.is_negative() {
        Err(PreferenceError::Negative(name))
    } else {
        Ok(value)
    }
}

fn checked_rational(
    value: &BigRational,
    name: &'static str,
) -> Result<BigRational, PreferenceError> {
    if value.denom().is_zero() {
        return Err(PreferenceError::InvalidRational(name));
    }
    Ok(value.reduced())
}

#[cfg(test)]
mod tests;
