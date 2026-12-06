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
mod tests {
    use super::*;
    use symrs::{DomainCondition, substitute};

    #[test]
    fn bradley_terry_weights_repeated_observations_and_is_shift_invariant() {
        let comparisons = [(0, 1), (0, 1), (1, 0)];
        let observed =
            bradley_terry(&[0, 0, 0].map(Expr::integer), &comparisons, &rat(2, 1)).unwrap();
        let shifted =
            bradley_terry(&[7, 7, 7].map(Expr::integer), &comparisons, &rat(2, 1)).unwrap();
        assert_eq!(observed, shifted);
        assert_eq!(
            observed.score_gradient,
            [exact(1, 4), exact(-1, 4), Expr::integer(0)]
        );
        assert_eq!(observed.likelihood(), exp(-3 * ln(Expr::integer(2))));
        let empty = bradley_terry(&[Expr::integer(3)], &[], &rat(2, 1)).unwrap();
        assert_eq!(empty.likelihood(), Expr::integer(1));
        assert_eq!(empty.score_gradient, [Expr::integer(0)]);
    }

    #[test]
    fn bradley_terry_and_dpo_have_opposite_gradients_at_matched_scales() {
        let score = Expr::symbol("score");
        let zero = Expr::integer(0);
        let fit = bradley_terry(&[score.clone(), zero.clone()], &[(0, 1)], &rat(2, 1)).unwrap();
        let preference = dpo_loss(&score, &zero, &rat(1, 2)).unwrap();
        assert_eq!(preference.loss, -&fit.log_likelihood);
        assert_eq!(
            preference.gradient,
            [-&fit.score_gradient[0], -&fit.score_gradient[1]]
        );

        let at = (score, Expr::integer(1));
        let win_normalizer = ln(1 + exp(exact(-1, 2)));
        let loss_normalizer = ln(1 + exp(exact(1, 2)));
        assert_eq!(at_point(&fit.likelihood(), &at), exp(-&win_normalizer));
        assert_eq!(at_point(&preference.loss, &at), win_normalizer);
        assert_eq!(
            at_point(&preference.gradient[0], &at),
            exact(-1, 2) * exp(-loss_normalizer),
        );
    }

    #[test]
    fn gibbs_policy_respects_zero_reference_and_scales_reward_differences() {
        let reference = [rat(1, 4), rat(3, 4), rat(0, 1)];
        let problem =
            FiniteRewardProblem::new(&[rat(2, 1), rat(0, 1), rat(50, 1)], &reference, &rat(2, 1))
                .unwrap();
        let shifted = FiniteRewardProblem::new(
            &[rat(-3, 1), rat(-5, 1), rat(99, 1)],
            &reference,
            &rat(2, 1),
        )
        .unwrap();
        let policy = problem.kl_optimum();
        assert_eq!(policy, shifted.kl_optimum());
        let log_partition = ln(exact(1, 4) + exact(3, 4) * exp(Expr::integer(-1)));
        assert_eq!(
            policy,
            [
                exact(1, 4) * exp(-&log_partition),
                exact(3, 4) * exp(-1 - log_partition),
                Expr::integer(0),
            ],
        );
    }

    #[test]
    fn constant_reward_on_support_returns_the_reference_for_both_divergences() {
        let reference = [rat(2, 3), rat(1, 3), rat(0, 1)];
        let reward = [rat(-5, 1), rat(-5, 1), rat(10, 1)];
        let problem = FiniteRewardProblem::new(&reward, &reference, &rat(4, 3)).unwrap();
        assert_eq!(
            problem.kl_optimum(),
            [exact(2, 3), exact(1, 3), exact(0, 1)]
        );
        assert_eq!(
            problem.pearson_optimum(),
            PearsonOptimum {
                policy: reference.to_vec(),
                multiplier: rat(-5, 1)
            }
        );
    }

    #[test]
    fn pearson_kkt_holds_for_interior_clipped_and_threshold_ties() {
        let beta = rat(1, 1);
        for (reward, reference, expected) in [
            (
                vec![rat(1, 1), rat(0, 1)],
                vec![rat(1, 2), rat(1, 2)],
                vec![rat(5, 8), rat(3, 8)],
            ),
            (
                vec![rat(-3, 1), rat(100, 1), rat(0, 1), rat(2, 1)],
                vec![rat(1, 4), rat(0, 1), rat(1, 4), rat(1, 2)],
                vec![rat(0, 1), rat(0, 1), rat(1, 6), rat(5, 6)],
            ),
            (
                vec![rat(0, 1), rat(4, 1)],
                vec![rat(1, 2), rat(1, 2)],
                vec![rat(0, 1), rat(1, 1)],
            ),
            (
                vec![rat(100, 1), rat(-4, 1)],
                vec![rat(0, 1), rat(1, 1)],
                vec![rat(0, 1), rat(1, 1)],
            ),
        ] {
            let optimum = FiniteRewardProblem::new(&reward, &reference, &beta)
                .unwrap()
                .pearson_optimum();
            assert_eq!(optimum.policy, expected);
            assert_eq!(
                optimum.policy.iter().sum::<BigRational>(),
                BigRational::one()
            );
            for ((p, q), r) in optimum.policy.iter().zip(&reference).zip(&reward) {
                assert!(!p.is_negative());
                if q.is_zero() {
                    assert!(p.is_zero());
                } else {
                    let slope = r - (&beta + &beta) * (p / q - BigRational::one());
                    assert!(slope <= optimum.multiplier);
                    if p.is_positive() {
                        assert_eq!(slope, optimum.multiplier);
                    }
                }
            }
        }
    }

    #[test]
    fn ipo_has_a_finite_margin_and_not_a_logistic_loss() {
        let beta = rat(2, 1);
        let optimum = ipo_loss(&exact(1, 4), &Expr::integer(0), &beta).unwrap();
        assert_eq!(optimum.loss, Expr::integer(0));
        assert_eq!(optimum.gradient, std::array::from_fn(|_| Expr::integer(0)));
        let over_target = ipo_loss(&exact(3, 4), &Expr::integer(0), &beta).unwrap();
        assert_eq!(over_target.loss, exact(1, 4));
        assert_eq!(over_target.gradient, [Expr::integer(1), Expr::integer(-1)]);
    }

    #[test]
    fn kto_labels_reverse_the_frozen_baseline_gradient() {
        let x = Expr::symbol("x");
        let baseline = rat(1, 3);
        let beta = rat(3, 1);
        let weight = rat(2, 1);
        let desired = kto_loss(&x, &baseline, KtoLabel::Desirable, &beta, &weight).unwrap();
        let undesired = kto_loss(&x, &baseline, KtoLabel::Undesirable, &beta, &weight).unwrap();
        let at = (x, exact(2, 3));
        let desirable_probability = exp(-ln(1 + exp(Expr::integer(1))));
        let undesirable_probability = exp(-ln(1 + exp(Expr::integer(-1))));
        let expected_gradient = -6 * &desirable_probability * &undesirable_probability;
        assert_eq!(at_point(&desired.loss, &at), 2 * desirable_probability);
        assert_eq!(at_point(&undesired.loss, &at), 2 * undesirable_probability);
        assert_eq!(at_point(&desired.gradient, &at), expected_gradient);
        assert_eq!(at_point(&undesired.gradient, &at), -expected_gradient);
        let at_baseline =
            kto_loss(&exact(1, 3), &baseline, KtoLabel::Desirable, &beta, &weight).unwrap();
        assert_eq!(at_baseline.loss, Expr::integer(1));
        assert_eq!(at_baseline.gradient, exact(-3, 2));
    }

    #[test]
    fn objective_keeps_input_guards_even_at_exact_zero_logit() {
        let condition = DomainCondition::NonZero(Expr::symbol("hidden_pole"));
        let guarded_zero = Expr::integer(0).with_domain_condition(condition.clone());
        let dpo = dpo_loss(&guarded_zero, &Expr::integer(0), &rat(1, 1)).unwrap();
        assert_eq!(
            dpo.loss.domain_conditions(),
            std::slice::from_ref(&condition)
        );
        assert_eq!(dpo.gradient[0].domain_conditions(), &[condition]);
        assert_eq!(dpo.gradient[0].as_rational(), Some(&rat(-1, 2)));
    }

    #[test]
    fn grpo_clips_in_the_advantages_direction_and_weights_each_response_equally() {
        let positive_tokens = [token(rat(3, 2)), token(rat(1, 2)), token(rat(6, 5))];
        let negative_tokens = [token(rat(1, 2)), token(rat(3, 2))];
        let positive_reward = rat(1, 1);
        let negative_reward = rat(-1, 1);
        let group = [
            GrpoSample {
                reward: &positive_reward,
                tokens: &positive_tokens,
            },
            GrpoSample {
                reward: &negative_reward,
                tokens: &negative_tokens,
            },
        ];
        let result = grpo_loss(&group, &rat(1, 5), &rat(0, 1)).unwrap();
        assert_eq!(result.loss, exact(11, 120));
        assert_eq!(
            result.gradient,
            [
                vec![exact(0, 1), exact(-1, 12), exact(-1, 5)],
                vec![exact(0, 1), exact(3, 8)]
            ]
        );

        let at_lower_kink = [token(rat(4, 5))];
        let tied = [
            group[0],
            GrpoSample {
                reward: &negative_reward,
                tokens: &at_lower_kink,
            },
        ];
        let result = grpo_loss(&tied, &rat(1, 5), &rat(0, 1)).unwrap();
        assert_eq!(result.gradient[1], [exact(2, 5)]);
    }

    #[test]
    fn grpo_constant_rewards_leave_only_the_kl_estimator() {
        let token_with_kl = [GrpoToken {
            policy_over_old: rat(5, 1),
            reference_over_policy: rat(2, 1),
        }];
        let token_without_kl = [token(rat(1, 1))];
        let reward = rat(-7, 1);
        let group = [
            GrpoSample {
                reward: &reward,
                tokens: &token_with_kl,
            },
            GrpoSample {
                reward: &reward,
                tokens: &token_without_kl,
            },
        ];
        let result = grpo_loss(&group, &rat(0, 1), &rat(3, 1)).unwrap();
        assert_eq!(
            result.loss,
            exact(3, 2) - exact(3, 2) * ln(Expr::integer(2))
        );
        assert_eq!(result.gradient, [vec![exact(-3, 2)], vec![exact(0, 1)]]);
    }

    #[test]
    fn grpo_uses_the_population_standard_deviation_even_when_irrational() {
        let tokens = [token(rat(1, 1))];
        let rewards = [rat(0, 1), rat(0, 1), rat(3, 1)];
        let samples = rewards.each_ref().map(|reward| GrpoSample {
            reward,
            tokens: &tokens,
        });
        let result = grpo_loss(&samples, &rat(1, 2), &rat(0, 1)).unwrap();
        let inverse_std = sqrt(exact(1, 2));
        assert_eq!(result.loss, Expr::integer(0));
        assert_eq!(result.gradient[0], [exact(1, 3) * &inverse_std]);
        assert_eq!(result.gradient[0], result.gradient[1]);
        assert_eq!(result.gradient[2], [exact(-2, 3) * inverse_std]);
    }

    #[test]
    fn distribution_validation_rejects_bad_shapes_mass_signs_and_raw_values() {
        let one = rat(1, 1);
        let raw = BigRational::new_raw(1.into(), 0.into());
        let reward = [rat(0, 1), rat(0, 1)];
        for (reference, expected) in [
            (vec![], PreferenceError::RewardShape),
            (
                vec![rat(1, 4), rat(1, 2)],
                PreferenceError::ReferenceDistribution,
            ),
            (
                vec![rat(2, 1), rat(-1, 1)],
                PreferenceError::ReferenceDistribution,
            ),
            (
                vec![raw.clone(), rat(1, 1)],
                PreferenceError::InvalidRational("reference probability"),
            ),
        ] {
            assert_eq!(
                FiniteRewardProblem::new(&reward, &reference, &one).unwrap_err(),
                expected
            );
        }
        let reference = [BigRational::new_raw((-2).into(), (-4).into()), rat(1, 2)];
        let result = FiniteRewardProblem::new(&reward, &reference, &one)
            .unwrap()
            .pearson_optimum();
        assert_eq!(result.policy, [rat(1, 2), rat(1, 2)]);
        assert_eq!(
            FiniteRewardProblem::new(&[raw], std::slice::from_ref(&one), &one).unwrap_err(),
            PreferenceError::InvalidRational("reward")
        );
        assert_eq!(
            FiniteRewardProblem::new(&[], &[], &one).unwrap_err(),
            PreferenceError::ReferenceDistribution
        );
    }

    #[test]
    fn preference_losses_reject_invalid_temperature_and_domains() {
        let one = rat(1, 1);
        let zero = rat(0, 1);
        let score = Expr::integer(0);
        let scores = [score.clone(), score.clone()];
        let malformed = BigRational::new_raw(1.into(), 0.into());
        assert_eq!(
            bradley_terry(&scores, &[], &zero),
            Err(PreferenceError::NonPositive("temperature"))
        );
        for (winner, loser) in [(0, 0), (0, 2), (2, 0)] {
            assert_eq!(
                bradley_terry(&scores, &[(winner, loser)], &one),
                Err(PreferenceError::Comparison {
                    row: 0,
                    winner,
                    loser
                })
            );
        }
        assert_eq!(
            dpo_loss(&score, &score, &malformed),
            Err(PreferenceError::InvalidRational("beta"))
        );
        assert_eq!(
            ipo_loss(&score, &score, &zero),
            Err(PreferenceError::NonPositive("beta"))
        );
        assert_eq!(
            kto_loss(&score, &rat(-1, 1), KtoLabel::Desirable, &one, &one),
            Err(PreferenceError::Negative("KL baseline"))
        );
        assert_eq!(
            kto_loss(&score, &zero, KtoLabel::Undesirable, &one, &rat(-1, 1)),
            Err(PreferenceError::Negative("weight"))
        );
    }

    #[test]
    fn grpo_rejects_undefined_averages_and_log_ratio_domains() {
        let one = rat(1, 1);
        let zero = rat(0, 1);
        let malformed = BigRational::new_raw(1.into(), 0.into());
        assert_eq!(
            grpo_loss(&[], &zero, &one),
            Err(PreferenceError::EmptyGroup)
        );
        let empty = [GrpoSample {
            reward: &one,
            tokens: &[],
        }];
        assert_eq!(
            grpo_loss(&empty, &zero, &one),
            Err(PreferenceError::EmptyResponse(0))
        );
        let valid_token = [token(one.clone())];
        let valid_sample = [GrpoSample {
            reward: &one,
            tokens: &valid_token,
        }];
        assert_eq!(
            grpo_loss(&valid_sample, &one, &one),
            Err(PreferenceError::ClippingRadius)
        );
        assert_eq!(
            grpo_loss(&valid_sample, &zero, &rat(-1, 1)),
            Err(PreferenceError::Negative("KL weight"))
        );
        let zero_ratio = [token(zero.clone())];
        assert_eq!(
            grpo_loss(
                &[GrpoSample {
                    reward: &one,
                    tokens: &zero_ratio
                }],
                &zero,
                &one
            ),
            Err(PreferenceError::NonPositive("policy/old ratio"))
        );
        let bad_reference = [GrpoToken {
            policy_over_old: one.clone(),
            reference_over_policy: malformed,
        }];
        assert_eq!(
            grpo_loss(
                &[GrpoSample {
                    reward: &one,
                    tokens: &bad_reference
                }],
                &zero,
                &one
            ),
            Err(PreferenceError::InvalidRational("reference/policy ratio"))
        );
    }

    fn rat(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn exact(numerator: i64, denominator: i64) -> Expr {
        Expr::from_normalized_rational(rat(numerator, denominator))
    }

    fn at_point(expression: &Expr, binding: &(Expr, Expr)) -> Expr {
        substitute(expression, &[binding.clone()].into()).unwrap()
    }

    fn token(policy_over_old: BigRational) -> GrpoToken {
        GrpoToken {
            policy_over_old,
            reference_over_policy: BigRational::one(),
        }
    }
}
