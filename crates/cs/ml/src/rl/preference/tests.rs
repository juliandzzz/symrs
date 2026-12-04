use super::*;
use symrs::{DomainCondition, substitute};

#[test]
fn bradley_terry_weights_repeated_observations_and_is_shift_invariant() {
    let comparisons = [(0, 1), (0, 1), (1, 0)];
    let observed = bradley_terry(&[0, 0, 0].map(Expr::integer), &comparisons, &rat(2, 1)).unwrap();
    let shifted = bradley_terry(&[7, 7, 7].map(Expr::integer), &comparisons, &rat(2, 1)).unwrap();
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
