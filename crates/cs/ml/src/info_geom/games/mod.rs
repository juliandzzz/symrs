//! Exact finite games, quasilinear mechanisms, and single-population dynamics.
//!
//! Inputs are rational and logarithms and exponentials remain exact symbolic
//! expressions. Raw ratios must have positive denominators; no numerical
//! tolerances or floating-point solvers are used.

mod bimatrix;
mod domain;
mod mechanism;
mod replicator;

pub use bimatrix::{BimatrixGame, NashEquilibrium};
pub use domain::GameError;
pub use mechanism::{VcgOutcome, VcgProfile, myerson_virtual_value};
pub use replicator::{EntropicMirrorDescentStep, RelativeEntropyLyapunov, ReplicatorGame};

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::Signed;
    use symrs::math::{LinearProgramError, LinearProgramLimits, LinearProgramResource};
    use symrs::{Expr, exp, ln};

    use super::*;

    #[test]
    fn matching_pennies_has_one_exact_mixed_nash_equilibrium() {
        let game =
            BimatrixGame::new(matrix([[1, -1], [-1, 1]]), matrix([[-1, 1], [1, -1]])).unwrap();
        let solutions = game
            .nash_support_witnesses(9, LinearProgramLimits::default())
            .unwrap();
        let half = vec![fraction(1, 2); 2];
        assert_eq!(solutions.len(), 1);
        assert_eq!(
            solutions[0].strategies(),
            (half.as_slice(), half.as_slice())
        );
        assert!(game.verify_nash(&half, &half));
        assert!(!game.verify_nash(&[q(1), q(0)], &[q(1), q(0)]));
    }

    #[test]
    fn degenerate_rectangular_game_returns_one_witness_per_support_pair() {
        let game = BimatrixGame::new(matrix([[0; 3]; 2]), matrix([[0; 3]; 2])).unwrap();
        let solutions = game
            .nash_support_witnesses(21, LinearProgramLimits::default())
            .unwrap();
        let mut supports: Vec<_> = solutions
            .iter()
            .map(|solution| {
                let (x, y) = solution.strategies();
                assert!(game.verify_nash(x, y));
                (support_mask(x), support_mask(y))
            })
            .collect();
        supports.sort_unstable();
        assert_eq!(
            supports,
            (1..=3)
                .flat_map(|x| (1..=7).map(move |y| (x, y)))
                .collect::<Vec<_>>()
        );
        assert!(solutions.iter().any(|solution| solution.strategies()
            == (
                &[fraction(1, 2), fraction(1, 2)],
                &[fraction(1, 3), fraction(1, 3), fraction(1, 3)],
            )));
    }

    #[test]
    fn zero_margin_does_not_count_as_a_strict_support_witness() {
        let game = BimatrixGame::new(matrix([[1, 0], [0, 0]]), matrix([[0; 2]; 2])).unwrap();
        let solutions = game
            .nash_support_witnesses(9, LinearProgramLimits::default())
            .unwrap();
        let mut supports: Vec<_> = solutions
            .iter()
            .map(|solution| {
                let (x, y) = solution.strategies();
                assert!(game.verify_nash(x, y));
                (support_mask(x), support_mask(y))
            })
            .collect();
        supports.sort_unstable();
        assert_eq!(supports, [(1, 1), (1, 2), (1, 3), (2, 2), (3, 2)]);
    }

    #[test]
    fn nash_support_budget_is_preflighted_and_solver_limits_propagate() {
        let limits = LinearProgramLimits {
            max_pivots: 0,
            ..Default::default()
        };
        let game = BimatrixGame::new(matrix([[0; 3]; 2]), matrix([[0; 3]; 2])).unwrap();
        assert_eq!(
            game.nash_support_witnesses(20, limits),
            Err(GameError::SupportPairLimit { max_pairs: 20 })
        );
        assert!(matches!(
            game.nash_support_witnesses(21, limits),
            Err(GameError::LinearProgram(
                LinearProgramError::ResourceLimit {
                    resource: LinearProgramResource::Pivots,
                    limit: 0
                }
            ))
        ));

        let wide = vec![vec![q(0)]; usize::BITS as usize + 1];
        let game = BimatrixGame::new(wide.clone(), wide).unwrap();
        assert_eq!(
            game.nash_support_witnesses(usize::MAX, limits),
            Err(GameError::SupportPairLimit {
                max_pairs: usize::MAX
            })
        );
    }

    #[test]
    fn welfare_maximizing_correlation_improves_chicken_payoffs() {
        let game = BimatrixGame::new(matrix([[6, 2], [7, 0]]), matrix([[6, 7], [2, 0]])).unwrap();
        let joint = game
            .welfare_maximizing_correlated_equilibrium(LinearProgramLimits::default())
            .unwrap();
        assert_eq!(
            joint,
            [fraction(1, 2), fraction(1, 4), fraction(1, 4), q(0)]
        );
        assert!(game.verify_correlated_equilibrium(&joint));
        let welfare: BigRational = joint
            .iter()
            .zip([12, 9, 9, 0])
            .map(|(p, sum)| p * q(sum))
            .sum();
        assert_eq!(welfare, fraction(21, 2));
        assert!(!game.verify_correlated_equilibrium(&[q(1), q(0), q(0), q(0)]));
        assert!(game.verify_correlated_equilibrium(&[q(0), q(1), q(0), q(0)]));
    }

    #[test]
    fn rectangular_correlated_game_checks_both_players_and_dense_model_budget() {
        let game = BimatrixGame::new(
            matrix([[0, 0, 0], [1, 1, 1]]),
            matrix([[0, 1, 2], [0, 1, 2]]),
        )
        .unwrap();
        let joint = game
            .welfare_maximizing_correlated_equilibrium(LinearProgramLimits::default())
            .unwrap();
        assert_eq!(joint, [q(0), q(0), q(0), q(0), q(0), q(1)]);
        assert!(game.verify_correlated_equilibrium(&joint));
        assert!(!game.verify_correlated_equilibrium(&[q(0), q(0), q(1), q(0), q(0), q(0)]));
        assert!(!game.verify_correlated_equilibrium(&[q(0), q(0), q(0), q(0), q(1), q(0)]));
        let limits = LinearProgramLimits {
            max_tableau_cells: 215,
            ..Default::default()
        };
        assert!(matches!(
            game.welfare_maximizing_correlated_equilibrium(limits),
            Err(GameError::LinearProgram(
                LinearProgramError::ResourceLimit {
                    resource: LinearProgramResource::TableauCells,
                    limit: 215
                }
            ))
        ));
    }

    #[test]
    fn one_profile_game_requires_no_obedience_slacks() {
        let game = BimatrixGame::new(matrix([[-1]]), matrix([[-2]])).unwrap();
        assert!(game.verify_nash(&[q(1)], &[q(1)]));
        assert_eq!(
            game.nash_support_witnesses(1, LinearProgramLimits::default())
                .unwrap()
                .len(),
            1
        );
        let joint = game
            .welfare_maximizing_correlated_equilibrium(LinearProgramLimits::default())
            .unwrap();
        assert_eq!(joint, [q(1)]);
        assert!(game.verify_correlated_equilibrium(&joint));
    }

    #[test]
    fn invalid_payoff_matrices_and_candidate_strategies_are_rejected() {
        let singleton = matrix([[0]]);
        assert_eq!(
            BimatrixGame::new(vec![], singleton.clone()),
            Err(GameError::InvalidMatrix)
        );
        assert_eq!(
            BimatrixGame::new(vec![vec![]], singleton.clone()),
            Err(GameError::InvalidMatrix)
        );
        assert_eq!(
            BimatrixGame::new(vec![vec![q(0)], vec![]], singleton.clone()),
            Err(GameError::InvalidMatrix)
        );
        assert_eq!(
            BimatrixGame::new(matrix([[0, 0]]), singleton.clone()),
            Err(GameError::BimatrixShapeMismatch)
        );
        assert_eq!(
            BimatrixGame::new(vec![vec![raw(1, 0)]], singleton),
            Err(GameError::InvalidRational)
        );

        let game = BimatrixGame::new(matrix([[0, 0]]), matrix([[0, 0]])).unwrap();
        for bad in [
            vec![],
            vec![q(1)],
            vec![q(-1), q(2)],
            vec![q(1), q(1)],
            vec![raw(1, 0), q(0)],
            vec![raw(-1, -1), q(0)],
        ] {
            assert!(!game.verify_nash(&[q(1)], &bad));
            assert!(!game.verify_correlated_equilibrium(&bad));
        }
        assert!(game.verify_correlated_equilibrium(&[raw(2, 4), raw(3, 6)]));
    }

    #[test]
    fn vcg_pivot_transfers_and_margins_match_direct_utility_differences() {
        let valuations = matrix([[10, 0], [0, 7]]);
        let truth = VcgProfile::new(valuations.clone()).unwrap();
        let outcome = truth.pivot();
        assert_eq!(outcome.alternative(), 0);
        assert_eq!(outcome.payments(), [q(7), q(0)]);
        assert_eq!(
            truth.unilateral_incentive_margin(0, &[q(5), q(0)]),
            Ok(q(3))
        );
        assert_eq!(
            truth.unilateral_incentive_margin(0, &[q(7), q(0)]),
            Ok(q(0))
        );
        let tie = VcgProfile::new(matrix([[-1, 0], [1, 0]])).unwrap().pivot();
        assert_eq!(tie.alternative(), 0);
        assert_eq!(tie.payments(), [q(0), q(1)]);
        for (agent, values) in valuations.iter().enumerate() {
            let truthful_utility = &values[outcome.alternative()] - &outcome.payments()[agent];
            for a in -3..=3 {
                for b in -3..=3 {
                    let mut reports = valuations.clone();
                    reports[agent] = vec![q(a), q(b)];
                    let deviation = VcgProfile::new(reports.clone()).unwrap().pivot();
                    let deviating_utility =
                        &values[deviation.alternative()] - &deviation.payments()[agent];
                    let margin = truth
                        .unilateral_incentive_margin(agent, &reports[agent])
                        .unwrap();
                    assert_eq!(margin, &truthful_utility - deviating_utility);
                    assert!(!margin.is_negative());
                }
            }
        }
    }

    #[test]
    fn mechanism_input_domains_and_pointwise_virtual_values() {
        assert_eq!(VcgProfile::new(vec![]), Err(GameError::InvalidMatrix));
        let one_agent = VcgProfile::new(matrix([[-2, -1]])).unwrap();
        assert_eq!(one_agent.pivot().payments(), [q(0)]);
        assert_eq!(
            one_agent.unilateral_incentive_margin(1, &[q(0), q(0)]),
            Err(GameError::UnknownAgent(1))
        );
        assert_eq!(
            one_agent.unilateral_incentive_margin(0, &[q(0)]),
            Err(GameError::InvalidReportLength)
        );
        assert_eq!(
            one_agent.unilateral_incentive_margin(0, &[q(0), raw(1, 0)]),
            Err(GameError::InvalidRational)
        );
        assert_eq!(
            myerson_virtual_value(&q(3), &fraction(3, 4), &fraction(1, 2)),
            Ok(fraction(5, 2))
        );
        assert_eq!(myerson_virtual_value(&q(3), &q(1), &q(2)), Ok(q(3)));
        assert_eq!(
            myerson_virtual_value(&q(-3), &q(0), &q(2)),
            Ok(fraction(-7, 2))
        );
        for cdf in [q(-1), q(2)] {
            assert_eq!(
                myerson_virtual_value(&q(3), &cdf, &q(1)),
                Err(GameError::InvalidCdf)
            );
        }
        for density in [q(0), q(-1)] {
            assert_eq!(
                myerson_virtual_value(&q(3), &q(1), &density),
                Err(GameError::NonpositiveDensity)
            );
        }
        assert_eq!(
            myerson_virtual_value(&raw(1, 0), &q(1), &q(1)),
            Err(GameError::InvalidRational)
        );
    }

    #[test]
    fn replicator_field_and_entropy_derivative_agree_with_the_exact_chain_rule() {
        let game = ReplicatorGame::new(matrix([[0, 0], [1, -1]])).unwrap();
        let reference = [fraction(1, 2), fraction(1, 2)];
        let interior = [fraction(3, 4), fraction(1, 4)];
        let boundary = [q(1), q(0)];
        let field = game.field(&interior).unwrap();
        assert_eq!(field, [fraction(-3, 32), fraction(3, 32)]);
        assert_eq!(field.iter().sum::<BigRational>(), q(0));
        assert_eq!(game.field(&boundary), Ok(vec![q(0), q(0)]));
        let lyapunov = game.relative_entropy_lyapunov(&reference).unwrap();
        let half = Expr::rational(1, 2).unwrap();
        let expected =
            half.clone() * ln(Expr::rational(2, 3).unwrap()) + half * ln(Expr::integer(2));
        assert_eq!(lyapunov.value(&interior), Ok(expected));
        assert_eq!(lyapunov.value(&reference), Ok(Expr::integer(0)));
        assert_eq!(lyapunov.value(&boundary), Err(GameError::InvalidStrategy));
        let actual = lyapunov.derivative(&interior).unwrap();
        let chain_rule = reference
            .iter()
            .zip(&interior)
            .zip(field)
            .map(|((p, x), dx)| -p * dx / x)
            .sum();
        assert_eq!(actual, fraction(-1, 8));
        assert_eq!(actual, chain_rule);
        assert_eq!(lyapunov.derivative(&reference), Ok(q(0)));
        assert_eq!(
            lyapunov.derivative(&boundary),
            Err(GameError::InvalidStrategy)
        );
    }

    #[test]
    fn entropy_lyapunov_checks_every_hypothesis() {
        assert_eq!(
            ReplicatorGame::new(matrix([[0, 0]])),
            Err(GameError::NonSquarePayoffs)
        );
        let game = ReplicatorGame::new(matrix([[-1, 0], [0, -1]])).unwrap();
        assert!(matches!(
            game.relative_entropy_lyapunov(&[q(1), q(0)]),
            Err(GameError::InvalidStrategy)
        ));
        assert_eq!(
            game.field(&[q(1), raw(1, 0)]),
            Err(GameError::InvalidStrategy)
        );
        assert!(matches!(
            game.relative_entropy_lyapunov(&[fraction(1, 4), fraction(3, 4)]),
            Err(GameError::NonStationaryReference)
        ));
        let neutral = ReplicatorGame::new(matrix([[0; 2]; 2])).unwrap();
        assert!(matches!(
            neutral.relative_entropy_lyapunov(&[fraction(1, 2), fraction(1, 2)]),
            Err(GameError::NotStrictlyDissipative)
        ));
        let indefinite =
            ReplicatorGame::new(matrix([[-8, 10, -2], [10, -8, -2], [0, 0, 0]])).unwrap();
        assert!(matches!(
            indefinite.relative_entropy_lyapunov(&[fraction(1, 3), fraction(1, 3), fraction(1, 3)]),
            Err(GameError::NotStrictlyDissipative)
        ));
        let one_action = ReplicatorGame::new(matrix([[7]])).unwrap();
        assert_eq!(
            one_action
                .relative_entropy_lyapunov(&[q(1)])
                .unwrap()
                .derivative(&[q(1)]),
            Ok(q(0))
        );
    }

    #[test]
    fn entropic_omd_returns_the_exact_update_and_kl_change_with_a_step_bound() {
        let game = ReplicatorGame::new(matrix([[-1, 0], [0, -1]])).unwrap();
        let reference = [fraction(1, 2), fraction(1, 2)];
        let x = [fraction(3, 4), fraction(1, 4)];
        let lyapunov = game.relative_entropy_lyapunov(&reference).unwrap();
        let step = lyapunov.mirror_descent_step(&x, &q(1)).unwrap();

        let weight_0 = Expr::rational(3, 4).unwrap() * exp(Expr::rational(-1, 2).unwrap());
        let weight_1 = Expr::rational(1, 4).unwrap();
        let normalizer = &weight_0 + &weight_1;
        assert_eq!(
            step.strategy(),
            [
                weight_0.div(&normalizer).unwrap(),
                weight_1.div(&normalizer).unwrap()
            ]
        );
        assert_eq!(
            step.potential_change(),
            &(Expr::rational(1, 4).unwrap() + ln(normalizer))
        );
        assert_eq!(step.potential_change_upper_bound(), &fraction(-3, 32));
        assert_eq!(
            lyapunov
                .mirror_descent_step(&x, &q(4))
                .unwrap()
                .potential_change_upper_bound(),
            &q(0)
        );
        assert_eq!(
            lyapunov
                .mirror_descent_step(&x, &q(8))
                .unwrap()
                .potential_change_upper_bound(),
            &q(1)
        );
    }

    #[test]
    fn entropic_omd_handles_stationarity_and_rejects_bad_inputs() {
        let game = ReplicatorGame::new(matrix([[-1, 0], [0, -1]])).unwrap();
        let reference = [fraction(1, 2), fraction(1, 2)];
        let lyapunov = game.relative_entropy_lyapunov(&reference).unwrap();
        let stationary = lyapunov.mirror_descent_step(&reference, &q(100)).unwrap();
        assert_eq!(
            stationary.strategy(),
            vec![Expr::rational(1, 2).unwrap(); 2]
        );
        assert_eq!(stationary.potential_change(), &Expr::integer(0));
        assert_eq!(stationary.potential_change_upper_bound(), &q(0));
        assert_eq!(
            lyapunov.mirror_descent_step(&[q(1), q(0)], &q(1)),
            Err(GameError::InvalidStrategy)
        );
        for size in [q(0), q(-1)] {
            assert_eq!(
                lyapunov.mirror_descent_step(&reference, &size),
                Err(GameError::NonpositiveStepSize)
            );
        }
        assert_eq!(
            lyapunov.mirror_descent_step(&reference, &raw(1, 0)),
            Err(GameError::InvalidRational)
        );
    }

    fn support_mask(p: &[BigRational]) -> usize {
        p.iter()
            .enumerate()
            .fold(0, |mask, (i, p)| mask | (usize::from(p.is_positive()) << i))
    }

    fn matrix<const R: usize, const C: usize>(entries: [[i64; C]; R]) -> Vec<Vec<BigRational>> {
        entries
            .into_iter()
            .map(|row| row.into_iter().map(q).collect())
            .collect()
    }

    fn q(n: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(n))
    }

    fn fraction(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn raw(n: i64, d: i64) -> BigRational {
        BigRational::new_raw(n.into(), d.into())
    }
}
