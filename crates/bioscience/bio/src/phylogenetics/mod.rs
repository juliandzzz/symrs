//! Reversible nucleotide chains, Fourier-coordinate quartet geometry and tree likelihoods.

mod fourier;
mod pruning;
mod quartet;
mod spectrum;
mod substitution;
pub use fourier::{FourierError, GroupModel};
pub use pruning::LikelihoodTree;
pub use quartet::{InvariantError, QuartetSplit, identifiable_cfn_split};
pub use substitution::{DnaModel, ReversibleDna, SubstitutionError};

/// Entries are in A, C, G, T order; rows index the state before a transition.
pub type DnaMatrix = [[symrs::Expr; 4]; 4];

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational;
    use std::array::from_fn;
    use symrs::{Expr, ExprExt, Symbol, exp, int, rat, sym};
    use symrs_algebra::{GroebnerLimits, Polynomial};

    fn assert_algebraic(actual: &Expr, expected: &Expr) {
        assert!(
            (actual - expected)
                .without_conditions()
                .expand()
                .unwrap()
                .is_zero(),
            "{actual} != {expected}"
        );
    }

    #[test]
    fn gtr_transition_evaluates_at_binary64_through_rational_discriminant_guards() {
        let model = DnaModel::Gtr {
            weights: from_fn(|_| int(1)),
            exchangeabilities: [1, 2, 3, 4, 5, 6].map(int),
        }
        .build()
        .unwrap();
        let probabilities = model.transition(&int(1)).unwrap();
        let evaluate = |value: &Expr| {
            symrs::math::numeric::eval::evaluate_real_binary64(
                value,
                &std::collections::BTreeMap::new(),
            )
            .unwrap()
        };
        assert!((evaluate(&probabilities[0][0]) - 0.35615248857037076).abs() < 1e-15);
        for row in &probabilities {
            let total: f64 = row.iter().map(evaluate).sum();
            assert!((total - 1.0).abs() < 1e-12, "row sum {total}");
        }
        let repeated = DnaModel::Gtr {
            weights: from_fn(|_| int(1)),
            exchangeabilities: [8, 4, 4, 4, 4, 4].map(int),
        }
        .build()
        .unwrap()
        .transition(&int(1))
        .unwrap();
        for row in &repeated {
            let total: f64 = row.iter().map(evaluate).sum();
            assert!((total - 1.0).abs() < 1e-12, "repeated row sum {total}");
        }
    }

    #[test]
    fn stationary_clock_and_current_use_off_diagonal_jump_rates() {
        let jc = DnaModel::Jc69 { rate: int(2) }.build().unwrap();
        assert_eq!(jc.expected_substitutions(&sym("t")), 6 * sym("t"));
        assert_eq!(jc.generator()[1], [int(2), int(-6), int(2), int(2)]);
        let f = DnaModel::Gtr {
            weights: [1, 2, 3, 4].map(int),
            exchangeabilities: [1, 2, 3, 4, 5, 6].map(int),
        }
        .build()
        .unwrap();
        assert_eq!(f.stationary()[2], rat(3, 10).unwrap());
        assert!(
            f.balance_residuals()
                .into_iter()
                .flatten()
                .all(|current| current.is_zero())
        );
        let q = f.generator();
        assert!(q.iter().all(|row| Expr::add(row.iter().cloned()).is_zero()));
        for (j, _) in f.stationary().iter().enumerate() {
            assert!(Expr::add((0..4).map(|i| &f.stationary()[i] * &q[i][j])).is_zero());
        }
    }

    #[test]
    fn unequal_frequencies_and_two_transition_rates_differentiate_to_generator() {
        let model = DnaModel::Tn93 {
            weights: [2, 1, 3, 4].map(int),
            purine: int(2),
            pyrimidine: int(7),
            transversion: int(3),
        }
        .build()
        .unwrap();
        let t = sym("t");
        let p = model.transition(&t).unwrap();
        let q = model.generator();
        for i in 0..4 {
            for j in 0..4 {
                let at_zero = |x: &Expr| x.subs([(&t, 0)]).unwrap().simplify().unwrap();
                assert_eq!(at_zero(&p[i][j]), int(i64::from(i == j)));
                assert_eq!(at_zero(&p[i][j].diff("t").unwrap()), q[i][j]);
            }
        }
    }

    #[test]
    fn hky_and_kimura_specializations_match_exactly() {
        let h = DnaModel::Hky85 {
            weights: from_fn(|_| int(1)),
            kappa: int(3),
            transversion: int(8),
        }
        .build()
        .unwrap();
        let k = DnaModel::K80 {
            transition: int(6),
            transversion: int(2),
        }
        .build()
        .unwrap();
        assert_eq!(
            h.transition(&sym("t")).unwrap(),
            k.transition(&sym("t")).unwrap()
        );
        let f = DnaModel::F81 {
            weights: [1, 2, 3, 4].map(int),
            exchangeability: int(0),
        }
        .build()
        .unwrap();
        assert_eq!(
            f.transition(&sym("t")).unwrap(),
            f.transition(&int(0)).unwrap()
        );
        assert!(DnaModel::Jc69 { rate: int(-1) }.build().is_err());
        assert!(
            DnaModel::F81 {
                weights: [1, 1, 0, 1].map(int),
                exchangeability: int(1)
            }
            .build()
            .is_err()
        );
    }

    #[test]
    fn repeated_and_distinct_gtr_spectra_recover_pair_contrast_modes() {
        let t = sym("t");
        for gt in [4, 12] {
            let model = DnaModel::Gtr {
                weights: [1, 1, 1, 1].map(int),
                exchangeabilities: [8, 4, 4, 4, 4, gt].map(int),
            }
            .build()
            .unwrap();
            let p = model.transition(&t).unwrap();
            let b = exp(-4 * &t);
            let ac = exp(-6 * &t);
            let g = exp(-(2 + gt / 2) * &t);
            let quarter = rat(1, 4).unwrap();
            let half = rat(1, 2).unwrap();
            assert_algebraic(&p[0][1], &(&quarter * (1 + &b) - &half * ac));
            assert_algebraic(&p[2][3], &(&quarter * (1 + &b) - &half * g));
            assert_algebraic(&p[0][2], &(&quarter * (1 - b)));
        }
    }

    #[test]
    fn tensor_character_transform_is_an_exact_involution_up_to_scale() {
        let x: Vec<_> = (0..16).map(|i| int(i * i - 3)).collect();
        for model in [
            GroupModel::Cfn,
            GroupModel::Jc69,
            GroupModel::K80,
            GroupModel::K3p,
        ] {
            let y = model.forward(&x).unwrap();
            assert_eq!(y[0], Expr::add(x.iter().cloned()));
            assert_eq!(model.inverse(&y).unwrap(), x);
        }
        assert!(GroupModel::Jc69.forward(&[int(1), int(0)]).is_err());
    }

    #[test]
    fn quartet_lex_elimination_separates_binary_topologies() {
        let panel = [[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]];
        let binomial = sym("q1010") * sym("q0101") - sym("q1001") * sym("q0110");
        let split = QuartetSplit::AbCd;
        let ideal = split
            .invariants(GroupModel::Cfn, &panel, GroebnerLimits::default())
            .unwrap();
        assert_eq!(ideal.len(), 1);
        let witness = ideal[0].to_expr();
        assert!(
            (&witness - &binomial).expand().unwrap().is_zero()
                || (&witness + &binomial).expand().unwrap().is_zero(),
            "toric generator {witness}, expected ±({binomial})"
        );
        assert!(
            QuartetSplit::AcBd
                .invariants(GroupModel::Cfn, &panel, GroebnerLimits::default())
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            split.monomial(GroupModel::K3p, [1, 0, 2, 3]).unwrap(),
            sym("e0_1") * sym("e2_2") * sym("e3_3") * sym("e4_1")
        );
        assert_eq!(
            split.monomial(GroupModel::K80, [1, 0, 2, 3]).unwrap(),
            sym("e0_1") * sym("e2_2") * sym("e3_2") * sym("e4_1")
        );
        let fixed = split
            .invariants(
                GroupModel::Jc69,
                &[[0, 0, 0, 0], [1, 0, 0, 0]],
                GroebnerLimits::default(),
            )
            .unwrap();
        assert!(fixed.contains(&Polynomial::from_expr(&(sym("q0000") - 1)).unwrap()));
        assert!(fixed.contains(&Polynomial::from_expr(&sym("q1000")).unwrap()));
    }

    #[test]
    fn full_binary_quartet_ideal_has_two_independent_binomials_and_normalization() {
        let all: Vec<_> = (0_u8..16)
            .map(|p| from_fn(|j| (p >> j) & 1))
            .filter(|index: &[u8; 4]| index.iter().sum::<u8>().is_multiple_of(2))
            .collect();
        let ideal = QuartetSplit::AbCd
            .invariants(GroupModel::Cfn, &all, GroebnerLimits::default())
            .unwrap();
        let basis = symrs_algebra::GroebnerBasis::compute(ideal).unwrap();
        assert_eq!(basis.len(), 3);
        for relation in [
            sym("q0000") - 1,
            sym("q1111") - sym("q1100") * sym("q0011"),
            sym("q1010") * sym("q0101") - sym("q1001") * sym("q0110"),
        ] {
            assert!(
                basis
                    .contains(&Polynomial::from_expr(&relation).unwrap())
                    .unwrap()
            );
        }
    }

    #[test]
    fn four_point_test_distinguishes_interior_edge_from_star() {
        let r = |n: i32, d: i32| BigRational::new(n.into(), d.into());
        let pairs = [r(1, 4), r(1, 8), r(1, 8), r(1, 8), r(1, 8), r(1, 4)];
        assert_eq!(identifiable_cfn_split(&pairs), Some(QuartetSplit::AbCd));
        assert_eq!(identifiable_cfn_split(&from_fn(|_| r(1, 4))), None);
    }

    #[test]
    fn pruning_matches_joint_expansion_over_hidden_states() {
        let p = sym("p");
        let x = 1 - &p;
        let k = [[x.clone(), p.clone()], [p.clone(), x.clone()]];
        let tip0 = LikelihoodTree::Leaf([int(1), int(0)]);
        let tip1 = LikelihoodTree::Leaf([int(0), int(1)]);
        let cherry = LikelihoodTree::Branch(vec![(k.clone(), tip0.clone()), (k.clone(), tip0)]);
        let tree = LikelihoodTree::Branch(vec![(k.clone(), cherry), (k.clone(), tip1)]);
        let half = rat(1, 2).unwrap();
        let likelihood = tree.site_likelihood(&[half.clone(), half.clone()]);
        let total = Expr::add(
            (0..2)
                .flat_map(|i| (0..2).map(move |j| (i, j)))
                .map(|(i, j)| &half * &k[i][1] * &k[i][j] * &k[j][0] * &k[j][0]),
        );
        assert_algebraic(&likelihood, &total);
        assert_eq!(
            symrs::free_symbols(&likelihood),
            [Symbol::new("p")].into_iter().collect()
        );
    }

    #[test]
    fn general_gtr_resolvent_inverts_shifted_generator_in_exact_arithmetic() {
        let chain = DnaModel::Gtr {
            weights: [1, 3, 7, 5].map(int),
            exchangeabilities: [2, 0, 3, 5, 7, 13].map(int),
        }
        .build()
        .unwrap();
        let q = chain.generator();
        let s = rat(5, 3).unwrap();
        let r = chain.transition_resolvent(&s).unwrap();
        for (i, row) in q.iter().enumerate() {
            for j in 0..4 {
                assert_eq!(
                    &s * &r[i][j] - Expr::add((0..4).map(|k| &row[k] * &r[k][j])),
                    int(i64::from(i == j))
                );
            }
        }
        assert!(chain.transition_resolvent(&int(0)).is_err());
    }

    #[test]
    fn general_gtr_kernel_is_symbolic_in_all_ten_model_parameters() {
        let chain = DnaModel::Gtr {
            weights: ["wa", "wc", "wg", "wt"].map(sym),
            exchangeabilities: ["ac", "ag", "at", "cg", "ct", "gt"].map(sym),
        }
        .build()
        .unwrap();
        let p = chain.transition(&sym("t")).unwrap();
        let variables = symrs::free_symbols(&p[0][1]);
        for name in [
            "wa", "wc", "wg", "wt", "ac", "ag", "at", "cg", "ct", "gt", "t",
        ] {
            assert!(variables.contains(&Symbol::new(name)));
        }
    }

    #[test]
    fn symbolically_repeated_gtr_eigenvalues_use_the_collision_branch() {
        let r = sym("r");
        let model = |r: Expr| {
            DnaModel::Gtr {
                weights: [1, 1, 1, 1].map(int),
                exchangeabilities: [r, int(4), int(4), int(4), int(4), int(4)],
            }
            .build()
            .unwrap()
        };
        let t = sym("t");
        let symbolic = model(r.clone()).transition(&t).unwrap();
        let exact = model(int(8)).transition(&t).unwrap();
        let actual = symbolic[0][1].without_conditions().subs([(&r, 8)]).unwrap();
        assert_algebraic(&actual, &exact[0][1]);
    }

    #[test]
    fn hadamard_of_pruned_quartet_distribution_recovers_every_toric_coordinate() {
        let half = rat(1, 2).unwrap();
        let fidelity: [Expr; 5] = from_fn(|i| rat(1, i as i64 + 2).unwrap());
        let kernels: [[[Expr; 2]; 2]; 5] = from_fn(|edge| {
            from_fn(|i| {
                from_fn(|j| {
                    if i == j {
                        &half * (1 + &fidelity[edge])
                    } else {
                        &half * (1 - &fidelity[edge])
                    }
                })
            })
        });
        let prior = [half.clone(), half];
        let patterns: Vec<[u8; 4]> = (0_u8..16)
            .map(|p| from_fn(|i| (p >> (3 - i)) & 1))
            .collect();
        let probabilities: Vec<_> = patterns
            .iter()
            .map(|pattern| {
                let tip = |i: usize| {
                    (
                        kernels[i].clone(),
                        LikelihoodTree::Leaf(from_fn(|j| {
                            int(i64::from(j == usize::from(pattern[i])))
                        })),
                    )
                };
                let right = LikelihoodTree::Branch(vec![tip(2), tip(3)]);
                LikelihoodTree::Branch(vec![tip(0), tip(1), (kernels[4].clone(), right)])
                    .site_likelihood(&prior)
            })
            .collect();
        assert_eq!(Expr::add(probabilities.iter().cloned()), int(1));
        let coordinates = GroupModel::Cfn.forward(&probabilities).unwrap();
        for (&index, observed) in patterns.iter().zip(coordinates) {
            let expected = QuartetSplit::AbCd
                .monomial(GroupModel::Cfn, index)
                .unwrap()
                .subs(
                    fidelity
                        .iter()
                        .enumerate()
                        .map(|(i, f)| (Expr::symbol(format!("e{i}_1")), f.clone())),
                )
                .unwrap();
            assert_eq!(observed, expected);
        }
    }
}
