use super::gso::dot;
use super::*;

#[test]
fn basis_and_reduction_parameters_validate_the_input_boundary() {
    assert_eq!(LatticeBasis::new(vec![]), Err(LatticeError::EmptyBasis));
    assert_eq!(
        LatticeBasis::new(vec![vec![]]),
        Err(LatticeError::EmptyBasis)
    );
    assert_eq!(
        LatticeBasis::new(vec![integers(&[1, 0]), integers(&[1])]),
        Err(LatticeError::RaggedBasis {
            row: 1,
            expected: 2,
            actual: 1
        }),
    );
    assert_eq!(
        LatticeBasis::new(vec![integers(&[1, -2]), integers(&[-3, 6])]),
        Err(LatticeError::DependentRow { row: 1 }),
    );
    assert_eq!(
        LatticeBasis::new(vec![integers(&[0, 0])]),
        Err(LatticeError::DependentRow { row: 0 }),
    );
    assert_eq!(LllDelta::default().value(), &rational(3, 4));
    for invalid in [
        rational(1, 4),
        rational(1, 1),
        BigRational::new_raw(1.into(), 0.into()),
    ] {
        assert_eq!(LllDelta::new(invalid), Err(LatticeError::InvalidDelta));
    }
    let raw = BigRational::new_raw((-6).into(), (-8).into());
    assert_eq!(LllDelta::new(raw).unwrap(), LllDelta::default());
    assert_eq!(
        BkzOptions::new(1, budget(100), LllOptions::new(budget(100))),
        Err(LatticeError::InvalidBlockSize { block_size: 1 })
    );
    assert_eq!(
        basis(&[[1]]).bkz_reduce(&bkz_options(2, 100)),
        Err(LatticeError::BlockSizeExceedsRank {
            block_size: 2,
            rank: 1
        }),
    );
}

#[test]
fn gram_schmidt_is_exact_on_a_rectangular_basis() {
    let input = basis(&[[2, 1, 0], [1, 2, 1]]);
    let gso = input.gram_schmidt();

    assert_eq!(input.rank(), 2);
    assert_eq!(input.ambient_dimension(), 3);
    assert_eq!(gso.coefficients(), &[vec![], vec![rational(4, 5)]]);
    assert_eq!(
        gso.orthogonal_rows(),
        &[
            vec![rational(2, 1), rational(1, 1), rational(0, 1)],
            vec![rational(-3, 5), rational(6, 5), rational(1, 1)]
        ],
    );
    assert_eq!(gso.squared_norms(), &[rational(5, 1), rational(14, 5)]);
}

#[test]
fn fraction_free_gso_matches_rational_projections_at_each_pivot() {
    let input = basis(&[
        [2, 1, 0, 3, -2],
        [-3, 5, 1, 0, -4],
        [-1, 0, 6, 3, 1],
        [-4, 2, -2, 1, 5],
    ]);
    let gso = input.gram_schmidt();
    let mut reference: Vec<Vec<BigRational>> = Vec::new();
    for (i, row) in input.rows().iter().enumerate() {
        let mut residual: Vec<_> = row.iter().cloned().map(BigRational::from_integer).collect();
        for (j, previous) in reference.iter().enumerate() {
            let coefficient = dot(&residual, previous) / dot(previous, previous);
            assert_eq!(gso.coefficients()[i][j], coefficient);
            for (entry, direction) in residual.iter_mut().zip(previous) {
                *entry -= &coefficient * direction;
            }
        }
        assert_eq!(gso.orthogonal_rows()[i], residual);
        assert_eq!(gso.squared_norms()[i], dot(&residual, &residual));
        reference.push(residual);
    }
    let mut dependent = input.rows().to_vec();
    dependent.push(combine_rows(input.rows(), &integers(&[3, -2, 0, 5])));
    assert_eq!(
        LatticeBasis::new(dependent),
        Err(LatticeError::DependentRow { row: 4 })
    );
}

#[test]
fn lll_certifies_the_transform_and_keeps_gso_consistent_through_swaps() {
    let delta = LllDelta::new(rational(99, 100)).unwrap();
    let base = [
        [2, 1, 0, 0, 3],
        [0, 3, 1, 0, -1],
        [0, 0, 3, 2, 2],
        [0, 0, 0, 4, 1],
    ];
    for sample in 0..24 {
        let mut rows = base;
        for step in 0..8 {
            let target = (sample + 2 * step) % 4;
            let source = (target + (sample + step) % 3 + 1) % 4;
            let scale = [4, -7, 3, -2, 5][(sample + step) % 5];
            let added = rows[source];
            for (entry, coordinate) in rows[target].iter_mut().zip(added) {
                *entry += scale * coordinate;
            }
            if (sample + step) % 2 == 0 {
                rows.swap(target, source);
            }
        }
        let input = basis(&rows);
        let reduced = input
            .lll_reduce(&LllOptions::new(budget(1_000)).with_delta(delta.clone()))
            .unwrap();

        assert!(reduced.verify_lll(&input, &delta));
        assert!(reduced.basis().is_lll_reduced(&delta));
        assert_eq!(
            reduced.basis().gram_schmidt(),
            &GramSchmidt::compute(reduced.basis().rows()).unwrap(),
        );
        assert_eq!(input, basis(&rows));
    }
}

#[test]
fn lll_falls_back_to_exact_arithmetic_for_nearly_dependent_500_bit_rows() {
    let large: BigInt = BigInt::one() << 499;
    let input = LatticeBasis::new(vec![
        vec![large.clone(), BigInt::one()],
        vec![large + 1, BigInt::one()],
    ])
    .unwrap();
    let reduced = input.lll_reduce(&LllOptions::new(budget(10))).unwrap();
    assert!(reduced.verify_lll(&input, &LllDelta::default()));
    assert!(
        reduced
            .basis()
            .rows()
            .iter()
            .all(|row| squared_norm(row).is_one())
    );
}

#[test]
fn floating_lll_scales_before_converting_huge_rows_to_f64() {
    let scale: BigInt = BigInt::one() << 1_500;
    let input = LatticeBasis::new(vec![
        vec![&scale * 3, BigInt::zero()],
        vec![BigInt::zero(), scale],
    ])
    .unwrap();
    let delta = LllDelta::default();
    let reduction = input.lll_reduce(&LllOptions::new(budget(2))).unwrap();
    assert!(reduction.verify_lll(&input, &delta));
}

#[test]
fn exact_reduction_preserves_half_and_rounds_larger_ties_away_from_zero() {
    for (x, expected) in [(-3, 1), (-1, -1), (1, 1), (3, -1)] {
        let input = basis(&[[2, 0], [x, 2]]);
        let reduced = input.lll_reduce(&LllOptions::new(budget(1))).unwrap();
        assert_eq!(reduced.basis().rows()[1], integers(&[expected, 2]));
        assert!(reduced.verify_lll(&input, &LllDelta::default()));
    }
}

#[test]
fn cancelled_lll_does_not_return_a_partial_reduction() {
    let input = basis(&[[2, 0], [1, 2]]);
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert_eq!(
            input.lll(),
            Err(LatticeError::Cancelled(symrs_core::Cancelled::requested()))
        );
    });
}

#[test]
fn lll_uses_exact_lovasz_near_a_floating_point_tie() {
    let input = basis(&[[2, 0, 0, 0], [0, 1, 1, 1]]);
    let delta =
        LllDelta::new(rational(3, 4) + BigRational::new(1.into(), BigInt::one() << 500)).unwrap();
    assert_eq!(
        input.lll_reduce(&LllOptions::new(budget(1)).with_delta(delta.clone())),
        Err(LatticeError::LllStepLimitExceeded {
            max_steps: budget(1),
        })
    );
    let result = input
        .lll_reduce(&LllOptions::new(budget(2)).with_delta(delta.clone()))
        .unwrap();
    assert!(result.verify_lll(&input, &delta));
}

#[test]
fn lll_certifies_the_floating_prefix_within_the_original_row_visit_budget() {
    let input = basis(&[[4, 0, 0], [0, 1, 0], [2, 0, 4]]);
    let options = LllOptions::new(budget(3));
    // The first pair takes two floating visits. The last row has an exact half coefficient.
    let result = input.lll_reduce(&options).unwrap();
    assert_eq!(result.basis().rows()[2], input.rows()[2]);
    assert!(result.verify_lll(&input, &LllDelta::default()));
}

#[test]
fn cancelled_determinant_cannot_validate_a_certificate() {
    let input = basis(&[[1, 0], [0, 1]]);
    let reduction = LatticeReduction::identity(&input);
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(!reduction.verify_lll(&input, &LllDelta::default()));
    });
}

#[test]
fn certificate_rejects_a_proper_sublattice_even_when_the_matrix_equation_holds() {
    let input = basis(&[[1, 0], [0, 1]]);
    let forged = LatticeReduction {
        basis: basis(&[[2, 0], [0, 2]]),
        transform: vec![integers(&[2, 0]), integers(&[0, 2])],
    };
    assert!(!forged.verify_lll(&input, &LllDelta::default()));
    assert!(
        !input
            .lll_reduce(&LllOptions::new(budget(100)))
            .unwrap()
            .verify_lll(&basis(&[[1, 0], [0, 2]]), &LllDelta::default())
    );
}

#[test]
fn primitive_insertion_needs_no_unit_coordinate() {
    let input = basis(&[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]);
    let mut reduction = LatticeReduction::identity(&input);
    reduction.insert_primitive(1, &integers(&[-6, 10, -15]));

    assert_eq!(reduction.basis().rows()[0], input.rows()[0]);
    assert_eq!(reduction.basis().rows()[1], integers(&[0, -6, 10, -15]));
    assert!(has_unit_determinant(reduction.transform()));
    for (row, coefficients) in reduction.basis().rows().iter().zip(reduction.transform()) {
        assert_eq!(*row, combine_rows(input.rows(), coefficients));
    }
    let delta = LllDelta::default();
    reduction
        .reduce_lll(
            &delta,
            &mut LllStepBudget::new(budget(1_000)),
            LllStart::FloatingPrefix,
        )
        .unwrap();
    assert!(reduction.verify_lll(&input, &delta));
}

#[test]
fn bounded_enumeration_matches_an_exact_membership_oracle_in_dimension_two() {
    for a in -2..=2 {
        for b in -2..=2 {
            for c in -2..=2 {
                for d in -2..=2 {
                    let det = a * d - b * c;
                    if det == 0 {
                        continue;
                    }
                    let input = basis(&[[a, b], [c, d]]);
                    let result = input.shortest_vector(budget(100)).unwrap();
                    // The first row has squared norm at most 8, so no shortest vector can
                    // have a coordinate outside [-2, 2]. The adjugate tests membership.
                    let expected = (-2..=2)
                        .flat_map(|x| (-2..=2).map(move |y| (x, y)))
                        .filter(|&(x, y)| {
                            (x, y) != (0, 0)
                                && (d * x - c * y) % det == 0
                                && (a * y - b * x) % det == 0
                        })
                        .map(|(x, y)| x * x + y * y)
                        .min()
                        .unwrap();
                    assert_eq!(
                        squared_norm(result.vector()),
                        BigInt::from(expected),
                        "{a} {b}; {c} {d}"
                    );
                    let exact = input
                        .exact_svp(&LatticePreReduction::default(), budget(100))
                        .unwrap();
                    assert_eq!(exact.squared_norm(), &BigInt::from(expected));
                }
            }
        }
    }
}

#[test]
fn full_bkz_finds_a_shorter_combination_than_lll_or_block_two() {
    let input = basis(&[[-5, 6, 1], [3, 7, 3], [-3, 2, -7]]);
    let delta = LllDelta::default();
    assert!(input.is_lll_reduced(&delta));
    let block_two = input.bkz_reduce(&bkz_options(2, 1_000)).unwrap();
    let full = input.bkz(3).unwrap();
    let shortest = input.shortest_vector(budget(1_000)).unwrap();
    assert_eq!(
        input.bkz(1).unwrap_err(),
        LatticeError::InvalidBlockSize { block_size: 1 }
    );

    assert_eq!(block_two.basis(), &input);
    assert_eq!(squared_norm(&input.rows()[0]), 62.into());
    assert_eq!(squared_norm(&full.basis().rows()[0]), 59.into());
    assert_eq!(squared_norm(shortest.vector()), 59.into());
    assert!(
        shortest
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.abs().is_one())
    );
    assert!(full.verify_lll(&input, &delta));
}

#[test]
fn bkz_compares_projected_norms_in_a_trailing_block() {
    let input = basis(&[[2, 2, 0, 0, 0], [0, 0, 3, 0, 0], [1, 1, 0, 2, 2]]);
    let delta = LllDelta::default();
    assert!(input.is_lll_reduced(&delta));
    let reduced = input.bkz_reduce(&bkz_options(2, 100)).unwrap();

    assert_eq!(reduced.basis().rows()[0], input.rows()[0]);
    assert_eq!(
        reduced.basis().gram_schmidt().squared_norms()[1],
        rational(8, 1)
    );
    assert_eq!(squared_norm(&reduced.basis().rows()[1]), 10.into());
    assert!(reduced.verify_lll(&input, &delta));
}

#[test]
fn node_limits_count_candidates_and_are_shared_across_bkz_blocks() {
    let line = basis(&[[3]]);
    assert_eq!(
        line.shortest_vector(budget(1)),
        Err(LatticeError::EnumerationLimitExceeded {
            max_nodes: budget(1)
        }),
    );
    assert_eq!(
        line.shortest_vector(budget(2)).unwrap().vector(),
        integers(&[3])
    );
    let eye = basis(&[[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    assert_eq!(
        eye.bkz_reduce(&bkz_options(2, 7)),
        Err(LatticeError::EnumerationLimitExceeded {
            max_nodes: budget(7)
        }),
    );
    assert_eq!(eye.bkz_reduce(&bkz_options(2, 8)).unwrap().basis(), &eye);
}

#[test]
fn lll_budget_counts_revisits_and_bkz_shares_it_across_reductions() {
    let input = basis(&[[3, 0], [0, 1]]);
    assert_eq!(
        input.lll_reduce(&LllOptions::new(budget(1))),
        Err(LatticeError::LllStepLimitExceeded {
            max_steps: budget(1)
        }),
    );
    let reduced = input.lll_reduce(&LllOptions::new(budget(2))).unwrap();
    assert!(reduced.verify_lll(&input, &LllDelta::default()));
    assert_eq!(input.lll().unwrap(), reduced);

    let input = basis(&[[-5, 6, 1], [3, 7, 3], [-3, 2, -7]]);
    let lll = LllOptions::new(budget(2));
    assert!(input.lll_reduce(&lll).is_ok());
    let bkz = BkzOptions::new(3, budget(1_000), lll).unwrap();
    assert_eq!(
        input.bkz_reduce(&bkz),
        Err(LatticeError::LllStepLimitExceeded {
            max_steps: budget(2)
        }),
    );
}

#[test]
fn exact_svp_recovers_a_toy_subset_sum_from_its_lattice_embedding() {
    let weights = [3, 7, 12, 22];
    let subset_sum = 15;
    let mut embedding = [[0; 5]; 5];
    for (i, weight) in weights.into_iter().enumerate() {
        embedding[i][i] = 2;
        embedding[i][4] = 20 * weight;
    }
    embedding[4] = [1, 1, 1, 1, 20 * subset_sum];
    let input = basis(&embedding);
    let reduced = input.lll_reduce(&LllOptions::new(budget(1_000))).unwrap();
    let point = reduced.basis().shortest_vector(budget(1_000)).unwrap();

    assert!(reduced.verify_lll(&input, &LllDelta::default()));
    assert_eq!(
        point.vector(),
        combine_rows(reduced.basis().rows(), point.coefficients())
    );
    assert_eq!(squared_norm(point.vector()), 4.into());
    let sign = point.vector()[0].signum();
    let normalized: Vec<_> = point.vector().iter().map(|x| &sign * x).collect();
    assert_eq!(normalized, integers(&[1, -1, 1, -1, 0]));
}

#[test]
fn babai_uses_exact_projection_and_breaks_ties_away_from_zero() {
    let input = basis(&[[2, 0, 0], [1, 2, 0]]);
    let point = input
        .nearest_plane(&[rational(7, 2), rational(-3, 2), rational(11, 1)])
        .unwrap();
    assert_eq!(point.vector(), integers(&[3, -2, 0]));
    assert_eq!(point.coefficients(), integers(&[2, -1]));
    let tie = input
        .babai_nearest_plane(&[rational(-1, 1), rational(0, 1), rational(9, 1)])
        .unwrap();
    assert_eq!(tie.vector(), integers(&[-2, 0, 0]));
    let raw = BigRational::new_raw((-2).into(), (-2).into());
    let tie = input
        .babai_nearest_plane(&[raw, rational(0, 1), rational(0, 1)])
        .unwrap();
    assert_eq!(tie.vector(), integers(&[2, 0, 0]));
    assert_eq!(
        input.nearest_plane(&[rational(0, 1)]),
        Err(LatticeError::TargetDimension {
            expected: 3,
            actual: 1
        }),
    );
    let invalid = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        input.babai_nearest_plane(&[rational(0, 1), invalid, rational(1, 1)]),
        Err(LatticeError::InvalidTargetCoordinate { coordinate: 1 }),
    );
}

#[test]
fn svp_replay_uses_unimodular_coordinates_on_an_ill_conditioned_basis() {
    for scale in [1, 2] {
        let input = basis(&[[scale * 1_000_000, scale], [scale * 1_000_001, scale]]);
        let cert = input
            .exact_svp(&LatticePreReduction::default(), budget(16))
            .unwrap();
        assert_eq!(cert.squared_norm(), &BigInt::from(scale * scale));
        assert!(cert.verify(&input, budget(16)).unwrap());
        assert!(matches!(
            cert.verify(&input, budget(1)),
            Err(LatticeError::EnumerationLimitExceeded { .. })
        ));
    }
}

#[test]
fn exact_svp_beats_lll_and_certifies_in_the_original_basis() {
    let input = basis(&[[-5, 6, 1], [3, 7, 3], [-3, 2, -7]]);
    let lll = input.lll().unwrap();
    assert_eq!(squared_norm(&lll.basis().rows()[0]), 62.into());
    let expected = (-2i64..=2)
        .flat_map(|x| (-2..=2).flat_map(move |y| (-2..=2).map(move |z| [x, y, z])))
        .filter(|&c| c != [0; 3])
        .map(|c| squared_norm(&combine_rows(input.rows(), &integers(&c))))
        .min()
        .unwrap();
    assert_eq!(expected, 59.into());
    for reduction in [
        LatticePreReduction::default(),
        LatticePreReduction::Bkz(bkz_options(3, 1_000)),
    ] {
        let result = input.exact_svp(&reduction, budget(1_000)).unwrap();
        assert_eq!(result.squared_norm(), &expected);
        let point = result.point();
        assert_eq!(
            combine_rows(input.rows(), point.coefficients()),
            point.vector()
        );
        assert!(result.verify(&input, budget(1_000)).unwrap());
    }
}

#[test]
fn exact_cvp_beats_babai_even_on_an_lll_reduced_basis() {
    let input = basis(&[[2, 0], [1, 2]]);
    assert!(input.is_lll_reduced(&LllDelta::default()));
    let target = [rational(0, 1), rational(1, 1)];
    let babai = input.nearest_plane(&target).unwrap();
    assert_eq!(babai.vector(), integers(&[-1, 2]));
    for method in [CvpMethod::Enumeration, CvpMethod::KannanEmbedding] {
        let result = input
            .exact_cvp(
                &target,
                method,
                &LatticePreReduction::default(),
                budget(100),
            )
            .unwrap();
        assert_eq!(result.point().vector(), integers(&[0, 0]));
        assert_eq!(result.squared_distance(), &rational(1, 1));
        assert!(result.verify(&input, &target, budget(100)).unwrap());
    }
}

#[test]
fn exact_cvp_agrees_with_an_independent_ambient_membership_oracle() {
    // Scale both coordinates by six; every minimizer is within the distance to the origin.
    let reduction = LatticePreReduction::default();
    for a in -2..=2 {
        for b in -2..=2 {
            for c in -2..=2 {
                for d in -2..=2 {
                    let det = a * d - b * c;
                    if det == 0 {
                        continue;
                    }
                    let input = basis(&[[a, b], [c, d]]);
                    for (tx, ty) in [(3, -4), (-9, 2)] {
                        let target = [rational(tx, 6), rational(ty, 6)];
                        let oracle = (-4..=4)
                            .flat_map(|x| (-4..=4).map(move |y| (x, y)))
                            .filter(|&(x, y)| {
                                (d * x - c * y) % det == 0 && (a * y - b * x) % det == 0
                            })
                            .map(|(x, y)| (6 * x - tx).pow(2) + (6 * y - ty).pow(2))
                            .min()
                            .unwrap();
                        let method = if tx < 0 {
                            CvpMethod::KannanEmbedding
                        } else {
                            CvpMethod::Enumeration
                        };
                        let result = input
                            .exact_cvp(&target, method, &reduction, budget(1_000))
                            .unwrap();
                        assert_eq!(result.squared_distance(), &rational(oracle, 36));
                        assert_eq!(
                            combine_rows(input.rows(), result.point().coefficients()),
                            result.point().vector()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn kannan_embedding_lifts_rational_targets_and_certifies_the_target_layer() {
    let input = basis(&[[4, 0], [0, 5]]);
    // Scaling by twelve gives the lift residual (-3, -4) and width six, so the lifted
    // norm² (61) lies strictly below the shortest nonzero lattice-layer norm² (2304).
    let target = [
        BigRational::new_raw((-17).into(), (-4).into()),
        rational(16, 3),
    ];
    let result = input
        .exact_cvp(
            &target,
            CvpMethod::KannanEmbedding,
            &LatticePreReduction::default(),
            budget(100),
        )
        .unwrap();
    assert_eq!(result.point().coefficients(), integers(&[1, 1]));
    assert_eq!(result.squared_distance(), &rational(25, 144));
    assert!(result.verify(&input, &target, budget(100)).unwrap());
}

#[test]
fn kannan_fallback_shares_its_budget_and_keeps_the_perpendicular_residual() {
    let input = basis(&[[2, 0]]);
    let target = [rational(1, 1), rational(7, 3)];
    let reduction = LatticePreReduction::default();
    let method = CvpMethod::KannanEmbedding;
    assert_eq!(
        input
            .exact_cvp(&target, method, &reduction, budget(4))
            .unwrap_err(),
        LatticeError::EnumerationLimitExceeded {
            max_nodes: budget(4)
        }
    );
    let result = input
        .exact_cvp(&target, method, &reduction, budget(5))
        .unwrap();
    assert_eq!(result.squared_distance(), &rational(58, 9));
    assert!(result.verify(&input, &target, budget(1)).unwrap());
}

#[test]
fn certificate_replay_rejects_feasible_but_nonoptimal_in_a_different_basis() {
    let input = basis(&[[4, 0], [0, 6]]);
    let competitor = basis(&[[4, 0], [0, 1]]);
    let reduction = LatticePreReduction::default();
    let target = [rational(1, 1), rational(2, 1)];
    let svp = input.exact_svp(&reduction, budget(100)).unwrap();
    let cvp = input
        .exact_cvp(&target, CvpMethod::Enumeration, &reduction, budget(100))
        .unwrap();
    assert_eq!(svp.point().coefficients(), integers(&[1, 0]));
    assert_eq!(cvp.point().coefficients(), integers(&[0, 0]));
    assert!(!svp.verify(&competitor, budget(100)).unwrap());
    assert!(!cvp.verify(&competitor, &target, budget(100)).unwrap());

    let mut forged = svp;
    forged.replay_transform = vec![integers(&[1, 0]), integers(&[0, 4])];
    assert!(!forged.verify(&competitor, budget(100)).unwrap());
}

#[test]
fn exact_cvp_preserves_large_coefficients_and_validates_target_shape() {
    let input = basis(&[[1, 0]]);
    let large: BigInt = BigInt::one() << 200;
    let target = [BigRational::new(&large * 3 + 1, 3.into()), rational(2, 3)];
    let reduction = LatticePreReduction::default();
    let method = CvpMethod::Enumeration;
    let result = input
        .exact_cvp(&target, method, &reduction, budget(100))
        .unwrap();
    assert_eq!(result.point().coefficients(), &[large]);
    assert_eq!(result.squared_distance(), &rational(5, 9));
    assert!(matches!(
        input.exact_cvp(&target[..1], method, &reduction, budget(100)),
        Err(LatticeError::TargetDimension {
            expected: 2,
            actual: 1
        })
    ));
    let invalid = [rational(0, 1), BigRational::new_raw(1.into(), 0.into())];
    assert!(matches!(
        input.exact_cvp(&invalid, method, &reduction, budget(100)),
        Err(LatticeError::InvalidTargetCoordinate { coordinate: 1 })
    ));
}

fn basis<const C: usize>(rows: &[[i64; C]]) -> LatticeBasis {
    LatticeBasis::new(rows.iter().map(|row| integers(row)).collect()).unwrap()
}

fn integers(row: &[i64]) -> Vec<BigInt> {
    row.iter().copied().map(BigInt::from).collect()
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn bkz_options(block_size: usize, max_nodes: usize) -> BkzOptions {
    BkzOptions::new(
        block_size,
        budget(max_nodes),
        LllOptions::new(budget(1_000)),
    )
    .unwrap()
}

fn budget(max_nodes: usize) -> NonZeroUsize {
    NonZeroUsize::new(max_nodes).unwrap()
}

fn squared_norm(vector: &[BigInt]) -> BigInt {
    vector.iter().map(|x| x * x).sum()
}
