use std::collections::HashMap;

use num_rational::BigRational;
use rayon::ThreadPoolBuilder;
use symrs_core::{Expr, Symbol, traversal::substitute};

use super::*;

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

#[test]
fn walsh_sign_convention_and_general_rational_parseval() {
    let limits = TcsLimits::default();
    let and = BooleanFunction::and(2, &limits)
        .unwrap()
        .fourier(&limits)
        .unwrap();
    assert_eq!(and.coefficients(), &[q(1, 2), q(1, 2), q(1, 2), q(-1, 2)]);
    let table =
        BooleanFunction::from_rational_values(vec![q(1, 2), q(-3, 2), q(5, 2), q(1, 2)], &limits)
            .unwrap();
    let walsh = table.fourier(&limits).unwrap();
    assert_eq!(walsh.coefficients(), &[q(1, 2), q(1, 1), q(-1, 1), q(0, 1)]);
    assert_eq!(walsh.degree(), 1);
    assert_eq!(walsh.sparsity(), 3);
    assert_eq!(walsh.l1_norm(), q(5, 2));
    assert_eq!(walsh.influence(0), Ok(q(1, 1)));
    assert_eq!(walsh.influence(1), Ok(q(1, 1)));
    assert!(matches!(walsh.influence(2), Err(TcsError::InvalidInput(_))));
    assert_eq!(walsh.total_influence(), q(2, 1));
    assert_eq!(table.mean_square(), q(9, 4));
    assert_eq!(table.variance(), q(2, 1));
    assert_eq!(walsh.variance(), q(2, 1));
    assert_eq!(walsh.parseval_sum(), q(9, 4));
    assert!(walsh.verify_parseval(&table));
    assert!(!walsh.verify_parseval(&and.inverse(&limits).unwrap()));
    assert_eq!(walsh.inverse(&limits), Ok(table));
}

#[test]
fn noise_matches_exact_transition_and_symbolic_polynomial() {
    let limits = TcsLimits::default();
    let table = RationalCubeFunction::from_rational_values(
        vec![q(1, 2), q(-3, 2), q(5, 2), q(1, 2)],
        &limits,
    )
    .unwrap();
    let walsh = table.fourier(&limits).unwrap();
    let mut expected = Vec::new();
    for x in 0_usize..4 {
        expected.push(
            table
                .values()
                .iter()
                .enumerate()
                .map(|(y, value)| {
                    let probability = match (x ^ y).count_ones() {
                        0 => q(1, 16),
                        1 => q(3, 16),
                        _ => q(9, 16),
                    };
                    probability * value
                })
                .sum::<BigRational>(),
        );
    }
    assert_eq!(
        walsh.noise_operator(&q(-1, 2), &limits).unwrap().values(),
        expected
    );
    assert_eq!(expected, vec![q(1, 2), q(3, 2), q(-1, 2), q(1, 2)]);
    assert_eq!(
        walsh.stability_coefficients(),
        vec![q(1, 4), q(2, 1), q(0, 1)]
    );
    assert_eq!(walsh.noise_stability(&q(-1, 2)), Ok(q(-3, 4)));
    let rho = Symbol::new("rho");
    let expression = walsh.noise_stability_expr(&rho);
    let replaced = substitute(
        &expression,
        &HashMap::from([(Expr::from(rho), Expr::from(q(-1, 2)))]),
    )
    .unwrap();
    assert_eq!(replaced, Expr::from(q(-3, 4)));
    assert!(matches!(
        walsh.noise_stability(&q(5, 4)),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn families_and_zero_variable_conventions() {
    let limits = TcsLimits::default();
    assert_eq!(BooleanFunction::and(0, &limits).unwrap().values(), &[true]);
    assert_eq!(BooleanFunction::or(0, &limits).unwrap().values(), &[false]);
    assert_eq!(
        BooleanFunction::parity(0, &limits).unwrap().values(),
        &[false]
    );
    assert_eq!(
        BooleanFunction::tribes(0, usize::MAX, &limits)
            .unwrap()
            .values(),
        &[false]
    );
    assert_eq!(
        BooleanFunction::tribes(2, 0, &limits).unwrap().values(),
        &[true]
    );
    assert_eq!(
        BooleanFunction::address(0, &limits).unwrap().values(),
        &[false, true]
    );
    assert_eq!(
        BooleanFunction::address(1, &limits).unwrap().values(),
        &[false, false, true, false, false, true, true, true]
    );
    assert_eq!(
        BooleanFunction::parity(3, &limits).unwrap().values(),
        &[false, true, true, false, true, false, false, true]
    );
    assert_eq!(
        BooleanFunction::majority(2, &limits).unwrap(),
        BooleanFunction::and(2, &limits).unwrap()
    );
    assert_eq!(
        BooleanFunction::threshold(2, 3, &limits).unwrap().values(),
        &[false; 4]
    );
    assert_eq!(
        BooleanFunction::threshold(2, 0, &limits).unwrap().values(),
        &[true; 4]
    );
    assert_eq!(
        BooleanFunction::tribes(2, 2, &limits)
            .unwrap()
            .values()
            .iter()
            .enumerate()
            .filter_map(|(x, &yes)| yes.then_some(x))
            .collect::<Vec<_>>(),
        [3, 7, 11, 12, 13, 14, 15],
    );
}

#[test]
fn global_block_sensitivity_uses_exact_hamming_layer_counts() {
    let limits = TcsLimits::default();
    let majority = BooleanFunction::majority(10, &limits).unwrap();
    assert_eq!(majority.block_sensitivity(&limits), Ok(6));

    for n in 0..=4 {
        for layer_mask in 0..(1 << (n + 1)) {
            let values = (0..(1_usize << n))
                .map(|x| layer_mask & (1 << x.count_ones()) != 0)
                .collect();
            let function = BooleanFunction::from_values(values, &limits).unwrap();
            let pointwise = (0..(1 << n))
                .map(|point| function.block_sensitivity_at(point, &limits).unwrap())
                .max()
                .unwrap();
            assert_eq!(function.block_sensitivity(&limits), Ok(pointwise));
        }
    }
}

#[test]
fn exact_query_measures_distinguish_blocks_and_certificates() {
    let limits = TcsLimits::default();
    let and = BooleanFunction::and(4, &limits).unwrap();
    let s = and.sensitivity(&limits).unwrap();
    assert_eq!((s.zero(), s.one(), s.overall()), (1, 4, 4));
    assert_eq!(and.block_sensitivity_at(0, &limits), Ok(1));
    assert_eq!(and.block_sensitivity(&limits), Ok(4));
    assert_eq!(and.certificate_at(0, &limits).unwrap().size(), 1);
    let worst = and.certificate_complexity(&limits).unwrap();
    assert_eq!(
        (worst.input(), worst.fixed_mask(), worst.size()),
        (15, 15, 4)
    );
    assert!(
        and.verify_certificate(worst.input(), worst.fixed_mask(), &limits)
            .unwrap()
    );
    assert!(!and.verify_certificate(15, 0b1110, &limits).unwrap());
    assert!(matches!(
        and.verify_certificate(0, 0b10000, &limits),
        Err(TcsError::InvalidInput(_))
    ));

    let tribes = BooleanFunction::tribes(2, 2, &limits).unwrap();
    assert!((0..4).all(|i| !tribes.values()[1 << i]));
    assert_eq!(tribes.block_sensitivity_at(0, &limits), Ok(2));
    for input in 0..16 {
        let cert = tribes.certificate_at(input, &limits).unwrap();
        assert_eq!(cert.size(), 2);
        assert!(
            tribes
                .verify_certificate(input, cert.fixed_mask(), &limits)
                .unwrap()
        );
    }
}

#[test]
fn every_three_bit_truth_table_agrees_with_naive_block_and_certificate_search() {
    let limits = TcsLimits::default();
    for table in 0_usize..256 {
        let f =
            BooleanFunction::from_values((0..8).map(|x| (table >> x) & 1 == 1).collect(), &limits)
                .unwrap();
        for x in 0..8 {
            let sensitive = (1..8)
                .filter(|&block| f.values()[x ^ block] != f.values()[x])
                .collect::<Vec<_>>();
            let mut max_disjoint = 0;
            for selected in 0_usize..1 << sensitive.len() {
                let mut used = 0;
                if sensitive
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| selected & (1 << i) != 0)
                    .all(|(_, &block)| {
                        let fresh = used & block == 0;
                        used |= block;
                        fresh
                    })
                {
                    max_disjoint = max_disjoint.max(selected.count_ones() as usize);
                }
            }
            assert_eq!(f.block_sensitivity_at(x, &limits), Ok(max_disjoint));
            let min_fixed = (0_usize..8)
                .filter(|&mask| {
                    (0..8).all(|y| (x ^ y) & mask != 0 || f.values()[x] == f.values()[y])
                })
                .map(|mask| mask.count_ones() as usize)
                .min()
                .unwrap();
            assert_eq!(f.certificate_at(x, &limits).unwrap().size(), min_fixed);
        }
    }
}

#[test]
fn symmetrization_averages_layers_instead_of_sampling_representatives() {
    let limits = TcsLimits::default();
    // f(x) = (3/2)x_0 + (1/2)x_1 x_2, hence E[f | w] = w/2 + binom(w,2)/6.
    let f = RationalCubeFunction::from_rational_values(
        (0..8)
            .map(|x| q(3 * (x & 1) + i64::from(x & 6 == 6), 2))
            .collect(),
        &limits,
    )
    .unwrap();
    let polynomial = symmetrize(&f, &limits).unwrap();
    assert_eq!(
        polynomial.binomial_coefficients(),
        &[q(0, 1), q(1, 2), q(1, 6)]
    );
    assert_eq!(
        (0..4).map(|w| polynomial.evaluate(w)).collect::<Vec<_>>(),
        &[q(0, 1), q(1, 2), q(7, 6), q(2, 1)]
    );
    let address = BooleanFunction::address(1, &limits).unwrap();
    assert!(matches!(
        SymmetricFunction::from_truth_table(&address, &limits),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn symmetric_lp_gets_exact_closed_error_thresholds_with_witnesses() {
    let limits = TcsLimits::default();
    let or = SymmetricFunction::from_weight_values(vec![false, true, true, true], &limits).unwrap();
    // Best linear error is 1/3 (equioscillation at w=0,1,3). Best quadratic error
    // is 1/8 (third difference 1 and alternating absolute binomial masses).
    for (epsilon, degree) in [
        (q(1, 2), 0),
        (q(1, 3), 1),
        (q(1, 4), 2),
        (q(1, 8), 2),
        (q(1, 9), 3),
        (q(0, 1), 3),
    ] {
        let proof = or.approximate_degree(&epsilon, &limits).unwrap();
        assert_eq!(proof.degree(), degree);
        assert!(
            or.verify_approximant(proof.polynomial(), &epsilon, &limits)
                .unwrap()
        );
        if degree == 0 {
            assert!(proof.lower_degree_witness().is_none());
        } else {
            assert!(
                or.verify_dual_polynomial(
                    degree - 1,
                    &epsilon,
                    proof.lower_degree_witness().unwrap(),
                    &limits
                )
                .unwrap()
            );
        }
    }
    let parity =
        SymmetricFunction::from_truth_table(&BooleanFunction::parity(4, &limits).unwrap(), &limits)
            .unwrap();
    assert_eq!(
        parity
            .approximate_degree(&q(1, 3), &limits)
            .unwrap()
            .degree(),
        4
    );
    assert_eq!(
        parity
            .approximate_degree(&q(1, 2), &limits)
            .unwrap()
            .degree(),
        0
    );
    let identity = SymmetricFunction::from_weight_values(vec![false, true], &limits).unwrap();
    assert_eq!(
        identity
            .approximate_degree(&q(0, 1), &limits)
            .unwrap()
            .polynomial()
            .binomial_coefficients(),
        &[q(0, 1), q(1, 1)]
    );
}

#[test]
fn dual_verification_rejects_bad_normalization_orientation_orthogonality_and_margin() {
    let limits = TcsLimits::default();
    let or = SymmetricFunction::from_weight_values(vec![false, true, true, true], &limits).unwrap();
    let witness = [q(-2, 6), q(3, 6), q(0, 1), q(-1, 6)];
    assert!(
        or.verify_dual_polynomial(1, &q(1, 4), &witness, &limits)
            .unwrap()
    );
    assert!(
        !or.verify_dual_polynomial(1, &q(1, 3), &witness, &limits)
            .unwrap()
    );
    assert!(
        !or.verify_dual_polynomial(2, &q(1, 4), &witness, &limits)
            .unwrap()
    );
    let inverted = witness.each_ref().map(|weight| -weight);
    assert!(
        !or.verify_dual_polynomial(1, &q(1, 4), &inverted, &limits)
            .unwrap()
    );
    let scaled = witness.each_ref().map(|weight| weight * q(2, 1));
    assert!(
        !or.verify_dual_polynomial(1, &q(1, 4), &scaled, &limits)
            .unwrap()
    );
    let polynomial =
        WeightPolynomial::from_binomial_coefficients(vec![q(0, 1), q(1, 1)], &limits).unwrap();
    assert!(
        !or.verify_approximant(&polynomial, &q(1, 8), &limits)
            .unwrap()
    );

    let full = RationalCubeFunction::from_rational_values(
        vec![q(2, 1), q(-1, 1), q(0, 1), q(1, 1)],
        &limits,
    )
    .unwrap();
    let full_witness = [q(1, 4), q(-1, 4), q(-1, 4), q(1, 4)];
    assert!(
        full.verify_dual_polynomial(1, &q(3, 4), &full_witness, &limits)
            .unwrap()
    );
    assert!(
        !full
            .verify_dual_polynomial(1, &q(1, 1), &full_witness, &limits)
            .unwrap()
    );
    assert!(
        !full
            .verify_dual_polynomial(2, &q(0, 1), &full_witness, &limits)
            .unwrap()
    );
    assert!(
        !full
            .verify_dual_polynomial(1, &q(3, 4), &full_witness[..3], &limits)
            .unwrap()
    );
    let leakage = [q(1, 2), q(-1, 2), q(0, 1), q(0, 1)];
    assert!(
        full.verify_dual_polynomial(0, &q(3, 4), &leakage, &limits)
            .unwrap()
    );
    assert!(
        !full
            .verify_dual_polynomial(1, &q(3, 4), &leakage, &limits)
            .unwrap()
    );
}

#[test]
fn malformed_and_over_budget_inputs_fail_closed() {
    let limits = TcsLimits::default();
    let raw = BigRational::new_raw(1.into(), 0.into());
    assert!(matches!(
        BooleanFunction::from_values(vec![false; 3], &limits),
        Err(TcsError::InvalidInput(_))
    ));
    assert!(matches!(
        RationalCubeFunction::from_rational_values(vec![raw], &limits),
        Err(TcsError::InvalidInput(_))
    ));
    assert!(matches!(
        BooleanFunction::address(usize::MAX, &limits),
        Err(TcsError::LimitExceeded(_))
    ));
    assert!(matches!(
        BooleanFunction::tribes(usize::MAX, 2, &limits),
        Err(TcsError::LimitExceeded(_))
    ));
    let f = BooleanFunction::parity(3, &limits).unwrap();
    let tiny_work = TcsLimits {
        max_work: 7,
        ..limits
    };
    assert!(matches!(
        f.fourier(&tiny_work),
        Err(TcsError::LimitExceeded(_))
    ));
    assert!(matches!(
        f.block_sensitivity(&tiny_work),
        Err(TcsError::LimitExceeded(_))
    ));
    assert!(matches!(
        f.certificate_complexity(&tiny_work),
        Err(TcsError::LimitExceeded(_))
    ));
    let symmetric = SymmetricFunction::from_truth_table(&f, &limits).unwrap();
    let tiny_matrix = TcsLimits {
        max_matrix_entries: 8,
        ..limits
    };
    assert!(matches!(
        symmetric.approximate_degree(&q(1, 3), &tiny_matrix),
        Err(TcsError::LimitExceeded(_))
    ));
    assert!(matches!(
        symmetric.approximate_degree(&q(-1, 3), &limits),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn parallel_walsh_and_families_are_deterministic() {
    let limits = TcsLimits::default();
    let run = |threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let function = BooleanFunction::parity(14, &limits).unwrap();
                (
                    function.fourier(&limits).unwrap(),
                    function.sensitivity(&limits).unwrap(),
                )
            })
    };
    let (one, sensitivity) = run(1);
    let (many, parallel_sensitivity) = run(3);
    assert_eq!(one, many);
    assert_eq!(sensitivity, parallel_sensitivity);
    assert_eq!(one.sparsity(), 1);
    assert_eq!(one.coefficients()[(1 << 14) - 1], q(1, 1));
}
