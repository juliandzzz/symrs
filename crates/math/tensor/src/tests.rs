use std::num::NonZeroUsize;

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::*;
use Sign::{Negative, Positive};
use Variance::{Contravariant as Up, Covariant as Down};

fn exchangeable(name: &str, variance: Variance, rank: usize, sign: Sign) -> TensorHead {
    let swaps = (1..rank)
        .map(|i| {
            let mut images: Vec<_> = (0..rank).collect();
            images.swap(i - 1, i);
            SignedPermutation::new(images, sign).unwrap()
        })
        .collect();
    TensorHead::new(name, vec![variance; rank], swaps).unwrap()
}

#[test]
fn contracted_forms_preserve_permutation_parity_in_linear_orbit_work() {
    for n in [10, 12, 17] {
        let limits = TensorLimits::unbounded().with_orbit_steps(2 * n + 2);
        let left = exchangeable("A", Down, n, Negative);
        let right = exchangeable("B", Up, n, Negative);
        let word = |prefix: &str, head: &TensorHead, order: &[usize]| {
            let down = (0..n)
                .map(|i| Index::covariant(format!("{prefix}{i}")))
                .collect();
            let up = order
                .iter()
                .map(|i| Index::contravariant(format!("{prefix}{i}")))
                .collect();
            product([
                TensorFactor::new(left.clone(), down).unwrap(),
                TensorFactor::new(head.clone(), up).unwrap(),
            ])
        };
        let mut order: Vec<_> = (0..n).collect();
        let natural = word("u", &right, &order);
        let base = single(natural.clone())
            .canonicalize_with_limits(limits)
            .unwrap();
        assert_eq!(base.terms().len(), 1);
        assert!(base.free_indices().is_empty());
        order.rotate_left(1);
        for _ in 0..2 {
            let turned = word("v", &right, &order);
            let even = symrs::math::Permutation::new(order.clone())
                .unwrap()
                .is_even();
            let difference = sum([(1, natural.clone()), (if even { -1 } else { 1 }, turned)]);
            assert!(
                difference
                    .canonicalize_with_limits(limits)
                    .unwrap()
                    .is_zero()
            );
            order.swap(2, n - 2);
        }
        let symmetric = exchangeable("S", Up, n, Positive);
        let mixed = single(word("w", &symmetric, &order));
        assert!(mixed.canonicalize_with_limits(limits).unwrap().is_zero());
    }
}

#[test]
fn alternating_slots_split_ordinary_and_metric_dummy_classes() {
    let a = exchangeable("A", Down, 12, Negative);
    let b = TensorHead::unsymmetric("B", vec![Up; 6]);
    let c = TensorHead::unsymmetric("C", vec![Down; 6]);
    let g = TensorMetric::new("g");
    let word = |labels: [&str; 12]| {
        product([
            factor(&a, labels.map(|name| (name, Down))),
            factor(&b, ["a", "e", "b", "f", "d", "c"].map(|name| (name, Up))),
            factor(&c, ["i", "j", "k", "l", "m", "n"].map(|name| (name, Down))),
            g.contravariant("u", "k"),
            g.contravariant("v", "i"),
            g.contravariant("w", "l"),
            g.contravariant("x", "m"),
            g.contravariant("y", "j"),
            g.contravariant("z", "n"),
        ])
    };
    let mut labels = ["u", "a", "v", "b", "w", "c", "x", "d", "y", "e", "z", "f"];
    let natural = word(labels);
    labels.swap(2, 9);
    let reducer = TensorCanonicalizer::new(None, TensorLimits::unbounded().with_orbit_steps(26));
    assert!(
        !reducer
            .canonicalize(&single(natural.clone()))
            .unwrap()
            .is_zero()
    );
    assert!(
        reducer
            .canonicalize(&sum([(1, natural), (1, word(labels))]))
            .unwrap()
            .is_zero()
    );
}

#[test]
fn alternating_metric_partners_keep_riemann_and_graded_exchange_signs() {
    let form = exchangeable("A", Down, 12, Negative);
    let r = TensorHead::riemann("R");
    let mut wires: Vec<_> = (0..12).chain(0..12).collect();
    let word = |r: &TensorHead, wires: &[usize]| metric_pairing(&[&form, r, r, r], wires);
    let reducer = TensorCanonicalizer::new(None, TensorLimits::unbounded().with_orbit_steps(128));
    let natural = word(&r, &wires);
    let base = reducer.canonicalize(&single(natural.clone())).unwrap();
    assert!(!base.is_zero());
    wires.swap(13, 22);
    let swapped = word(&r, &wires);
    assert!(
        reducer
            .canonicalize(&sum([(1, natural), (1, swapped)]))
            .unwrap()
            .is_zero()
    );
    // The full antisymmetrization vanishes only after imposing Bianchi.
    assert!(reducer.reduce(&base).unwrap().is_zero());
    let odd = r.with_grading(Grading::Fermionic);
    assert!(
        reducer
            .canonicalize(&single(word(&odd, &wires)))
            .unwrap()
            .is_zero()
    );
}

#[test]
fn full_slot_symmetries_skip_the_entire_search() {
    let one_step = TensorCanonicalizer::new(None, TensorLimits::unbounded().with_orbit_steps(1));
    for n in [32, 128, 512] {
        for sign in [Positive, Negative] {
            let head = exchangeable("T", Down, n, sign);
            let names: Vec<_> = (0..n)
                .map(|i| Index::covariant(format!("a{i:03}")))
                .collect();
            let mut input = names.clone();
            input.rotate_left(1);
            let word = |indices| product([TensorFactor::new(head.clone(), indices).unwrap()]);
            let sorted = one_step.canonicalize(&single(word(input))).unwrap();
            assert_eq!(
                sorted,
                sum([(if sign == Negative { -1 } else { 1 }, word(names))])
            );
            let paired = metric_pairing(&[&head], &(0..n).map(|i| i / 2).collect::<Vec<_>>());
            let result = one_step.canonicalize(&single(paired)).unwrap();
            assert_eq!(result.is_zero(), sign == Negative);
        }
    }
}

#[test]
fn compact_alternating_presentation_requires_consistent_cycle_parity() {
    let head = |rank: usize, cycle_sign| {
        let mut transposition: Vec<_> = (0..rank).collect();
        transposition.swap(0, 1);
        let cycle: Vec<_> = (1..rank).chain([0]).collect();
        TensorHead::new(
            "A",
            vec![Down; rank],
            vec![
                SignedPermutation::new(transposition, Negative).unwrap(),
                SignedPermutation::new(cycle, cycle_sign).unwrap(),
            ],
        )
        .unwrap()
    };
    let value = |rank, cycle_sign| {
        let indices = (0..rank)
            .map(|i| Index::covariant(format!("a{i:04}")))
            .collect();
        single(product([TensorFactor::new(
            head(rank, cycle_sign),
            indices,
        )
        .unwrap()]))
    };
    let one_step = TensorCanonicalizer::new(None, TensorLimits::unbounded().with_orbit_steps(1));
    for (n, sign) in [(255, Positive), (1024, Negative)] {
        let input = value(n, sign);
        assert_eq!(one_step.canonicalize(&input).unwrap(), input);
    }
    assert!(canonical(&value(5, Negative)).is_zero());
}

#[test]
fn parallel_symbolic_odd_cancellation_retains_domain_and_free_indices() {
    let odd = TensorHead::unsymmetric("psi", vec![Down]).with_grading(Grading::Fermionic);
    let p = factor(&odd, [("p", Down)]);
    let q = factor(&odd, [("q", Down)]);
    let term = product([p.clone(), q.clone()]);
    let swapped = product([q, p]);
    let guarded = symrs::Expr::pow(symrs::Expr::symbol("x"), -1).unwrap();
    let sum = TensorSum::new((0..128).map(|i| {
        (
            guarded.clone(),
            if i % 2 == 0 {
                term.clone()
            } else {
                swapped.clone()
            },
        )
    }))
    .unwrap();
    let serial = TensorCanonicalizer::new(None, TensorLimits::unbounded().with_orbit_steps(1024));
    let expected = serial.canonicalize(&sum).unwrap();
    assert!(expected.is_zero());
    assert_eq!(expected.free_indices().len(), 2);
    assert_eq!(expected.domain_conditions().len(), 1);
    let engine = TensorCanonicalizer::default();
    assert_eq!(engine.canonicalize(&sum).unwrap(), expected);
    assert_eq!(
        engine.canonicalize_batch(&vec![sum; 32]).unwrap(),
        vec![expected; 32]
    );
}

#[test]
fn slot_cache_shares_equal_declarations_but_not_graded_exchanges() {
    use std::sync::Arc;

    let heads = |grading| vec![TensorHead::riemann("CacheR").with_grading(grading); 2];
    let even = heads(Grading::Bosonic);
    let odd = heads(Grading::Fermionic);
    let first = group::slot_group(&even).unwrap();
    let again =
        group::slot_group(&[TensorHead::riemann("Other"), TensorHead::riemann("Other")]).unwrap();
    assert!(Arc::ptr_eq(&first, &again));
    let distinct =
        group::slot_group(&[TensorHead::riemann("R"), TensorHead::riemann("W")]).unwrap();
    assert!(!Arc::ptr_eq(&first, &distinct));
    let signed = group::slot_group(&odd).unwrap();
    let swap = SignedPermutation::new([4, 5, 6, 7, 0, 1, 2, 3], Negative).unwrap();
    assert!(signed.contains(&swap));
    assert!(!first.contains(&swap));
}

#[test]
fn canonical_batches_preserve_budget_errors_and_cancellation() {
    let short = TensorCanonicalizer::new(None, TensorLimits::new(4, 2, 0));
    let r = TensorHead::riemann("R");
    let word = single(product([riemann(&r, ["a", "b", "c", "d"])]));
    let mut batch = vec![single(TensorProduct::default()); 64];
    assert_eq!(short.canonicalize_batch(&batch).unwrap(), batch);
    assert_eq!(short.canonicalize_batch(&batch[..3]).unwrap(), batch[..3]);
    let combined = TensorSum::new(batch.iter().flatten().cloned()).unwrap();
    assert!(matches!(
        short.canonicalize(&combined),
        Err(TensorError::LimitExceeded {
            resource: TensorLimit::OrbitSteps,
            ..
        })
    ));
    batch[5] = word;
    batch[6] = single(curvature_cycle(2, "i", 0, false));
    for i in [5, 6] {
        assert_eq!(
            short.canonicalize_batch(&batch[i..]).unwrap_err(),
            short.canonicalize(&batch[i]).unwrap_err()
        );
    }
    let token = symrs::CancellationToken::new();
    token.cancel();
    let cancelled = symrs::with_cancellation(&token, || short.canonicalize_batch(&batch));
    assert_eq!(
        cancelled,
        Err(TensorError::Cancelled(symrs::Cancelled::requested()))
    );
}

#[test]
fn curvature_sweep_matches_cold_search_and_serial_addition() {
    use std::time::{Duration, Instant};

    let r = TensorHead::riemann("Riemann");
    let w = TensorHead::riemann("Weyl");
    let ricci = rank_two("Ricci", Up, Positive);
    let mut heads = vec![r.clone(), r.clone(), w.clone(), ricci.clone()];
    heads.sort();
    let g = TensorMetric::new("g");
    let sweep: Vec<_> = (0..512)
        .map(|k| {
            // R_abcd R^cd_ef W^efa_g Ricci^bg, with explicit metric bridges.
            let names: Vec<_> = (0..12).map(|i| format!("p{k}_{i}")).collect();
            let name = |i: usize| names[i].as_str();
            let mut left = [0, 1, 2, 3];
            left[1..].rotate_left(k % 3);
            if k % 5 == 0 {
                left.swap(0, 1);
            }
            let mut factors = vec![
                riemann(&r, left.map(name)),
                riemann(&r, [4, 5, 6, 7].map(name)),
                riemann(&w, [8, 9, 10, 11].map(name)),
                factor(&ricci, [(name(1), Up), (name(11), Up)]),
            ];
            for (i, j) in [(2, 4), (3, 5), (6, 8), (7, 9), (0, 10)] {
                factors.push(g.contravariant(name(i), name(j)));
            }
            factors.rotate_left(k % 9);
            sum([((k + 1) as i64, TensorProduct::new(factors).unwrap())])
        })
        .collect();
    let engine = TensorCanonicalizer::default();
    let serial = TensorCanonicalizer::new(None, TensorLimits::unbounded().with_relation_steps(0));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for n in [64, 256, 512] {
        let inputs = &sweep[..n];
        let mut cold = Duration::ZERO;
        let expected: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(i, input)| {
                let evicted = group::evict_slot_group(&heads);
                assert!(
                    i == 0 || evicted,
                    "cold input did not populate the shared cache"
                );
                let now = Instant::now();
                let result = canonical(input);
                cold += now.elapsed();
                result
            })
            .collect();
        assert!(expected.iter().all(|sum| !sum.is_zero()));
        let snapshot = group::slot_group(&heads).unwrap();
        let start = Instant::now();
        let warm: Vec<_> = inputs.iter().map(canonical).collect();
        let serial_time = start.elapsed();
        assert_eq!(warm, expected);
        let start = Instant::now();
        let batch = pool.install(|| engine.canonicalize_batch(inputs)).unwrap();
        let batch_time = start.elapsed();
        assert_eq!(batch, expected);
        assert!(std::sync::Arc::ptr_eq(
            &snapshot,
            &group::slot_group(&heads).unwrap()
        ));
        let combined = TensorSum::new(inputs.iter().flatten().cloned()).unwrap();
        let start = Instant::now();
        let reference = serial.canonicalize(&combined).unwrap();
        let serial_sum = start.elapsed();
        assert!(!reference.is_zero());
        let start = Instant::now();
        let parallel = pool.install(|| engine.canonicalize(&combined)).unwrap();
        let parallel_sum = start.elapsed();
        assert_eq!(parallel, reference);
        eprintln!(
            "{n} contractions: cold {cold:?}, warm {serial_time:?}, batch {batch_time:?}; combined: serial {serial_sum:?}, parallel {parallel_sum:?}"
        );
    }
}

#[test]
fn symbolic_coefficients_are_reduced_by_exact_rational_tensor_relations() {
    use symrs::Expr;
    let x = Expr::symbol("x");
    let weight = Expr::add([x.clone(), Expr::integer(1)]);
    let a = rank_two("A", Down, Negative);
    let ab = product([factor(&a, [("a", Down), ("b", Down)])]);
    let ba = product([factor(&a, [("b", Down), ("a", Down)])]);
    let zero = TensorSum::new([(weight.clone(), ab.clone()), (weight.clone(), ba)]).unwrap();
    assert!(zero.canonicalize().unwrap().is_zero());
    let r = TensorHead::riemann("R");
    let cyclic = TensorSum::new([
        (weight.clone(), product([riemann(&r, ["a", "b", "c", "d"])])),
        (weight.clone(), product([riemann(&r, ["a", "c", "d", "b"])])),
        (weight, product([riemann(&r, ["a", "d", "b", "c"])])),
    ])
    .unwrap();
    assert!(cyclic.canonicalize().unwrap().is_zero());
    let reciprocal = Expr::pow(x, -1).unwrap();
    let guarded = TensorSum::new([(reciprocal.clone(), ab)]).unwrap();
    assert_eq!(guarded.terms().next().unwrap().0, &reciprocal);
}

#[test]
fn quadratic_curvature_bianchi_cancels_before_four_dimensional_schouten_orbits() {
    let r = TensorHead::riemann("R");
    let g = rank_two("g", Up, Positive);
    let [ae, bf, cg, dh] = [["a", "e"], ["b", "f"], ["c", "g"], ["d", "h"]]
        .map(|pair| factor(&g, pair.map(|name| (name, Up))));
    let make = |indices| {
        product([
            riemann(&r, ["a", "b", "c", "d"]),
            riemann(&r, indices),
            ae.clone(),
            bf.clone(),
            cg.clone(),
            dh.clone(),
        ])
    };
    let invariant = sum([
        (2, make(["e", "g", "f", "h"])),
        (-1, make(["e", "f", "g", "h"])),
    ]);
    assert!(dimension(4).reduce(&invariant).unwrap().is_zero());
}

#[test]
fn two_dimensional_curvature_pair_space_has_rank_one() {
    let r = TensorHead::riemann("R");
    let make = |first, second| product([riemann(&r, first), riemann(&r, second)]);
    let invariant = sum([
        (1, make(["a", "b", "c", "d"], ["e", "f", "g", "h"])),
        (-1, make(["a", "b", "e", "f"], ["c", "d", "g", "h"])),
    ]);
    assert!(!invariant.canonicalize().unwrap().is_zero());
    assert!(dimension(2).reduce(&invariant).unwrap().is_zero());
}

#[test]
fn covariant_three_form_vanishes_only_in_dimension_two() {
    let f = TensorHead::new(
        "F",
        vec![Down; 3],
        vec![
            SignedPermutation::new([1, 0, 2], Negative).unwrap(),
            SignedPermutation::new([0, 2, 1], Negative).unwrap(),
        ],
    )
    .unwrap();
    let form = single(product([factor(
        &f,
        [("a", Down), ("b", Down), ("c", Down)],
    )]));
    let derivative = CovariantExpr::from(form)
        .differentiate(CovariantDerivative::new(Index::covariant("d")))
        .unwrap();
    assert!(!derivative.canonicalize().unwrap().is_zero());
    let reduced = derivative
        .canonicalize_in_dimension(NonZeroUsize::new(2).unwrap())
        .unwrap();
    assert!(reduced.is_zero());
    assert_eq!(reduced.free_indices(), derivative.free_indices());
}

#[test]
fn inverse_metric_raises_a_covector_and_is_parallel() {
    let g = TensorMetric::new("g");
    let v = TensorHead::unsymmetric("v", vec![Down]);
    let covector = product([factor(&v, [("a", Down)])]);
    assert_eq!(
        g.raise(&covector, "a").unwrap().free_indices(),
        vec![Index::contravariant("a")]
    );
    let inverse = CovariantExpr::from(single(product([g.contravariant("a", "b")])));
    assert!(
        inverse
            .differentiate(CovariantDerivative::new(Index::covariant("c")))
            .unwrap()
            .is_zero()
    );
}

#[test]
fn only_the_native_identity_traces_to_the_dimension() {
    let trace = single(product([TensorMetric::identity("a", "a")]));
    assert_eq!(
        dimension(3).reduce(&trace).unwrap(),
        sum([(3, TensorProduct::default())])
    );
    let ordinary = TensorHead::unsymmetric("δ", vec![Up, Down]);
    let generic = single(product([factor(&ordinary, [("a", Up), ("a", Down)])]));
    let reduced = dimension(3).reduce(&generic).unwrap();
    assert_eq!(
        reduced.terms().next().unwrap().1.factors()[0].head(),
        &ordinary
    );
}

#[test]
fn symmetric_and_antisymmetric_contractions_cancel_by_a_negative_stabilizer() {
    let symmetric = rank_two("S", Up, Positive);
    let antisymmetric = rank_two("A", Down, Negative);
    let value = single(product([
        factor(&symmetric, [("i", Up), ("j", Up)]),
        factor(&antisymmetric, [("i", Down), ("j", Down)]),
    ]));
    assert!(canonical(&value).is_zero());
}

#[test]
fn contracting_a_riemann_pair_with_a_symmetric_tensor_cancels() {
    let curvature = TensorHead::riemann("R");
    let symmetric = rank_two("S", Up, Positive);
    let value = single(product([
        riemann(&curvature, ["i", "j", "a", "b"]),
        factor(&symmetric, [("i", Up), ("j", Up)]),
    ]));
    let result = canonical(&value);
    assert!(result.is_zero());
    assert_eq!(
        result.free_indices(),
        &[Index::covariant("a"), Index::covariant("b")]
    );
}

#[test]
fn arbitrary_signed_generators_compose_and_detect_inconsistent_signs() {
    let rotation = SignedPermutation::new([1, 2, 3, 0], Negative).unwrap();
    let tensor = TensorHead::new("T", vec![Down; 4], vec![rotation.clone()]).unwrap();
    let rotated = product([riemann(&tensor, ["b", "c", "d", "a"])]);
    let base = product([riemann(&tensor, ["a", "b", "c", "d"])]);
    assert!(canonical(&sum([(1, base), (1, rotated)])).is_zero());

    let inconsistent = SignedPermutation::new([1, 2, 3, 0], Positive).unwrap();
    let zero = TensorHead::new("T", vec![Down; 4], vec![rotation, inconsistent]).unwrap();
    assert!(canonical(&single(product([riemann(&zero, ["a", "b", "c", "d"])]))).is_zero());
}

#[test]
fn dummy_renaming_and_commuting_factor_order_preserve_contraction_graphs() {
    let lower = TensorHead::unsymmetric("u", vec![Down]);
    let other = TensorHead::unsymmetric("v", vec![Down]);
    let mixed = TensorHead::unsymmetric("A", vec![Down, Up]);
    let build = |names: [&str; 2], reversed: bool, crossed: bool| {
        let [i, j] = names;
        let mut factors = [
            factor(&mixed, [("a", Down), (i, Up)]),
            factor(&lower, [(if crossed { j } else { i }, Down)]),
            factor(&mixed, [("b", Down), (j, Up)]),
            factor(&other, [(if crossed { i } else { j }, Down)]),
        ];
        if reversed {
            factors.reverse();
        }
        product(factors)
    };
    let left = single(build(["i", "j"], false, false));
    let right = single(build(["k", "l"], true, false));
    let different = single(build(["i", "j"], false, true));
    let normalized = canonical(&left);
    assert_eq!(normalized, canonical(&right));
    assert_ne!(normalized, canonical(&different));
    assert_eq!(canonical(&normalized), normalized);
}

#[test]
fn first_bianchi_straightens_every_ordering_with_exact_rational_coefficients() {
    let curvature = TensorHead::riemann("R");
    let canonicalizer = TensorCanonicalizer::default();
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                if a == b || a == c || b == c {
                    continue;
                }
                let d = 6 - a - b - c;
                let [a, b, c, d] = [a, b, c, d].map(|i| ["a", "b", "c", "d"][i]);
                let tensor_sum = TensorSum::new([
                    (
                        BigRational::new(1.into(), 7.into()),
                        product([riemann(&curvature, [a, b, c, d])]),
                    ),
                    (
                        BigRational::new(1.into(), 7.into()),
                        product([riemann(&curvature, [a, c, d, b])]),
                    ),
                    (
                        BigRational::new(1.into(), 7.into()),
                        product([riemann(&curvature, [a, d, b, c])]),
                    ),
                ])
                .unwrap();
                assert!(!canonicalizer.canonicalize(&tensor_sum).unwrap().is_zero());
                let zero = tensor_sum.canonicalize().unwrap();
                assert!(zero.is_zero());
                assert_eq!(zero.free_indices(), tensor_sum.free_indices());
            }
        }
    }
    let normal = canonicalizer
        .reduce(&single(product([riemann(
            &curvature,
            ["a", "d", "b", "c"],
        )])))
        .unwrap();
    assert_eq!(normal.terms().len(), 2);
    assert_eq!(canonicalizer.reduce(&normal).unwrap(), normal);
}

#[test]
fn fixed_dimension_schouten_straightens_three_slots_across_factors() {
    let u = TensorHead::unsymmetric("u", vec![Down]);
    let v = TensorHead::unsymmetric("v", vec![Down]);
    let w = TensorHead::unsymmetric("w", vec![Down]);
    let p = |[a, b, c]: [&str; 3]| {
        product([
            factor(&u, [(a, Down)]),
            factor(&v, [(b, Down)]),
            factor(&w, [(c, Down)]),
        ])
    };
    let value = sum([
        (1, p(["a", "b", "c"])),
        (-1, p(["a", "c", "b"])),
        (-1, p(["b", "a", "c"])),
        (1, p(["b", "c", "a"])),
        (1, p(["c", "a", "b"])),
        (-1, p(["c", "b", "a"])),
    ]);
    let plane = dimension(2);
    assert!(plane.reduce(&value).unwrap().is_zero());
    assert!(!dimension(3).reduce(&value).unwrap().is_zero());
    let normal = plane.reduce(&single(p(["c", "b", "a"]))).unwrap();
    assert_eq!(normal.terms().len(), 5);
    assert_eq!(plane.reduce(&normal).unwrap(), normal);
}

#[test]
fn schouten_can_permute_dummy_endpoints_of_equal_variance() {
    let a = TensorHead::unsymmetric("A", vec![Up, Down]);
    let b = TensorHead::unsymmetric("B", vec![Up, Down]);
    let connected = product([
        factor(&a, [("i", Up), ("j", Down)]),
        factor(&b, [("j", Up), ("i", Down)]),
    ]);
    let split = product([
        factor(&a, [("i", Up), ("i", Down)]),
        factor(&b, [("j", Up), ("j", Down)]),
    ]);
    let difference = sum([(1, connected), (-1, split)]);
    assert!(!canonical(&difference).is_zero());
    assert!(dimension(1).reduce(&difference).unwrap().is_zero());
    assert!(!dimension(2).reduce(&difference).unwrap().is_zero());
}

#[test]
fn metric_raising_and_lowering_are_inverse_and_preserve_other_bindings() {
    let metric = TensorMetric::new("g");
    let h = TensorMetric::new("h");
    let base = TensorHead::unsymmetric("T", vec![Down, Up, Down]);
    let original = product([factor(&base, [("a", Down), ("0", Up), ("0", Down)])]);
    let raised = metric.raise(&original, "a").unwrap();
    assert_eq!(raised.free_indices(), vec![Index::contravariant("a")]);
    let lowered = metric.lower(&raised, "a").unwrap();
    assert_eq!(
        canonical(&single(lowered)),
        canonical(&single(original.clone()))
    );
    assert_ne!(
        canonical(&single(h.lower(&raised, "a").unwrap())),
        canonical(&single(original))
    );
    assert!(matches!(
        metric.raise(&raised, "a"),
        Err(TensorError::MetricTarget { .. })
    ));
    assert!(matches!(
        metric.raise(&raised, "0"),
        Err(TensorError::MetricTarget { .. })
    ));
}

#[test]
fn explicit_metric_swaps_dummy_endpoints_and_inverses_produce_delta() {
    let metric = TensorMetric::new("g");
    let t = TensorHead::unsymmetric("T", vec![Up, Up]);
    let direct = product([
        metric.covariant("i", "j"),
        factor(&t, [("i", Up), ("j", Up)]),
    ]);
    let exchanged = product([
        metric.covariant("i", "j"),
        factor(&t, [("j", Up), ("i", Up)]),
    ]);
    assert_eq!(canonical(&single(direct)), canonical(&single(exchanged)));

    let inverse_product = product([metric.covariant("a", "i"), metric.contravariant("b", "i")]);
    assert_eq!(
        canonical(&single(inverse_product)),
        canonical(&single(product([TensorMetric::identity("b", "a")])))
    );
    let trace = single(product([
        metric.covariant("i", "j"),
        metric.contravariant("i", "j"),
    ]));
    assert_eq!(
        canonical(&trace),
        canonical(&single(product([TensorMetric::identity("k", "k")])))
    );
    assert_eq!(
        dimension(4).canonicalize(&trace).unwrap(),
        sum([(4, TensorProduct::default())])
    );
}

#[test]
fn public_construction_rejects_malformed_slots_contractions_and_sums() {
    assert!(matches!(
        SignedPermutation::new([0, 0], Positive),
        Err(TensorError::InvalidPermutation(_))
    ));
    let swap = SignedPermutation::new([1, 0], Positive).unwrap();
    assert_eq!(
        TensorHead::new("T", vec![Down, Up], vec![swap.clone()]),
        Err(TensorError::GeneratorVariance { slot: 0 })
    );
    assert_eq!(
        TensorHead::new("T", vec![Down], vec![swap]),
        Err(TensorError::GeneratorRank {
            expected: 1,
            actual: 2
        })
    );
    let t = TensorHead::unsymmetric("T", vec![Down]);
    assert_eq!(
        TensorFactor::new(t.clone(), vec![Index::contravariant("i")]),
        Err(TensorError::FactorVariance { slot: 0 })
    );
    let first = factor(&t, [("i", Down)]);
    let next = factor(&t, [("j", Down)]);
    assert!(matches!(
        TensorProduct::new(vec![first.clone(), first.clone()]),
        Err(TensorError::InvalidContraction { .. })
    ));
    assert_eq!(
        TensorSum::new([
            (BigRational::one(), product([first])),
            (BigRational::zero(), product([next]))
        ]),
        Err(TensorError::FreeIndexMismatch)
    );
}

#[test]
fn reduction_and_slot_groups_honor_cancellation_scopes() {
    let r = TensorHead::riemann("R");
    let value = single(product([riemann(&r, ["a", "b", "c", "d"])]));
    let token = symrs::CancellationToken::new();
    token.cancel();
    symrs::with_cancellation(&token, || {
        let cancelled = TensorError::Cancelled(symrs::Cancelled::requested());
        assert_eq!(
            SignedPermutationGroup::new(4, r.generators()).unwrap_err(),
            cancelled
        );
        assert_eq!(
            TensorCanonicalizer::default().canonicalize(&value),
            Err(cancelled.clone())
        );
        assert_eq!(
            value.canonicalize_with_limits(TensorLimits::unbounded()),
            Err(cancelled)
        );
    });
    let timed_out = symrs::with_timeout(std::time::Duration::ZERO, || dimension(3).reduce(&value));
    assert_eq!(
        timed_out,
        Err(TensorError::Cancelled(symrs::Cancelled::timeout()))
    );
    assert!(!value.canonicalize().unwrap().is_zero());
}

#[test]
fn unbounded_limits_do_not_disable_storage_checks() {
    const LIMITS: TensorLimits = TensorLimits::unbounded();
    assert_eq!(TensorLimits::default(), LIMITS);
    assert_eq!(
        LIMITS,
        TensorLimits::new(usize::MAX, usize::MAX, usize::MAX)
    );
    assert_eq!(
        YoungTableau::standard_with_limits(&[usize::MAX], LIMITS),
        Err(TensorError::SizeOverflow)
    );
    assert_eq!(
        SignedPermutationGroup::new(usize::MAX, &[]).unwrap_err(),
        TensorError::SizeOverflow
    );
    assert_eq!(YoungTableau::standard(&[128]).unwrap()[0].rank(), 128);
}

#[test]
fn limits_report_the_exhausted_phase_without_a_partial_result() {
    let r = TensorHead::riemann("R");
    let value = single(product([riemann(&r, ["a", "b", "c", "d"])]));
    let small = TensorCanonicalizer::new(None, TensorLimits::new(3, 100, 100));
    let short = TensorCanonicalizer::new(None, TensorLimits::new(10, 2, 100));
    assert_eq!(
        small.canonicalize(&value),
        Err(TensorError::LimitExceeded {
            resource: TensorLimit::MonomialSize,
            limit: 3
        })
    );
    assert_eq!(
        short.canonicalize(&value),
        Err(TensorError::LimitExceeded {
            resource: TensorLimit::OrbitSteps,
            limit: 2
        })
    );
    assert_eq!(
        value.canonicalize_with_limits(TensorLimits::new(10, 10_000, 2)),
        Err(TensorError::LimitExceeded {
            resource: TensorLimit::RelationSteps,
            limit: 2
        })
    );
}

#[test]
fn free_factor_orbits_minimize_independently_under_a_small_budget() {
    let t = rank_two("A", Down, Negative);
    let inputs = [
        ["b", "a"],
        ["d", "c"],
        ["f", "e"],
        ["h", "g"],
        ["j", "i"],
        ["l", "k"],
    ];
    let build = |names: [[&str; 2]; 6]| {
        single(product(
            names.map(|pair| factor(&t, pair.map(|name| (name, Down)))),
        ))
    };
    let budget = TensorCanonicalizer::new(None, TensorLimits::new(12, 13, 0));
    let normalized = budget.canonicalize(&build(inputs)).unwrap();
    let reversed = [
        inputs[5], inputs[4], inputs[3], inputs[2], inputs[1], inputs[0],
    ];
    assert_eq!(normalized, budget.canonicalize(&build(reversed)).unwrap());
    let (coefficient, _) = normalized.terms().next().unwrap();
    assert_eq!(coefficient, &BigRational::one());
}

#[test]
fn raw_rational_coefficients_are_validated_and_reduced_at_entry() {
    let scalar = TensorProduct::default();
    assert_eq!(
        TensorSum::new([(BigRational::new_raw(1.into(), 0.into()), scalar.clone())]),
        Err(TensorError::ZeroDenominator),
    );
    let raw =
        TensorSum::new([(BigRational::new_raw(4.into(), (-2).into()), scalar.clone())]).unwrap();
    assert_eq!(raw, sum([(-2, scalar)]));
}

#[test]
fn multiplying_products_avoids_dummy_capture_and_contracts_free_indices() {
    let t = TensorHead::unsymmetric("T", vec![Up, Down, Down]);
    let a = TensorHead::unsymmetric("A", vec![Up, Down, Up]);
    let lhs = product([factor(&t, [("i", Up), ("i", Down), ("k", Down)])]);
    let rhs = product([factor(&a, [("i", Up), ("i", Down), ("k", Up)])]);
    let lhs_canonical = canonical(&single(lhs.clone()));
    let rhs_canonical = canonical(&single(rhs.clone()));
    let (_, lhs_canonical) = lhs_canonical.terms().next().unwrap();
    let (_, rhs_canonical) = rhs_canonical.terms().next().unwrap();
    let expected = single(product([
        factor(&t, [("a", Up), ("a", Down), ("c", Down)]),
        factor(&a, [("b", Up), ("b", Down), ("c", Up)]),
    ]));
    assert_eq!(
        canonical(&single(lhs.multiply(&rhs).unwrap())),
        canonical(&expected)
    );
    assert_eq!(
        canonical(&single(lhs_canonical.multiply(rhs_canonical).unwrap())),
        canonical(&expected)
    );
    assert!(matches!(
        lhs.multiply(&lhs),
        Err(TensorError::InvalidContraction { .. })
    ));
}

#[test]
fn schouten_straightens_an_explicit_delta_trace_to_a_smaller_product() {
    let t = TensorHead::unsymmetric("z", vec![Up, Down]);
    let expanded = single(product([
        TensorMetric::identity("a", "b"),
        factor(&t, [("i", Up), ("i", Down)]),
    ]));
    let smaller = single(product([factor(&t, [("a", Up), ("b", Down)])]));
    let line = dimension(1);
    assert_eq!(
        line.reduce(&expanded).unwrap(),
        line.reduce(&smaller).unwrap()
    );
    assert_ne!(canonical(&expanded), canonical(&smaller));
}

#[test]
fn cubic_and_quartic_curvature_cycles_have_exact_signed_normal_forms() {
    let canonicalizer = TensorCanonicalizer::default();
    for power in [3, 4] {
        let original = curvature_cycle(power, "original", 0, false);
        let reexpression = curvature_cycle(power, "renamed", 0, true);
        let normalized = canonicalizer
            .canonicalize(&single(original.clone()))
            .unwrap();
        assert!(!normalized.is_zero(), "R^{power} must not vanish");
        assert!(
            canonicalizer
                .canonicalize(&sum([(1, original.clone()), (1, reexpression)]))
                .unwrap()
                .is_zero()
        );
        assert_eq!(canonicalizer.canonicalize(&normalized).unwrap(), normalized);
        assert!(
            !canonicalizer
                .reduce(&single(original.clone()))
                .unwrap()
                .is_zero()
        );
        let bianchi = sum([
            (1, original),
            (1, curvature_cycle(power, "rotated", 1, false)),
            (1, curvature_cycle(power, "rotated", 2, false)),
        ]);
        assert!(!canonicalizer.canonicalize(&bianchi).unwrap().is_zero());
        assert!(canonicalizer.reduce(&bianchi).unwrap().is_zero());
    }
}

#[test]
fn a_disconnected_odd_stabilizer_annihilates_large_curvature_products() {
    let r = TensorHead::riemann("R");
    let g = TensorMetric::new("g");
    let zero = product([riemann(&r, ["a", "b", "x", "y"]), g.contravariant("x", "y")]);
    for power in [3, 4] {
        let value = single(
            curvature_cycle(power, "cycle", 0, false)
                .multiply(&zero)
                .unwrap(),
        );
        let short = TensorCanonicalizer::new(None, TensorLimits::new(64, 5_000, 0));
        let reduced = short.canonicalize(&value).unwrap();
        assert!(reduced.is_zero());
        assert_eq!(
            reduced.free_indices(),
            &[Index::covariant("a"), Index::covariant("b")]
        );
    }
}

#[test]
fn metric_edges_keep_their_species_alongside_ordinary_and_free_indices() {
    let t = TensorHead::unsymmetric("T", vec![Down; 6]);
    let v = TensorHead::unsymmetric("v", vec![Up]);
    let g = TensorMetric::new("G");
    let h = TensorMetric::new("h");
    let build = |g_edge: [&str; 2], h_edge: [&str; 2], reverse: bool| {
        let mut factors = [
            factor(&t, ["a", "b", "c", "d", "e", "t"].map(|name| (name, Down))),
            factor(&v, [("e", Up)]),
            g.contravariant("t", "z"),
            g.contravariant(g_edge[0], g_edge[1]),
            h.contravariant(h_edge[0], h_edge[1]),
        ];
        if reverse {
            factors.reverse();
        }
        canonical(&single(product(factors)))
    };
    let value = build(["a", "b"], ["c", "d"], false);
    assert_eq!(value, build(["b", "a"], ["d", "c"], true));
    assert_ne!(value, build(["c", "d"], ["a", "b"], false));
    assert_eq!(value.free_indices(), &[Index::contravariant("z")]);
    assert_eq!(value, canonical(&value));
}

#[test]
fn fermionic_factors_follow_koszul_signs_in_free_and_dummy_products() {
    let psi = TensorHead::unsymmetric("psi", vec![Up]).with_grading(Grading::Fermionic);
    let chi = TensorHead::unsymmetric("chi", vec![Down]).with_grading(Grading::Fermionic);
    let p = factor(&psi, [("a", Up)]);
    let q = factor(&chi, [("b", Down)]);
    let r = factor(&psi, [("c", Up)]);
    let scalar = TensorHead::unsymmetric("scalar", Vec::new());
    assert_eq!(scalar.grading(), Grading::Bosonic);
    let s = factor(&scalar, []);
    assert!(
        canonical(&sum([
            (1, product([p.clone(), s.clone(), q.clone(), r.clone()])),
            (-1, product([r.clone(), p, q.clone(), s])),
        ]))
        .is_zero()
    );
    assert!(
        canonical(&sum([
            (1, product([r.clone(), q.clone()])),
            (1, product([q, r])),
        ]))
        .is_zero()
    );
    assert!(
        canonical(&sum([
            (
                1,
                product([factor(&chi, [("x", Down)]), factor(&psi, [("x", Up)])])
            ),
            (
                1,
                product([factor(&psi, [("y", Up)]), factor(&chi, [("y", Down)])])
            ),
        ]))
        .is_zero()
    );
}

#[test]
fn an_odd_scalar_square_vanishes_even_with_other_contractions() {
    let theta = TensorHead::unsymmetric("theta", Vec::new()).with_grading(Grading::Fermionic);
    let odd = factor(&theta, []);
    assert!(canonical(&single(product([odd.clone(), odd.clone()]))).is_zero());
    let identity = TensorMetric::identity("a", "a");
    assert!(
        single(product([odd.clone(), identity, odd]))
            .canonicalize()
            .unwrap()
            .is_zero()
    );
}

#[test]
fn a_fermionic_vector_square_tests_the_parity_of_its_contraction() {
    let psi = TensorHead::unsymmetric("psi", vec![Up]).with_grading(Grading::Fermionic);
    let pa = factor(&psi, [("a", Up)]);
    let pb = factor(&psi, [("b", Up)]);
    let metric = TensorMetric::new("g").covariant("a", "b");
    assert!(canonical(&single(product([pa.clone(), metric, pb.clone()]))).is_zero());
    let skew = factor(&rank_two("F", Down, Negative), [("a", Down), ("b", Down)]);
    let left = product([pa.clone(), skew.clone(), pb.clone()]);
    let right = product([pb, skew, pa]);
    let normal = single(left.clone()).canonicalize().unwrap();
    assert!(!normal.is_zero());
    assert_eq!(normal.canonicalize().unwrap(), normal);
    assert!(
        sum([(1, left), (1, right)])
            .canonicalize()
            .unwrap()
            .is_zero()
    );
}

#[test]
fn odd_factor_orientation_is_preserved_when_metric_bridges_are_restored() {
    let psi = TensorHead::unsymmetric("psi", vec![Down]).with_grading(Grading::Fermionic);
    let form = rank_two("F", Down, Negative);
    let g = TensorMetric::new("g");
    let build = |names: [&str; 4], swapped| {
        let [a, b, i, j] = names;
        let mut spinors = [factor(&psi, [(i, Down)]), factor(&psi, [(j, Down)])];
        if swapped {
            spinors.swap(0, 1);
        }
        let [first, second] = spinors;
        product([
            first,
            g.contravariant(a, i),
            factor(&form, [(a, Down), (b, Down)]),
            g.contravariant(b, j),
            second,
        ])
    };
    let value = single(build(["a", "b", "i", "j"], false));
    let normal = value.canonicalize().unwrap();
    assert!(!normal.is_zero());
    assert_eq!(normal.canonicalize().unwrap(), normal);
    assert_eq!(
        normal,
        single(build(["x", "y", "p", "q"], false))
            .canonicalize()
            .unwrap()
    );
    assert!(
        sum([
            (1, build(["a", "b", "i", "j"], false)),
            (1, build(["x", "y", "p", "q"], true))
        ])
        .canonicalize()
        .unwrap()
        .is_zero()
    );
}

fn curvature_cycle(
    power: usize,
    namespace: &str,
    bianchi_rotation: usize,
    reverse: bool,
) -> TensorProduct {
    let r = TensorHead::riemann("R");
    let g = TensorMetric::new("g");
    let labels: Vec<_> = (0..4 * power)
        .map(|id| format!("{namespace}{id}"))
        .collect();
    let mut factors = Vec::new();
    for node in 0..power {
        let mut names = std::array::from_fn(|slot| labels[4 * node + slot].as_str());
        if node == 0 {
            names[1..].rotate_left(bianchi_rotation);
            if reverse {
                names.swap(0, 1);
            }
        }
        factors.push(riemann(&r, names));
        let next = (node + 1) % power;
        for lane in 0..2 {
            let end = &labels[4 * node + lane + 2];
            let start = &labels[4 * next + lane];
            factors.push(if reverse {
                g.contravariant(start, end)
            } else {
                g.contravariant(end, start)
            });
        }
    }
    if reverse {
        factors.reverse();
    }
    TensorProduct::new(factors).unwrap()
}

fn rank_two(name: &str, variance: Variance, sign: Sign) -> TensorHead {
    TensorHead::new(
        name,
        vec![variance; 2],
        vec![SignedPermutation::new([1, 0], sign).unwrap()],
    )
    .unwrap()
}

fn factor<const N: usize>(head: &TensorHead, indices: [(&str, Variance); N]) -> TensorFactor {
    TensorFactor::new(
        head.clone(),
        indices
            .into_iter()
            .map(|(label, variance)| Index::new(label, variance))
            .collect(),
    )
    .unwrap()
}

fn riemann(head: &TensorHead, indices: [&str; 4]) -> TensorFactor {
    factor(head, indices.map(|label| (label, Down)))
}

fn product<const N: usize>(factors: [TensorFactor; N]) -> TensorProduct {
    TensorProduct::new(factors.into()).unwrap()
}

fn sum<const N: usize>(terms: [(i64, TensorProduct); N]) -> TensorSum {
    TensorSum::new(
        terms
            .into_iter()
            .map(|(n, product)| (BigRational::from_integer(n.into()), product)),
    )
    .unwrap()
}

fn single(product: TensorProduct) -> TensorSum {
    sum([(1, product)])
}

fn canonical(sum: &TensorSum) -> TensorSum {
    TensorCanonicalizer::default().canonicalize(sum).unwrap()
}

fn dimension(dimension: usize) -> TensorCanonicalizer {
    TensorCanonicalizer::new(NonZeroUsize::new(dimension), TensorLimits::default())
}

#[test]
fn tensor_sum_into_iterator_yields_terms_by_ref_and_value() {
    let metric = rank_two("g", Down, Sign::Positive);
    let other = rank_two("h", Down, Sign::Positive);
    let p1 = product([factor(&metric, [("a", Down), ("b", Down)])]);
    let p2 = product([factor(&other, [("a", Down), ("b", Down)])]);
    let s = sum([(2, p1.clone()), (-3, p2.clone())]);
    let by_ref: Vec<_> = (&s)
        .into_iter()
        .map(|(c, p)| (c.clone(), p.clone()))
        .collect();
    let by_val: Vec<_> = s.into_iter().collect();
    assert_eq!(by_ref, by_val);
    assert_eq!(by_val.len(), 2);
}

#[test]
fn closed_metric_components_contract_before_orbit_search() {
    use symrs::Expr;
    let g = TensorMetric::new("g");
    let d = Expr::symbol("d");
    for power in [1, 3, 6, 12, 24] {
        let mut factors = Vec::new();
        for i in 0..power {
            let (a, b) = (format!("a{i}"), format!("b{i}"));
            factors.extend([g.covariant(&a, &b), g.contravariant(&b, &a)]);
        }
        let value = single(TensorProduct::new(factors).unwrap());
        let limits = TensorLimits::default().with_orbit_steps(1);
        let fixed = TensorCanonicalizer::new(NonZeroUsize::new(4), limits);
        let unresolved = value.canonicalize_with_limits(limits).unwrap();
        assert_eq!(
            unresolved.terms().next().unwrap().1.factors().len(),
            power as usize
        );
        assert_eq!(
            unresolved.canonicalize_with_limits(limits).unwrap(),
            unresolved
        );
        let result = fixed.reduce(&value).unwrap();
        assert_eq!(result, sum([(4i64.pow(power), TensorProduct::default())]));
        let formal = TensorSum::<Expr>::from(value)
            .canonicalize_with_symbolic_dimension(&d, limits)
            .unwrap();
        assert_eq!(
            formal.terms().next().unwrap().0,
            &Expr::pow(d.clone(), power).unwrap()
        );
        assert!(formal.terms().next().unwrap().1.factors().is_empty());
    }
    let trace = single(product([TensorMetric::identity("i", "i")]));
    assert_eq!(
        TensorSum::<Expr>::from(trace)
            .canonicalize_with_symbolic_dimension(&d, TensorLimits::default())
            .unwrap()
            .terms()
            .next()
            .unwrap()
            .0,
        &d
    );
}

#[test]
fn formal_trace_preserves_previous_and_new_domain_restrictions() {
    use symrs::Expr;
    let d = Expr::symbol("d");
    let scale = Expr::pow(Expr::symbol("x"), -1).unwrap();
    let trace = product([TensorMetric::identity("i", "i")]);
    let zero = Expr::mul([scale.clone(), Expr::integer(0)]);
    let input = TensorSum::new([(zero, trace.clone()), (Expr::integer(1), trace)]).unwrap();
    let formal = Expr::pow(d, -1).unwrap();
    let limits = TensorLimits::default();
    let result = input
        .canonicalize_with_symbolic_dimension(&formal, limits)
        .unwrap();
    assert_eq!(
        result.domain_conditions(),
        Expr::mul([scale, formal.clone()]).domain_conditions()
    );
    assert_eq!(result.terms().next().unwrap().0, &formal);
    assert_eq!(
        result
            .canonicalize_with_symbolic_dimension(&formal, limits)
            .unwrap(),
        result
    );
}

#[test]
fn graded_disconnected_components_preserve_sign_and_detect_odd_stabilizers() {
    let psi = TensorHead::unsymmetric("psi", vec![Down]).with_grading(Grading::Fermionic);
    let t = TensorHead::unsymmetric("t", vec![Up]);
    let u = TensorHead::unsymmetric("u", vec![Up]);
    let x = factor(&psi, [("i", Down)]);
    let y = factor(&psi, [("j", Down)]);
    let a = factor(&t, [("i", Up)]);
    let b = factor(&u, [("j", Up)]);
    let separate = product([a.clone(), x.clone(), b.clone(), y.clone()]);
    let shuffled = product([a.clone(), b, y.clone(), x.clone()]);
    let normal = canonical(&single(separate.clone()));
    assert!(!normal.is_zero());
    assert_eq!(canonical(&normal), normal);
    assert!(canonical(&sum([(1, separate), (1, shuffled)])).is_zero());
    let square = product([a, x, y, factor(&t, [("j", Up)])]);
    assert!(canonical(&single(square)).is_zero());
}

#[test]
fn fourth_lovelock_input_order() {
    let initial = lovelock(4, Delta::PairedVariation);
    assert_eq!(initial.terms().len(), 2202);
    let reduced = initial.canonicalize().unwrap();
    assert_eq!(reduced.terms().len(), 120);
    let limits = TensorLimits::default()
        .with_orbit_steps(25_000)
        .with_relation_steps(25_000);
    for d in [8, 5] {
        let canonicalizer = TensorCanonicalizer::new(NonZeroUsize::new(d), limits);
        for value in [&initial, &reduced] {
            assert!(canonicalizer.reduce(value).unwrap().is_zero());
        }
    }
    assert!(!dimension(9).reduce(&reduced).unwrap().is_zero());
}

enum Delta {
    TraceFree,
    Variation,
    PairedVariation,
}

// Quotient the determinant independently by swaps in skew row and column
// pairs. A double link stabilizes both swaps. The final row and column are free.
fn paired_weight(p: &[usize]) -> Option<BigRational> {
    let pairs = p.as_chunks::<2>().0;
    if pairs.iter().any(|[a, b]| a > b)
        || (0..p.len() - 1)
            .step_by(2)
            .any(|a| p.iter().position(|&i| i == a) > p.iter().position(|&i| i == a + 1))
    {
        return None;
    }
    let doubles = pairs.iter().filter(|[a, b]| a / 2 == b / 2).count();
    Some(BigRational::new(
        (-(1_i64 << (pairs.len() - 1))).into(),
        (1_i64 << doubles).into(),
    ))
}

/// Build the generalized delta contraction of R^k, optionally opening the
/// last upper/lower slot pair as the free indices m and n.
fn lovelock(order: usize, delta: Delta) -> TensorSum {
    let g = TensorMetric::new("g");
    let r = TensorHead::riemann("R");
    let n = 2 * order;
    let rank = n + usize::from(!matches!(delta, Delta::TraceFree));
    let mut permutation: Vec<_> = (0..rank).collect();
    let mut sign = Positive;
    let mut terms = Vec::new();
    loop {
        let weight = match delta {
            Delta::TraceFree => permutation
                .iter()
                .enumerate()
                .all(|(i, j)| i / 2 != j / 2)
                .then(BigRational::one),
            Delta::Variation => Some(BigRational::one()),
            Delta::PairedVariation => paired_weight(&permutation),
        };
        if let Some(weight) = weight {
            let mut labels: Vec<_> = (0..4 * order).map(|i| format!("x{i}")).collect();
            let mut factors = Vec::new();
            for (i, &j) in permutation.iter().enumerate() {
                let left = (i < n).then_some(4 * (i / 2) + 2 + i % 2);
                let right = (j < n).then_some(4 * (j / 2) + j % 2);
                match (left, right) {
                    (None, None) => factors.push(g.covariant("m", "n")),
                    (None, Some(b)) => labels[b] = "m".into(),
                    (Some(a), None) => labels[a] = "n".into(),
                    (Some(a), Some(b)) => factors.push(g.contravariant(&labels[a], &labels[b])),
                }
            }
            for block in labels.as_chunks::<4>().0 {
                factors.push(riemann(&r, std::array::from_fn(|i| block[i].as_str())));
            }
            terms.push((sign.apply(weight), TensorProduct::new(factors).unwrap()));
        }
        let Some(step) = group::next_permutation(&mut permutation) else {
            break;
        };
        sign = sign.times(step);
    }
    TensorSum::new(terms).unwrap()
}

#[test]
fn schouten_reduces_lovelock_variations_and_curvature_invariants() {
    let h = lovelock(2, Delta::Variation);
    assert_eq!(h.terms().len(), 120);
    let reduced = h.canonicalize().unwrap();
    assert_eq!(reduced.terms().len(), 7);
    for value in [reduced, h] {
        assert!(dimension(4).reduce(&value).unwrap().is_zero());
    }
    let k3 = single(curvature_cycle(2, "i", 0, false));
    assert_eq!(
        dimension(4).reduce(&k3).unwrap(),
        k3.canonicalize().unwrap()
    );
    let e6 = lovelock(3, Delta::TraceFree);
    assert_eq!(e6.terms().len(), 80);
    let reduced = e6.canonicalize().unwrap();
    assert_eq!(reduced.terms().len(), 2);
    for d in [4, 5] {
        let result = dimension(d).reduce(&reduced).unwrap();
        assert_eq!(result, dimension(d).reduce(&e6).unwrap());
    }
}

#[test]
fn quartic_curvature_delta_uses_cached_slot_orbits() {
    let e8 = lovelock(4, Delta::TraceFree);
    assert_eq!(e8.terms().len(), 4752);
    let normal = e8.canonicalize().unwrap();
    assert!(!normal.is_zero());
    assert_eq!(normal.canonicalize().unwrap(), normal);
}

fn even_volume() -> TensorHead {
    exchangeable("eps", Down, 4, Negative)
}

fn metric_pairing(heads: &[&TensorHead], labels: &[usize]) -> TensorProduct {
    let g = TensorMetric::new("g");
    let mut factors = Vec::new();
    let mut start = 0;
    let mut edges = std::collections::BTreeMap::<usize, String>::new();
    for head in heads {
        let rank = head.slot_action().0;
        let mut slots = Vec::new();
        for (i, &id) in labels.iter().enumerate().skip(start).take(rank) {
            let name = format!("x{i}");
            if let Some(other) = edges.remove(&id) {
                factors.push(g.contravariant(&name, &other));
            } else {
                edges.insert(id, name.clone());
            }
            slots.push(Index::covariant(name));
        }
        factors.push(TensorFactor::new((*head).clone(), slots).unwrap());
        start += rank;
    }
    assert!(edges.is_empty());
    TensorProduct::new(factors).unwrap()
}

fn alt_five(heads: &[&TensorHead], labels: &[usize], slots: [usize; 5]) -> TensorSum {
    let mut permutation = [0, 1, 2, 3, 4];
    let mut sign = Positive;
    let mut terms = Vec::new();
    loop {
        let mut wires = labels.to_vec();
        for (i, &j) in permutation.iter().enumerate() {
            wires[slots[i]] = labels[slots[j]];
        }
        terms.push((
            sign.apply(BigRational::one()),
            metric_pairing(heads, &wires),
        ));
        let Some(step) = group::next_permutation(&mut permutation) else {
            break;
        };
        sign = sign.times(step);
    }
    TensorSum::new(terms).unwrap()
}

#[test]
fn alternating_forms_share_signed_orbits_in_metric_contractions() {
    let eps = even_volume();
    let f = rank_two("F", Down, Negative);
    let heads = [&f, &f, &f, &f, &eps, &eps];
    let labels = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7];
    let alt = alt_five(&heads, &labels, [8, 9, 10, 11, 12]);
    let result = alt.canonicalize().unwrap();
    assert!(!result.is_zero());
    assert_eq!(result, result.canonicalize().unwrap());
}

#[test]
fn parity_odd_curvature_contractions_obey_schouten() {
    let eps = even_volume();
    let r = TensorHead::riemann("R");
    let heads = [&r, &r, &r, &eps];
    let labels = [0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 0, 1];
    let q = single(metric_pairing(
        &[&r, &r, &eps],
        &[0, 1, 2, 3, 4, 5, 2, 3, 0, 1, 4, 5],
    ));
    let c = single(metric_pairing(&heads, &labels));
    assert!(!dimension(4).reduce(&q).unwrap().is_zero());
    assert!(!dimension(4).reduce(&c).unwrap().is_zero());
    let alt = alt_five(&heads, &labels, [12, 13, 14, 15, 2]);
    assert!(dimension(4).reduce(&alt).unwrap().is_zero());
    // None of these five slots belongs to the alternating form. The
    // top-form insertion relations must also span this Schouten identity.
    let other = alt_five(&heads, &labels, [0, 2, 5, 6, 9]);
    assert!(dimension(4).reduce(&other).unwrap().is_zero());
}

#[test]
fn meld_eliminates_only_support_columns_even_after_cancellations() {
    let r = TensorHead::riemann("R");
    let word = |axes| product([riemann(&r, axes)]);
    let [a, b, c] = [
        ["a", "b", "c", "d"],
        ["a", "c", "d", "b"],
        ["a", "d", "b", "c"],
    ]
    .map(word);
    let reducer = TensorCanonicalizer::default();
    assert_eq!(single(c.clone()).canonicalize().unwrap().terms().len(), 2);
    for weights in [[1, 1, 1], [1, 2, 3], [0, 0, 1], [2, 0, -1], [4, 4, 0]] {
        let [x, y, z] = weights;
        let input = sum([
            (x, a.clone()),
            (y, b.clone()),
            (z, c.clone()),
            (1, a.clone()),
            (-1, a.clone()),
        ]);
        let basis = reducer.canonicalize(&input).unwrap();
        let out = reducer.meld(&input).unwrap();
        assert!(out.terms().all(|(_, p)| basis.terms().any(|(_, q)| p == q)));
        assert_eq!(out.canonicalize().unwrap(), input.canonicalize().unwrap());
        assert_eq!(reducer.meld(&out).unwrap(), out);
        assert_eq!(out.is_zero(), weights == [1, 1, 1]);
        let mut reversed: Vec<_> = input.into_iter().collect();
        reversed.reverse();
        assert_eq!(
            reducer.meld(&TensorSum::new(reversed).unwrap()).unwrap(),
            out
        );
    }
}

#[test]
fn meld_column_transfers_agree_with_explicit_young_projection() {
    let reducer = TensorCanonicalizer::default();
    for rows in [
        vec![vec![0, 2], vec![1]],
        vec![vec![0, 2], vec![1, 3]],
        vec![vec![0, 2, 4], vec![1, 3]],
        vec![vec![0, 3], vec![1, 4], vec![2]],
    ] {
        let t = YoungTableau::new(rows).unwrap();
        let head = t.tensor_head("Y", Down).unwrap();
        let names: Vec<_> = (0..t.rank()).map(|i| i.to_string()).collect();
        let y = TensorFactor::new(
            head,
            names.iter().map(|n| Index::covariant(n.as_str())).collect(),
        )
        .unwrap();
        let word = product([y]);
        let projected = YoungProjector::new(t, names)
            .unwrap()
            .project(&single(word.clone()))
            .unwrap();
        let difference = TensorSum::new(
            projected
                .into_iter()
                .chain([(-BigRational::one(), word.clone())]),
        )
        .unwrap();
        assert!(!reducer.canonicalize(&difference).unwrap().is_zero());
        assert!(reducer.meld(&difference).unwrap().is_zero());
        assert!(!single(word).canonicalize().unwrap().is_zero());
    }
}

#[test]
fn meld_free_common_factors_do_not_expand_projector_products() {
    let head = YoungTableau::new(vec![vec![0, 2], vec![1, 3]])
        .unwrap()
        .tensor_head("Y", Down)
        .unwrap();
    let reducer =
        TensorCanonicalizer::new(None, TensorLimits::unbounded().with_relation_steps(100));
    for count in [4, 16, 64] {
        let common: Vec<_> = (0..count)
            .map(|i| {
                TensorFactor::new(
                    head.clone(),
                    (0..4)
                        .map(|j| Index::covariant(format!("x{i}_{j}")))
                        .collect(),
                )
                .unwrap()
            })
            .collect();
        let cycle = |axes| {
            TensorProduct::new(
                common
                    .iter()
                    .cloned()
                    .chain([riemann(&head, axes)])
                    .collect(),
            )
            .unwrap()
        };
        let input = sum([
            (1, cycle(["a", "b", "c", "d"])),
            (1, cycle(["a", "c", "d", "b"])),
            (1, cycle(["a", "d", "b", "c"])),
        ]);
        assert!(reducer.meld(&input).unwrap().is_zero());
        let spectator = TensorHead::unsymmetric("X", vec![Down; input.free_indices().len()]);
        let other = product([TensorFactor::new(spectator, input.free_indices().to_vec()).unwrap()]);
        let mixed = TensorSum::new(
            input
                .into_iter()
                .chain([(BigRational::one(), other.clone())]),
        )
        .unwrap();
        assert_eq!(reducer.meld(&mixed).unwrap(), single(other));
    }
}

#[test]
fn meld_differential_bianchi_requires_levi_civita_curvature() {
    let connection = CovariantConnection::torsion_free(TensorMetric::new("g"), "R");
    for head in [connection.curvature(), &TensorHead::riemann("R")] {
        let cyclic = [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]].map(|[a, b, c]| {
            let factor = CovariantFactor::new(
                riemann(head, ["d", "e", b, c]),
                vec![CovariantDerivative::new(Index::covariant(a))],
            );
            (
                BigRational::one(),
                CovariantTerm::new(vec![factor]).unwrap(),
            )
        });
        let sum = CovariantExpr::new(cyclic).unwrap();
        let reduced = sum.meld(&TensorCanonicalizer::default()).unwrap();
        assert_eq!(reduced.is_zero(), head == connection.curvature());
        assert_eq!(reduced.free_indices(), sum.free_indices());
    }
}

#[test]
fn meld_tall_tableaux_use_a_single_dimension_certificate() {
    for height in [5, 16, 64] {
        let rows = (0..height).map(|i| vec![2 * i, 2 * i + 1]).collect();
        let head = YoungTableau::new(rows)
            .unwrap()
            .tensor_head("Y", Down)
            .unwrap();
        let labels = (0..2 * height)
            .map(|i| Index::covariant(i.to_string()))
            .collect();
        let input = single(product([TensorFactor::new(head, labels).unwrap()]));
        let budget = TensorLimits::unbounded()
            .with_relation_steps(1)
            .with_orbit_steps(0);
        let reduced = TensorCanonicalizer::new(NonZeroUsize::new(4), budget)
            .meld(&input)
            .unwrap();
        assert!(reduced.is_zero());
        assert_eq!(reduced.free_indices(), input.free_indices());
    }
}

#[test]
fn meld_lovelock_and_five_axis_minor_are_dimension_dependent() {
    let variation = lovelock(2, Delta::Variation);
    assert_eq!(variation.terms().len(), 120);
    let reduced = variation.canonicalize().unwrap();
    assert_eq!(reduced.terms().len(), 7);
    assert!(dimension(4).meld(&variation).unwrap().is_zero());
    assert!(dimension(4).meld(&reduced).unwrap().is_zero());
    assert!(
        !TensorCanonicalizer::default()
            .meld(&reduced)
            .unwrap()
            .is_zero()
    );
    let head = TensorHead::unsymmetric("F", vec![Down; 5]);
    let mut labels = [0, 1, 2, 3, 4];
    let mut sign = Positive;
    let mut terms = Vec::new();
    loop {
        let indices = labels
            .iter()
            .map(|i| Index::covariant(i.to_string()))
            .collect();
        terms.push((
            sign.apply(BigRational::one()),
            product([TensorFactor::new(head.clone(), indices).unwrap()]),
        ));
        let Some(step) = group::next_permutation(&mut labels) else {
            break;
        };
        sign = sign.times(step);
    }
    let alt = TensorSum::new(terms).unwrap();
    assert!(dimension(4).meld(&alt).unwrap().is_zero());
    assert_eq!(dimension(5).meld(&alt).unwrap().terms().len(), 120);
}

fn qqql(operator: bool) -> TensorHead {
    let mixed = if operator { [2, 0, 1, 3] } else { [1, 2, 0, 3] };
    let row = [
        ([0, 1, 2, 3], Positive),
        ([1, 0, 2, 3], Positive),
        (mixed, Negative),
        ([2, 1, 0, 3], Negative),
    ]
    .map(|(slots, sign)| {
        (
            BigRational::new(2.into(), 7.into()),
            SignedPermutation::new(slots, sign).unwrap(),
        )
    });
    TensorHead::multiterm(
        if operator { "QQQL" } else { "kappa" },
        vec![Down; 4],
        [row.to_vec()],
    )
    .unwrap()
}

#[test]
fn meld_smeft_qqql_keeps_distinct_reducible_flavor_spaces() {
    let reducer = TensorCanonicalizer::default();
    for operator in [true, false] {
        let head = qqql(operator);
        let word = |[a, b, c]: [&str; 3]| product([riemann(&head, [a, b, c, "l"])]);
        for (i, j, k) in [("a", "b", "c"), ("c", "a", "b"), ("b", "a", "c")] {
            let relation = |mixed| {
                sum([
                    (1, word([i, j, k])),
                    (1, word([j, i, k])),
                    (-1, word(mixed)),
                    (-1, word([k, j, i])),
                ])
            };
            assert_eq!(
                reducer.meld(&relation([k, i, j])).unwrap().is_zero(),
                operator
            );
            assert_eq!(
                reducer.meld(&relation([j, k, i])).unwrap().is_zero(),
                !operator
            );
        }
        // Both the trivial and sign representations survive, as does a mixed part.
        for sign in [1, -1] {
            let component = sum([
                (1, word(["a", "b", "c"])),
                (1, word(["b", "c", "a"])),
                (1, word(["c", "a", "b"])),
                (sign, word(["b", "a", "c"])),
                (sign, word(["c", "b", "a"])),
                (sign, word(["a", "c", "b"])),
            ]);
            assert!(!reducer.meld(&component).unwrap().is_zero());
        }
    }
}

#[test]
fn meld_smeft_wilson_quartic_multigraph_identity() {
    let k = qqql(false);
    // Each letter labels a metric edge; repeated letters within a vertex are loops.
    let word = |wires: &str| {
        let labels: Vec<_> = wires.bytes().map(usize::from).collect();
        metric_pairing(&[&k; 4], &labels)
    };
    let polynomial = sum([
        (1, word("abbmacdmdppnqqcn")),
        (1, word("abambcdmdppnqqcn")),
        (2, word("aabmbcdmpdpnqqcn")),
        (-4, word("aabmbcdmppcnqqdn")),
    ]);
    let reducer = TensorCanonicalizer::default();
    assert_eq!(reducer.canonicalize(&polynomial).unwrap().terms().len(), 4);
    assert!(reducer.meld(&polynomial).unwrap().is_zero());
    // The fourth graph is nonzero and isomorphic after moving the loop
    // vertices from the ends to the beginning and renaming all dummies.
    let fourth = word("aabmbcdmppcnqqdn");
    let permuted = word("rrxtssytzzwuwxyu");
    assert_eq!(
        reducer.meld(&single(fourth.clone())).unwrap().terms().len(),
        1
    );
    assert!(
        reducer
            .meld(&sum([(1, fourth), (-1, permuted)]))
            .unwrap()
            .is_zero()
    );
}

#[test]
fn meld_validates_identity_coefficients_variance_and_budgets() {
    let swap = SignedPermutation::new([1, 0], Positive).unwrap();
    let declare = |slots, weight| TensorHead::multiterm("A", slots, [vec![(weight, swap.clone())]]);
    assert!(matches!(
        declare(vec![Up, Down], BigRational::one()),
        Err(TensorError::GeneratorVariance { .. })
    ));
    assert!(matches!(
        declare(vec![Up], BigRational::one()),
        Err(TensorError::GeneratorRank { .. })
    ));
    assert_eq!(
        declare(vec![Down; 2], BigRational::new_raw(1.into(), 0.into())),
        Err(TensorError::ZeroDenominator)
    );
    let x = single(product([riemann(&qqql(true), ["a", "b", "c", "d"])]));
    let budget = TensorCanonicalizer::new(None, TensorLimits::unbounded().with_relation_steps(0));
    assert!(matches!(
        budget.meld(&x),
        Err(TensorError::LimitExceeded {
            resource: TensorLimit::RelationSteps,
            limit: 0
        })
    ));
}

#[test]
fn meld_cancels_through_an_auxiliary_pivot_with_symbolic_guards() {
    // A real cyclic orbit with 2x = y + z at every rotation is constant.
    // No single row, however, has support confined to the two input columns.
    let row = [(2, [0, 1, 2]), (-1, [1, 2, 0]), (-1, [2, 0, 1])].map(|(n, p)| {
        (
            BigRational::new(n.into(), 3.into()),
            SignedPermutation::new(p, Positive).unwrap(),
        )
    });
    let head = TensorHead::multiterm("C", vec![Down; 3], [row.to_vec()]).unwrap();
    let word = |axes: [&str; 3]| product([factor(&head, axes.map(|name| (name, Down)))]);
    let x = word(["a", "b", "c"]);
    let y = word(["b", "c", "a"]);
    let scalar = symrs::Expr::pow(symrs::Expr::symbol("u"), -1).unwrap();
    let terms = TensorSum::new([
        (scalar.clone(), x.clone()),
        (
            symrs::Expr::mul([symrs::Expr::integer(-1), scalar]),
            y.clone(),
        ),
    ])
    .unwrap();
    let reducer = TensorCanonicalizer::default();
    let out = reducer.meld(&terms).unwrap();
    assert!(out.is_zero());
    assert_eq!(out.domain_conditions(), terms.domain_conditions());
    assert_eq!(out.free_indices(), terms.free_indices());
    assert_eq!(
        reducer.meld(&sum([(1, x.clone()), (2, y)])).unwrap(),
        sum([(3, x)])
    );
    let interrupted = symrs::with_timeout(std::time::Duration::ZERO, || reducer.meld(&terms));
    assert!(matches!(interrupted, Err(TensorError::Cancelled(_))));
}

#[test]
fn joint_reduction_matches_separate_projections_and_preserves_zero_rows() {
    let r = TensorHead::riemann("R");
    let [a, b, c] = [
        ["a", "b", "c", "d"],
        ["a", "c", "d", "b"],
        ["a", "d", "b", "c"],
    ]
    .map(|axes| product([riemann(&r, axes)]));
    let inputs = [
        single(c.clone()),
        sum([(1, a.clone()), (1, b.clone()), (1, c)]),
        sum([(2, a), (-1, b)]),
        single(product([riemann(&r, ["u", "v", "w", "z"])])),
        TensorSum::default(),
    ];
    for reducer in [TensorCanonicalizer::default(), dimension(2)] {
        let batch = reducer.reduce_batch(&inputs).unwrap();
        let separate: Vec<_> = inputs.iter().map(|x| reducer.reduce(x).unwrap()).collect();
        assert_eq!(batch, separate);
    }
}
