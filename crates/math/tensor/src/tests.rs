use std::num::NonZeroUsize;

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::*;
use Sign::{Negative, Positive};
use Variance::{Contravariant as Up, Covariant as Down};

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
    assert_eq!(
        TensorSum::new([(reciprocal, ab)]),
        Err(TensorError::ConditionalCoefficient)
    );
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
