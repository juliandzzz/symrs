//! Reduction, certificates, and comparison with explicitly constrained Chyzak search.

use super::*;
use symrs_core::{CancellationToken, Cancelled, with_cancellation};

#[test]
fn hermite_splits_moving_irreducible_poles_and_is_idempotent() {
    let ring = algebra(["t", "x"], OreAction::Differential, TermOrder::Top);
    let [t, x] = [0, 1].map(|i| coordinate(&ring, i));
    let limits = OreLimits::default();
    let dx = ring.generator(1).unwrap();
    let ideal =
        LeftGroebnerBasis::compute(&ring, &[dx.clone(), ring.generator(0).unwrap()], limits)
            .unwrap();
    let p = x.pow(2).unwrap().add(&t).unwrap();
    let residual = scalar(&ring, rf(1).div(&p).unwrap());
    for m in [2, 4, 8] {
        let g = scalar(
            &ring,
            x.div(&p.pow(m).unwrap())
                .unwrap()
                .add(&x.pow(m).unwrap())
                .unwrap(),
        );
        let input = mul(&ring, &dx, &g).add(&residual).unwrap();
        let reduced = hermite_reduce(&ideal, 1, &input, limits).unwrap();
        assert_eq!(reduced.remainder, residual);
        assert_eq!(reduced.primitive, g);
        let repeat = hermite_reduce(&ideal, 1, &reduced.remainder, limits).unwrap();
        assert_eq!(repeat.remainder, residual);
        assert!(repeat.primitive.is_zero());
    }
}

#[test]
fn sparse_laurent_tail_does_not_scan_absent_orders() {
    let ring = algebra(["x"], OreAction::Differential, TermOrder::Top);
    let ideal =
        LeftGroebnerBasis::compute(&ring, &[ring.generator(0).unwrap()], OreLimits::default())
            .unwrap();
    let inverse = coordinate(&ring, 0).reciprocal().unwrap();
    for m in [64, 512, 4096] {
        let exact = rf(-i64::from(m)).mul(&inverse.pow(m + 1).unwrap()).unwrap();
        let input = scalar(&ring, exact.add(&inverse).unwrap());
        let result = hermite_reduce(&ideal, 0, &input, OreLimits::default().with_work(64)).unwrap();
        assert_eq!(result.remainder, scalar(&ring, inverse.clone()));
        assert_eq!(result.primitive, scalar(&ring, inverse.pow(m).unwrap()));
    }
}

#[test]
fn exceptional_images_restore_exactness_at_finite_poles_and_infinity() {
    let ring = algebra(["x"], OreAction::Differential, TermOrder::Top);
    let x = coordinate(&ring, 0);
    let unit = scalar(&ring, rf(1));
    let p = x.pow(2).unwrap().add(&rf(1)).unwrap();
    let limits = OreLimits::default();
    // f = x exp(x), and f = (1+x²)^(-3/2). Both weak reductions leave 1.
    for (ratio, primitive) in [
        (
            rf(1).add(&x.reciprocal().unwrap()).unwrap(),
            rf(1).sub(&x.reciprocal().unwrap()).unwrap(),
        ),
        (rf(-3).mul(&x).unwrap().div(&p).unwrap(), x.mul(&p).unwrap()),
    ] {
        let ideal =
            LeftGroebnerBasis::compute(&ring, &[annihilator(&ring, 0, ratio)], limits).unwrap();
        let result = hermite_reduce(&ideal, 0, &unit, limits).unwrap();
        assert!(result.remainder.is_zero());
        assert_eq!(result.primitive, scalar(&ring, primitive));
        let tel = creative_telescoping(
            &ideal,
            &[Elimination::new(0)],
            TelescopingLimits::default().with_order(0),
        )
        .unwrap()
        .unwrap();
        assert_eq!(tel.operator(), &unit);
        assert!(tel.verify(&ideal, limits).unwrap());
    }
}

#[test]
fn noncyclic_unit_uses_a_cyclic_jet_basis() {
    let ring = algebra(["t", "x"], OreAction::Differential, TermOrder::Top);
    let x = coordinate(&ring, 1);
    let limits = OreLimits::default();
    let dt = ring.generator(0).unwrap();
    let ideal = LeftGroebnerBasis::compute(
        &ring,
        &[ring.generator(1).unwrap(), mul(&ring, &dt, &dt)],
        limits,
    )
    .unwrap();
    assert_eq!(ideal.rank(limits).unwrap(), Some(2));
    let exact = hermite_reduce(&ideal, 1, &dt, limits).unwrap();
    assert!(exact.remainder.is_zero());
    let logarithm = dt.scale(x.reciprocal().unwrap()).unwrap();
    let reduced = hermite_reduce(&ideal, 1, &logarithm, limits).unwrap();
    assert!(!reduced.remainder.is_zero());
    let repeat = hermite_reduce(&ideal, 1, &reduced.remainder, limits).unwrap();
    assert_eq!(reduced.remainder, repeat.remainder);
}

#[test]
fn differential_reduction_scales_with_the_residue_space_only() {
    for order in [8, 24, 64] {
        let (ring, ideal, expected) = airy(1, order);
        let limits = TelescopingLimits::default().with_matrix_entries(order as usize);
        assert!(
            creative_telescoping(&ideal, &[Elimination::new(1)], limits.with_order(order - 1))
                .unwrap()
                .is_none()
        );
        let result = creative_telescoping(&ideal, &[Elimination::new(1)], limits)
            .unwrap()
            .unwrap();
        assert_associate(&ring, result.operator(), &expected);
        assert_eq!(result.delta_parts()[0].1, scalar(&ring, rf(1)));
        assert!(result.verify(&ideal, OreLimits::default()).unwrap());
    }
}

#[test]
fn higher_rank_reduction_and_nontrivial_certificate_replay() {
    for rank in [2, 3, 5] {
        let (ring, ideal, expected) = airy(rank, 5);
        let result = creative_telescoping(
            &ideal,
            &[Elimination::new(1)],
            TelescopingLimits::default().with_matrix_entries(8),
        )
        .unwrap()
        .unwrap();
        assert_associate(&ring, result.operator(), &expected);
        assert_eq!(result.delta_parts()[0].1.terms().len(), rank);
        assert!(result.verify(&ideal, OreLimits::default()).unwrap());
    }
}

#[test]
fn replay_differentiates_the_earlier_flux() {
    // exp(t x² − x³/3): the reduced image of D_t is 2 t x,
    // but its discarded constant primitive −1 contributes again at D_t².
    let ring = algebra(["t", "x"], OreAction::Differential, TermOrder::Top);
    let [t, x] = [0, 1].map(|i| coordinate(&ring, i));
    let square = x.pow(2).unwrap();
    let ratio = rf(2)
        .mul(&t)
        .unwrap()
        .mul(&x)
        .unwrap()
        .sub(&square)
        .unwrap();
    let ideal = LeftGroebnerBasis::compute(
        &ring,
        &[annihilator(&ring, 0, square), annihilator(&ring, 1, ratio)],
        OreLimits::default(),
    )
    .unwrap();
    let result = creative_telescoping(
        &ideal,
        &[Elimination::new(1)],
        TelescopingLimits::default().with_order(2),
    )
    .unwrap()
    .unwrap();
    assert!(result.verify(&ideal, OreLimits::default()).unwrap());
    let (_, c) = ring.leading_term(result.operator()).unwrap().unwrap();
    assert_eq!(c.as_rational_function(), Some(&rf(1)));
    assert_eq!(
        ring.leading_term(result.operator()).unwrap().unwrap().0,
        &[2, 0]
    );
    assert!(!result.delta_parts()[0].1.is_zero());
}

#[test]
fn multiple_external_derivatives_share_one_residue_basis() {
    let ring = algebra(["t", "u", "x"], OreAction::Differential, TermOrder::Top);
    let [t, u, x] = [0, 1, 2].map(|i| coordinate(&ring, i));
    let twice_t = rf(2).mul(&t).unwrap();
    let ratio = t
        .pow(2)
        .unwrap()
        .add(&u)
        .unwrap()
        .sub(&x.pow(2).unwrap())
        .unwrap();
    let generators = [
        annihilator(&ring, 0, twice_t.mul(&x).unwrap()),
        annihilator(&ring, 1, x),
        annihilator(&ring, 2, ratio),
    ];
    let ideal = LeftGroebnerBasis::compute(&ring, &generators, OreLimits::default()).unwrap();
    let result = creative_telescoping(
        &ideal,
        &[Elimination::new(2)],
        TelescopingLimits::default().with_order(1),
    )
    .unwrap()
    .unwrap();
    let expected = ring
        .generator(0)
        .unwrap()
        .sub(&ring.generator(1).unwrap().scale(twice_t).unwrap())
        .unwrap();
    assert_associate(&ring, result.operator(), &expected);
    assert!(result.verify(&ideal, OreLimits::default()).unwrap());
}

#[test]
fn shift_of_a_differential_integrand_gives_gamma_recurrence() {
    let [n, x] = ["n", "x"].map(Symbol::new);
    let ring = OreAlgebra::new(
        vec![n.clone(), x.clone()],
        vec![OreAction::Shift(n), OreAction::Differential(x)],
        TermOrder::Top,
    )
    .unwrap();
    let [n, x] = [0, 1].map(|i| coordinate(&ring, i));
    let log_derivative = n.div(&x).unwrap().sub(&rf(1)).unwrap();
    let generators = [
        annihilator(&ring, 0, x.clone()),
        annihilator(&ring, 1, log_derivative),
    ];
    let ideal = LeftGroebnerBasis::compute(&ring, &generators, OreLimits::default()).unwrap();
    let result = creative_telescoping(
        &ideal,
        &[Elimination::new(1)],
        TelescopingLimits::default().with_matrix_entries(1),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        result.operator(),
        &annihilator(&ring, 0, n.add(&rf(1)).unwrap())
    );
    assert_eq!(result.delta_parts()[0].1, scalar(&ring, x.neg()));
    assert!(result.verify(&ideal, OreLimits::default()).unwrap());
}

#[test]
fn resonant_shift_image_can_be_the_only_antidifference() {
    let ring = algebra(["n", "k"], OreAction::Shift, TermOrder::Top);
    let k = coordinate(&ring, 1);
    let a = k.pow(2).unwrap().add(&rf(1)).unwrap();
    let kp = k.add(&rf(1)).unwrap();
    let denominator = kp.pow(2).unwrap().add(&kp).unwrap().add(&rf(2)).unwrap();
    let generators = [
        annihilator(&ring, 0, rf(1)),
        annihilator(&ring, 1, a.div(&denominator).unwrap()),
    ];
    let ideal = LeftGroebnerBasis::compute(&ring, &generators, OreLimits::default()).unwrap();
    let cert = creative_telescoping(
        &ideal,
        &[Elimination::new(1)],
        TelescopingLimits::default().with_order(0),
    )
    .unwrap()
    .unwrap();
    assert_eq!(cert.operator(), &scalar(&ring, rf(1)));
    assert!(cert.verify(&ideal, OreLimits::default()).unwrap());
}

#[test]
fn reduction_respects_work_storage_and_cancellation() {
    let (_, ideal, _) = airy(1, 5);
    let limits = TelescopingLimits::default();
    let elimination = [Elimination::new(1)];
    assert_eq!(
        creative_telescoping(&ideal, &elimination, limits.with_matrix_entries(4)),
        Err(Error::ResourceLimit("matrix entries"))
    );
    assert_eq!(
        creative_telescoping(
            &ideal,
            &elimination,
            limits.with_ore(OreLimits::default().with_work(1))
        ),
        Err(Error::ResourceLimit("work"))
    );
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        assert_eq!(
            creative_telescoping(&ideal, &elimination, limits),
            Err(Error::Cancelled(Cancelled::requested()))
        );
    });
}

#[test]
fn separable_hypergeometric_shortcut_needs_no_matrix() {
    let ring = algebra(["n", "k"], OreAction::Shift, TermOrder::Top);
    let [n, k] = [0, 1].map(|i| coordinate(&ring, i));
    let limits = OreLimits::default();
    for degree in [8, 128, 4096] {
        let numerator = n.pow(degree).unwrap().add(&rf(1)).unwrap();
        let ratio = k.add(&rf(1)).unwrap().reciprocal().unwrap();
        let expected = annihilator(&ring, 0, numerator);
        let ideal = LeftGroebnerBasis::compute(
            &ring,
            &[expected.clone(), annihilator(&ring, 1, ratio)],
            limits,
        )
        .unwrap();
        let cert = creative_telescoping(
            &ideal,
            &[Elimination::new(1)],
            TelescopingLimits::default().with_matrix_entries(0),
        )
        .unwrap()
        .unwrap();
        assert_eq!(&expected, cert.operator());
        assert!(cert.delta_parts()[0].1.is_zero());
        assert!(cert.verify(&ideal, limits).unwrap());
    }
}

#[test]
fn franel_cubes_require_two_external_shifts() {
    let ring = algebra(["n", "k"], OreAction::Shift, TermOrder::Top);
    let [n, k] = [0, 1].map(|i| coordinate(&ring, i));
    let h = n.sub(&k).unwrap();
    let a = n.add(&rf(1)).unwrap();
    let b = n.add(&rf(2)).unwrap();
    let ratios = [
        a.div(&h.add(&rf(1)).unwrap()).unwrap().pow(3).unwrap(),
        h.div(&k.add(&rf(1)).unwrap()).unwrap().pow(3).unwrap(),
    ];
    let ideal = LeftGroebnerBasis::compute(
        &ring,
        &[
            annihilator(&ring, 0, ratios[0].clone()),
            annihilator(&ring, 1, ratios[1].clone()),
        ],
        OreLimits::default(),
    )
    .unwrap();
    let search = TelescopingLimits::default()
        .with_matrix_entries(6)
        .with_order(2);
    let cert = creative_telescoping(&ideal, &[Elimination::new(1)], search)
        .unwrap()
        .unwrap();
    let middle = rf(7).mul(&a).unwrap().mul(&b).unwrap().add(&rf(2)).unwrap();
    let expected = ring
        .polynomial([
            (vec![2, 0], b.pow(2).unwrap()),
            (vec![1, 0], middle.neg()),
            (vec![0, 0], rf(-8).mul(&a.pow(2).unwrap()).unwrap()),
        ])
        .unwrap();
    assert_associate(&ring, cert.operator(), &expected);
    assert!(cert.verify(&ideal, OreLimits::default()).unwrap());
}

#[test]
#[ignore = "wall-clock comparison of two exact checked solvers"]
fn compare_coupled_and_reduced_dfinite() {
    use std::{hint::black_box, time::Instant};
    for (rank, order) in [(1, 4), (1, 8), (1, 12), (3, 4), (3, 6), (3, 8)] {
        let (ring, ideal, expected) = airy(rank, order);
        let requested = TelescopingLimits::default().with_order(order);
        let run = |limits| {
            let start = Instant::now();
            let result = black_box(
                creative_telescoping(black_box(&ideal), &[Elimination::new(1)], limits)
                    .unwrap()
                    .unwrap(),
            );
            let elapsed = start.elapsed();
            assert_associate(&ring, result.operator(), &expected);
            assert!(result.verify(&ideal, OreLimits::default()).unwrap());
            elapsed
        };
        // Both searches include construction and exact replay; coefficient
        // generation, ideal construction and the extra assertions are untimed.
        let mut coupled = [0; 5];
        let mut reduced = [0; 5];
        for trial in 0..5 {
            let constrained = requested.with_numerator_degree(order);
            if trial % 2 == 0 {
                coupled[trial] = run(constrained).as_nanos();
                reduced[trial] = run(requested).as_nanos();
            } else {
                reduced[trial] = run(requested).as_nanos();
                coupled[trial] = run(constrained).as_nanos();
            }
        }
        for (method, mut samples) in [("coupled", coupled), ("reduced", reduced)] {
            samples.sort_unstable();
            eprintln!(
                "rank={rank} order={order} {method} ns median={} range={}..{} raw={samples:?}",
                samples[2], samples[0], samples[4]
            );
        }
    }
}

// f(t,x) = exp(t x) g(x), g^(rank) = x^order g. Therefore
// (D_t^order − (−t)^rank) f is a total x-derivative.
fn airy(rank: usize, order: u32) -> (OreAlgebra, LeftGroebnerBasis, OrePolynomial) {
    let ring = algebra(["t", "x"], OreAction::Differential, TermOrder::Top);
    let [t, x] = [0, 1].map(|i| coordinate(&ring, i));
    let gauge = annihilator(&ring, 1, t.clone());
    let mut relation = scalar(&ring, rf(1));
    for _ in 0..rank {
        relation = mul(&ring, &gauge, &relation);
    }
    relation = relation.sub(&scalar(&ring, x.pow(order).unwrap())).unwrap();
    let ideal = LeftGroebnerBasis::compute(
        &ring,
        &[annihilator(&ring, 0, x), relation],
        OreLimits::default(),
    )
    .unwrap();
    assert_eq!(ideal.rank(OreLimits::default()).unwrap(), Some(rank));
    let expected = ring
        .polynomial([
            (vec![order, 0], rf(1)),
            (vec![0, 0], t.neg().pow(rank as u32).unwrap().neg()),
        ])
        .unwrap();
    (ring, ideal, expected)
}
