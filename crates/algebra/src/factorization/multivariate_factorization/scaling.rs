//! Certified products whose mixed-radix degree exceeds the old image bound.

use std::time::Instant;

use super::{
    Chart, MultivariateFactorizationLimits as Limits, MultivariateFactorizationOutcome as Outcome,
    MultivariateFactorizationResource as Resource, MultivariatePolynomialFactorization,
    factor_multivariate_polynomial_with_limits, factor_multivariate_polynomial_with_primes,
    monic_factor,
};
use crate::{CompactPoly, Expr, FactorizationResource, Polynomial, PrimePool};

fn poly(expr: Expr) -> Polynomial {
    Polynomial::from_expr(&expr).unwrap()
}

fn pow(x: &Expr, degree: i64) -> Expr {
    Expr::pow(x.clone(), degree).unwrap()
}

fn complete(input: &Polynomial, limits: Limits) -> MultivariatePolynomialFactorization {
    match factor_multivariate_polynomial_with_limits(input, limits).unwrap() {
        Outcome::Complete(result) => result,
        other => panic!("expected a certified factorization, got {other:?}"),
    }
}

fn check(input: &Polynomial, expected: &[(&Polynomial, u32)], limits: Limits) {
    let start = Instant::now();
    let result = complete(input, limits);
    eprintln!(
        "Wang: {} variables, {} terms, {} factors: {:?}",
        input.variables().len(),
        input.term_count(),
        expected.len(),
        start.elapsed()
    );
    assert_eq!(result.factors().len(), expected.len());
    for &(factor, exponent) in expected {
        let monic = monic_factor(&CompactPoly::from_polynomial(factor).0);
        assert!(
            result
                .factors()
                .iter()
                .any(|f| f.polynomial() == &monic && f.multiplicity() == exponent)
        );
    }
    let mut rebuilt = poly(Expr::from_normalized_rational(result.unit().clone()));
    for f in result.factors() {
        for _ in 0..f.multiplicity() {
            rebuilt = rebuilt.mul(f.polynomial()).unwrap();
        }
    }
    assert_eq!(&rebuilt, input);
}

fn exhausted(input: &Polynomial, limits: Limits, expected: Resource) {
    let outcome = factor_multivariate_polynomial_with_limits(input, limits).unwrap();
    assert!(
        matches!(outcome, Outcome::ResourceExhausted(bound) if bound.resource == expected),
        "{outcome:?}"
    );
}

#[test]
fn cubic_pair_needs_a_shift_and_not_a_kronecker_image() {
    let [w, x, y, z] = ["w", "x", "y", "z"].map(Expr::symbol);
    let first = Expr::add([w.clone(), x.clone(), y.clone(), z.clone(), Expr::integer(1)]);
    let second = Expr::add([
        w.clone(),
        Expr::mul([Expr::integer(-2), x.clone()]),
        y.clone(),
        Expr::mul([Expr::integer(-1), z.clone()]),
        Expr::integer(2),
    ]);
    let p = poly(Expr::add([pow(&first, 3), Expr::mul([w, z])]));
    let q = poly(Expr::add([
        pow(&second, 3),
        Expr::mul([Expr::integer(-1), x, y]),
    ]));
    let input = p.mul(&q).unwrap();
    assert!(Chart::new(&input).check_degree(&input, 1024).is_err());
    let limits = Limits::default();
    exhausted(
        &input,
        limits.with_max_evaluation_points(1),
        Resource::EvaluationPoints,
    );
    exhausted(&input, limits.with_max_lift_work(0), Resource::LiftWork);
    check(&input, &[(&p, 1), (&q, 1)], limits);
}

#[test]
fn dense_products_scale_past_the_mixed_radix_cliff() {
    for (n, degree, count) in [(5, 2, 2), (6, 2, 2), (8, 3, 2), (8, 2, 3)] {
        let vars: Vec<_> = (0..n).map(|i| Expr::symbol(format!("x{i}"))).collect();
        let mut factors = Vec::new();
        let mut product = Polynomial::one();
        for j in 0..count {
            let sum = Expr::add(vars.iter().cloned().chain([Expr::integer(j as i64 + 1)]));
            let factor = poly(Expr::add([
                pow(&sum, degree),
                vars[j + 1].clone(),
                Expr::integer(1),
            ]));
            product = product.mul(&factor).unwrap();
            factors.push(factor);
        }
        assert!(Chart::new(&product).check_degree(&product, 1024).is_err());
        check(
            &product,
            &factors.iter().map(|p| (p, 1)).collect::<Vec<_>>(),
            Limits::default(),
        );
    }
}

#[test]
fn nonconstant_leading_coefficients_private_divisors_and_scaling() {
    let [x, y, z, t, u] = ["a", "b", "c", "d", "e"].map(Expr::symbol);
    let tail = Expr::add([pow(&y, 2), pow(&z, 2), pow(&t, 2), pow(&u, 2)]);
    for (a, b) in [(2, 3), (1, 1), (0, 0)] {
        let lc1 = Expr::add([y.clone(), t.clone(), Expr::integer(a)]);
        let lc2 = Expr::add([z.clone(), u.clone(), Expr::integer(b)]);
        let p = poly(Expr::add([
            Expr::mul([x.clone(), lc1]),
            tail.clone(),
            Expr::integer(1),
        ]));
        let q = poly(Expr::add([
            Expr::mul([x.clone(), lc2]),
            tail.clone(),
            Expr::integer(2),
        ]));
        let input = p.mul(&q).unwrap();
        let limits = Limits::default().with_max_evaluation_points(if a == 0 { 16 } else { 1 });
        check(&input, &[(&p, 1), (&q, 1)], limits);
    }
}

#[test]
fn repeated_factors_and_a_nontrivial_coefficient_content() {
    let [a, b, c, d] = ["a", "b", "c", "d"].map(Expr::symbol);
    let p = Expr::add([a.clone(), b.clone(), c.clone(), d.clone(), Expr::integer(1)]);
    let q = Expr::add([
        a.clone(),
        pow(&b, 2),
        pow(&c, 2),
        pow(&d, 2),
        Expr::integer(2),
    ]);
    let r = Expr::add([pow(&b, 2), c, d, Expr::integer(3)]);
    let input = poly(Expr::mul([
        Expr::rational(-5, 7).unwrap(),
        pow(&p, 3),
        pow(&q, 2),
        r.clone(),
    ]));
    let (p, q, r) = (poly(p), poly(q), poly(r));
    check(&input, &[(&p, 3), (&q, 2), (&r, 1)], Limits::default());
    check(&q.mul(&r).unwrap(), &[(&q, 1), (&r, 1)], Limits::default());
}

#[test]
fn an_irreducible_full_degree_image_needs_no_lift_or_subset() {
    let input = poly(Expr::add(
        (0..8)
            .map(|i| pow(&Expr::symbol(format!("x{i}")), 2))
            .chain([Expr::integer(1)]),
    ));
    let limits = Limits {
        max_recombination_subsets: 0,
        ..Limits::default().with_max_lift_work(0)
    };
    check(&input, &[(&input, 1)], limits);
}

#[test]
fn split_specializations_require_exhaustive_pair_recombination() {
    let [a, b, c, d] = ["a", "b", "c", "d"].map(Expr::symbol);
    let sum = Expr::add([pow(&a, 2), pow(&b, 2), pow(&c, 2), pow(&d, 2)]);
    let p = poly(Expr::add([sum.clone(), Expr::integer(-1)]));
    let q = poly(Expr::add([sum, Expr::integer(-4)]));
    let input = p.mul(&q).unwrap();
    let limits = Limits::default().with_max_evaluation_points(1);
    // The four singleton atoms x +/- 1, x +/- 2 are all spurious.
    exhausted(
        &input,
        Limits {
            max_recombination_subsets: 4,
            ..limits
        },
        Resource::RecombinationSubsets,
    );
    check(&input, &[(&p, 1), (&q, 1)], limits);
}

#[test]
fn signed_crt_across_explicit_primes_recovers_vanishing_coefficients() {
    let [a, b, c, d] = ["a", "b", "c", "d"].map(Expr::symbol);
    let huge = Expr::mul([Expr::integer(-257), pow(&Expr::integer(2), 80)]);
    let tail = Expr::add([a, pow(&b, 2), pow(&c, 2), Expr::mul([huge, pow(&d, 2)])]);
    let p = poly(Expr::add([tail.clone(), Expr::integer(1)]));
    let q = poly(Expr::add([tail, Expr::integer(2)]));
    let input = p.mul(&q).unwrap();
    let limits = Limits::default();
    check(&input, &[(&p, 1), (&q, 1)], limits);
    let short = PrimePool::new(&[257]).unwrap();
    assert!(
        matches!(factor_multivariate_polynomial_with_primes(&input, limits, &short).unwrap(), Outcome::ResourceExhausted(bound) if bound.resource == Resource::Univariate(FactorizationResource::PrimeCandidates))
    );
    let primes = PrimePool::new(&[
        257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359,
        367, 373, 379, 383, 389, 397,
    ])
    .unwrap();
    assert_eq!(
        factor_multivariate_polynomial_with_primes(&input, limits, &primes).unwrap(),
        Outcome::Complete(complete(&input, limits))
    );
    let limits = Limits {
        univariate: crate::FactorizationLimits {
            max_lift_modulus_bits: 65,
            ..limits.univariate
        },
        ..limits
    };
    exhausted(
        &input,
        limits,
        Resource::Univariate(FactorizationResource::LiftModulusBits),
    );
}

#[test]
fn shifted_nonmonic_products_recover_integer_content_at_the_last_axis() {
    let [a, b, c, x] = ["a", "b", "c", "x"].map(Expr::symbol);
    let tail = Expr::add([pow(&a, 2), pow(&b, 2), pow(&c, 2)]);
    let linear = |scale, constant, extra| {
        poly(Expr::add([
            Expr::mul([
                Expr::integer(scale),
                x.clone(),
                Expr::add([a.clone(), b.clone(), Expr::integer(1)]),
            ]),
            tail.clone(),
            Expr::integer(constant),
            extra,
        ]))
    };
    // The projected factors acquire contents 2 and 3. Their leading
    // coefficients also share a nonconstant factor with multiplicity two.
    let p = linear(2, 2, c.clone());
    let q = linear(6, 3, b.clone());
    let input = p.mul(&q).unwrap();
    check(
        &input,
        &[(&p, 1), (&q, 1)],
        Limits::default().with_max_evaluation_points(1),
    );
    check(&input, &[(&p, 1), (&q, 1)], Limits::default());
}
