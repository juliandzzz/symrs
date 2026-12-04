#[path = "../src/ideal/groebner/fixtures.rs"]
mod fixtures;

use fixtures::{cyclic, katsura};

use num_bigint::BigInt;
use rayon::ThreadPoolBuilder;
use symrs_algebra::groebner::MonomialOrder;
use symrs_algebra::{Expr, GroebnerBasis, GroebnerLimits, Polynomial, Symbol, large_primes};

#[test]
fn degenerate_ideals_agree_with_exact_buchberger() {
    let [x, y, z, w] = ["x", "y", "z", "w"].map(Expr::symbol);
    let x2 = power(&x, 2);
    let y2 = power(&y, 2);
    let umbrella = sub(x2.clone(), product([y2.clone(), z.clone()]));
    let ideals = [
        vec![x2.clone(), sub(y2.clone(), x.clone())],
        vec![
            sub(product([x.clone(), z.clone()]), y2.clone()),
            sub(
                product([x.clone(), w.clone()]),
                product([y.clone(), z.clone()]),
            ),
            sub(product([y.clone(), w]), power(&z, 2)),
        ],
        vec![umbrella.clone(), product([z.clone(), umbrella])],
        vec![
            product([x.clone(), z.clone()]),
            product([y.clone(), z.clone()]),
            sub(x2.clone(), y2),
        ],
        vec![
            sub(sum([x2, y.clone()]), Expr::integer(1)),
            sub(sum([product([x.clone(), y]), z.clone()]), Expr::integer(1)),
            sub(power(&z, 2), x),
        ],
    ];
    for generators in ideals {
        compare_with_buchberger(&polynomials(generators));
    }
}

#[test]
fn rejects_primes_with_bad_denominators_leaders_or_pivots() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let prime = BigInt::from(large_primes(1).next().unwrap());
    let same_leading_term = sum([x.clone(), y.clone()]);
    let collisions = [
        sum([x.clone(), product([Expr::integer(&prime + 1), y.clone()])]),
        sum([
            product([Expr::integer(prime.clone()), x.clone()]),
            y.clone(),
        ]),
        sum([x, product([Expr::rational(1, prime).unwrap(), y])]),
    ];
    for second in collisions {
        let generators = polynomials([same_leading_term.clone(), second]);
        let (lex, grevlex) = compare_with_buchberger(&generators);
        assert_eq!(grevlex.len(), 2);
        assert!(lex.same_basis(&grevlex));
    }
}

#[test]
fn lifts_rationals_that_need_more_than_two_prime_images() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let numerator: BigInt = (BigInt::from(1) << 100) + 1;
    let denominator: BigInt = (BigInt::from(1) << 95) + 1;
    let generators = polynomials([
        sub(
            x,
            product([Expr::rational(numerator, denominator).unwrap(), y.clone()]),
        ),
        sub(power(&y, 2), Expr::integer(2)),
    ]);
    compare_with_buchberger(&generators);
}

#[test]
fn cyclic_4() {
    let (lex, grevlex) = compare_with_buchberger(&cyclic(4));
    let variables = symbols("x", 4);
    assert!(!lex.is_zero_dimensional(&variables));
    assert!(!grevlex.is_zero_dimensional(&variables));
}

#[test]
fn katsura_4() {
    let (lex, grevlex) = compare_with_buchberger(&katsura(4));
    let variables = symbols("u", 5);
    assert!(lex.is_zero_dimensional(&variables));
    assert!(grevlex.is_zero_dimensional(&variables));
}

#[test]
fn cyclic_5() {
    let generators = cyclic(5);
    let (lex, grevlex) = compute_large_fixture(&generators);
    assert_finite_ideal_equality(&generators, [&lex, &grevlex], &symbols("x", 5), 70);
    assert_eq!(univariate_degree(&lex, "x04"), 15);
}

#[test]
fn katsura_5() {
    let generators = katsura(5);
    let (lex, grevlex) = compute_large_fixture(&generators);
    assert_finite_ideal_equality(&generators, [&lex, &grevlex], &symbols("u", 6), 32);
    assert_eq!(univariate_degree(&lex, "u05"), 32);
}

#[test]
fn f4_is_deterministic_across_thread_counts_and_generator_order() {
    let generators = katsura(4);
    let compute = |threads, input| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| GroebnerBasis::compute_grevlex(input).unwrap())
    };
    let serial = compute(1, generators.clone());
    let parallel = compute(4, generators.iter().rev().cloned().collect::<Vec<_>>());
    assert!(serial.same_basis(&parallel));
}

fn compute_large_fixture(generators: &[Polynomial]) -> (GroebnerBasis, GroebnerBasis) {
    let lex = GroebnerBasis::compute(generators.iter().cloned()).unwrap();
    let grevlex = GroebnerBasis::compute_grevlex(generators.iter().cloned()).unwrap();
    (lex, grevlex)
}

fn compare_with_buchberger(generators: &[Polynomial]) -> (GroebnerBasis, GroebnerBasis) {
    let limits = GroebnerLimits::default();
    let (reference, _) =
        GroebnerBasis::compute_with_stats(generators.iter().cloned(), limits).unwrap();
    let lex =
        GroebnerBasis::compute_with_order(generators.iter().cloned(), MonomialOrder::Lex, limits)
            .unwrap();
    let grevlex = GroebnerBasis::compute_grevlex(generators.iter().cloned()).unwrap();
    assert_eq!(lex.order(), MonomialOrder::Lex);
    assert_eq!(grevlex.order(), MonomialOrder::Grevlex);
    assert!(lex.same_basis(&reference));
    assert_ideal_equality(&reference, &grevlex);
    (lex, grevlex)
}

fn assert_ideal_equality(first: &GroebnerBasis, second: &GroebnerBasis) {
    for (basis, other) in [(first, second), (second, first)] {
        basis.for_each_polynomial(|polynomial| assert!(other.contains(polynomial).unwrap()));
    }
}

fn assert_finite_ideal_equality(
    generators: &[Polynomial],
    bases: [&GroebnerBasis; 2],
    variables: &[Symbol],
    dimension: usize,
) {
    // Each basis contains the input ideal. Equal quotient dimensions certify
    // equality when the grevlex basis is the independent Buchberger reference.
    for basis in bases {
        assert!(basis.is_zero_dimensional(variables));
        for generator in generators {
            assert!(basis.contains(generator).unwrap());
        }
        let heads = basis.leading_monomials(variables).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        let mut pending = vec![vec![0_u32; variables.len()]];
        while let Some(monomial) = pending.pop() {
            if heads
                .iter()
                .any(|head| head.iter().zip(&monomial).all(|(a, b)| a <= b))
                || !seen.insert(monomial.clone())
            {
                continue;
            }
            assert!(seen.len() <= dimension);
            for i in 0..variables.len() {
                let mut next = monomial.clone();
                next[i] += 1;
                pending.push(next);
            }
        }
        assert_eq!(seen.len(), dimension);
    }
}

fn univariate_degree(basis: &GroebnerBasis, variable: &str) -> u32 {
    basis
        .univariate_eliminant(&Symbol::new(variable))
        .unwrap()
        .terms()
        .map(|(m, _)| m[0])
        .max()
        .unwrap()
}

fn symbols(prefix: &str, n: usize) -> Vec<Symbol> {
    (0..n)
        .map(|i| Symbol::new(format!("{prefix}{i:02}")))
        .collect()
}

fn power(base: &Expr, degree: u32) -> Expr {
    Expr::pow(base.clone(), degree).unwrap()
}

fn sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(terms)
}

fn product(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::mul(terms)
}

fn sub(left: Expr, right: Expr) -> Expr {
    sum([left, product([Expr::integer(-1), right])])
}

fn polynomials(expressions: impl IntoIterator<Item = Expr>) -> Vec<Polynomial> {
    expressions
        .into_iter()
        .map(|expression| Polynomial::from_expr(&expression).unwrap())
        .collect()
}
