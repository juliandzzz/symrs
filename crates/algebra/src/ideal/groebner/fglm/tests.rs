use super::*;
use crate::Expr;

use super::super::{GroebnerBasis, f4, fixtures, tests::nonlinear};
use num_bigint::BigInt;
use rayon::ThreadPoolBuilder;

#[test]
fn dense_quotients_match_independent_buchberger_at_scale() {
    let limits = GroebnerLimits::default();
    for powers in [[2, 2, 4], [3, 3, 3], [3, 3, 4]] {
        let system = nonlinear(powers);
        let source = GroebnerBasis::compute_grevlex(system.clone()).unwrap();
        let variables = &source.variables;
        let reducers = source_rows(&source.polynomials, variables);
        let axes = directions(variables.len());
        let ring = QuotientRing::build(&reducers, &axes, &limits).unwrap();
        assert_eq!(
            ring.dimension(),
            powers.into_iter().product::<u32>() as usize
        );
        let run = |threads| {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    modular(&reducers, &axes, variables, &limits, large_prime_fields(40))
                        .unwrap()
                        .expect("certified without fallback")
                })
        };
        let converted = run(4);
        assert_eq!(converted, run(1));
        assert_eq!(
            converted,
            GroebnerBasis::compute_with_stats(system.clone(), limits)
                .unwrap()
                .0
                .polynomials
        );
        let lex = GroebnerBasis::compute(system.clone()).unwrap();
        assert_eq!(lex.order(), MonomialOrder::Lex);
        assert_eq!(lex.polynomials, converted);
        for input in &system {
            assert!(lex.contains(input).unwrap());
        }
    }
}

#[test]
fn unlucky_first_staircase_and_singular_denominator_do_not_pollute_crt() {
    let limits = GroebnerLimits::default();
    let p = BigInt::from(crate::large_primes(1).next().unwrap());
    let q = BigInt::from(crate::large_primes(2).nth(1).unwrap());
    let [x, y] = ["x", "y"].map(Expr::symbol);
    // The first field sees y²=0 instead of y²=p*x; the second cannot
    // represent x²=1/q. Over Q the lex eliminant is y⁴-p²/q.
    let system = [
        Expr::add([
            Expr::mul([Expr::integer(q), x.clone(), x.clone()]),
            Expr::integer(-1),
        ]),
        Expr::add([Expr::mul([y.clone(), y]), Expr::mul([Expr::integer(-p), x])]),
    ]
    .map(|e| Polynomial::from_expr(&e).unwrap());
    let source = GroebnerBasis::compute_grevlex(system.clone()).unwrap();
    let variables = &source.variables;
    let reducers = source_rows(&source.polynomials, variables);
    let axes = directions(variables.len());
    let ring = QuotientRing::build(&reducers, &axes, &limits).unwrap();
    let mut primes = large_prime_fields(3);
    let bad = image(&ring, &axes, &limits, primes.next().unwrap())
        .unwrap()
        .unwrap();
    assert!(ring.image(primes.next().unwrap()).unwrap().is_none());
    let good = image(&ring, &axes, &limits, primes.next().unwrap())
        .unwrap()
        .unwrap();
    assert!(good.standard < bad.standard);
    let run = |count| {
        modular(
            &reducers,
            &axes,
            variables,
            &limits,
            large_prime_fields(count),
        )
        .unwrap()
    };
    assert!(run(3).is_none());
    let certified = run(10).expect("first two unusable fields must not poison the lift");
    assert_eq!(
        certified,
        GroebnerBasis::compute_with_stats(system, limits)
            .unwrap()
            .0
            .polynomials
    );
}

#[test]
fn matching_prime_images_are_not_a_certificate() {
    let limits = GroebnerLimits::default();
    let primes: BigInt = crate::large_primes(2).map(BigInt::from).product();
    // Both initial images give the same *wrong* relation x² = 0.
    let x = Expr::symbol("x");
    let input = Expr::add([Expr::mul([x.clone(), x]), Expr::integer(-primes)]);
    let polynomial = Polynomial::from_expr(&input).unwrap();
    let variables = polynomial.variables();
    let reducers = source_rows(std::slice::from_ref(&polynomial), variables);
    let axes = directions(1);
    let run = |count| {
        modular(
            &reducers,
            &axes,
            variables,
            &limits,
            large_prime_fields(count),
        )
        .unwrap()
    };
    assert!(run(2).is_none());
    assert_eq!(run(8), Some(vec![polynomial]));
}

#[test]
fn wide_lex_border_is_bounded_before_visiting_its_successors() {
    let variables: Vec<_> = (0..16).map(|i| Symbol::new(format!("x{i:02}"))).collect();
    let basis: Vec<_> = variables
        .iter()
        .map(|symbol| Polynomial::from_expr(&Expr::symbol(symbol.name())).unwrap())
        .collect();
    // The quotient has dimension one, but the border has sixteen distinct keys.
    let limits = GroebnerLimits {
        max_total_basis_terms: 16,
        max_reduction_steps: 1,
        ..GroebnerLimits::default()
    };
    assert_eq!(
        convert(&basis, &variables, &limits),
        Err(GroebnerBasisError::ResourceLimit {
            resource: GroebnerResource::BasisTerms,
            limit: 16,
        }),
    );
    let converted = convert(&basis, &variables, &GroebnerLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(converted.len(), basis.len());
    assert!(
        basis
            .iter()
            .all(|polynomial| converted.contains(polynomial))
    );
}

#[test]
fn storage_limit_applies_to_retained_modular_vectors() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let basis =
        ["x", "y"].map(|x| Polynomial::from_expr(&Expr::pow(Expr::symbol(x), 8).unwrap()).unwrap());
    // The 64-coordinate product table fits but the whole echelon does not.
    let limits = GroebnerLimits::default().with_max_total_basis_terms(250);
    assert_eq!(
        convert(&basis, &variables, &limits),
        Err(resource_error(GroebnerResource::BasisTerms, 250))
    );
}

#[test]
fn large_sparse_quotients_change_order_with_many_prime_images() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let [x, y] = ["x", "y"].map(Expr::symbol);
    for (degree, bits) in [(82, 64usize), (138, 128), (148, 512)] {
        // x² = 2 and y^n = c*x already form a reduced grevlex basis.
        // The lex eliminant y^(2n) - 2c² is much taller than either input.
        let c = (BigInt::one() << bits) + 1u8;
        let yn = Expr::pow(y.clone(), degree).unwrap();
        let source = [
            Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-2)]),
            Expr::add([yn.clone(), Expr::mul([Expr::integer(-&c), x.clone()])]),
        ]
        .map(|e| Polynomial::from_expr(&e).unwrap());
        let expected = [
            Expr::add([
                Expr::pow(y.clone(), 2 * degree).unwrap(),
                Expr::integer(-(&c * &c * 2u8)),
            ]),
            Expr::add([x.clone(), Expr::mul([Expr::rational(-1, c).unwrap(), yn])]),
        ]
        .map(|e| Polynomial::from_expr(&e).unwrap());
        let limits = GroebnerLimits::default()
            .with_max_total_basis_terms(24 * degree)
            .with_max_coefficient_bits((2 * bits + 2) as u64);
        let reducers = source_rows(&source, &variables);
        let run = |n| {
            modular(
                &reducers,
                &directions(2),
                &variables,
                &limits,
                large_prime_fields(n),
            )
            .unwrap()
        };
        assert!(run(3).is_none());
        assert_eq!(
            convert(&source, &variables, &limits).unwrap().unwrap(),
            expected
        );
    }
}

#[test]
fn sparse_modular_walk_fits_linear_storage_at_scale() {
    for degree in [8, 16, 24] {
        let limits = GroebnerLimits::default().with_max_total_basis_terms(12 * degree * degree);
        let basis = ["x", "y"].map(|x| {
            let power = Expr::pow(Expr::symbol(x), degree).unwrap();
            Polynomial::from_expr(&power).unwrap()
        });
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let reducers = source_rows(&basis, &variables);
        let converted = modular(
            &reducers,
            &directions(2),
            &variables,
            &limits,
            large_prime_fields(2),
        )
        .unwrap()
        .expect("two images certify even beyond the dense budget");
        assert_eq!(converted, vec![basis[1].clone(), basis[0].clone()]);
    }
}

fn projection(
    ring: &QuotientRing,
    axes: &[PackedMonomial],
    limits: &GroebnerLimits,
) -> Option<LexImage> {
    let field = large_prime_fields(1).next().unwrap();
    let table = ring.image(field).unwrap().unwrap();
    let (storage, mut stats) = ring.budget();
    wiedemann::shape(&table, axes, limits, storage, &mut stats).unwrap()
}

#[test]
fn block_projection_distinguishes_katsura_from_cyclic() {
    let limits = GroebnerLimits::default();
    for (input, d, shape) in [
        (fixtures::katsura(5), 32, true),
        (fixtures::cyclic(5), 70, false),
    ] {
        let source = GroebnerBasis::compute_grevlex(input).unwrap();
        let axes = directions(source.variables.len());
        let reducers = source_rows(&source.polynomials, &source.variables);
        let ring = QuotientRing::build(&reducers, &axes, &limits).unwrap();
        assert_eq!(ring.dimension(), d);
        let projected = projection(&ring, &axes, &limits);
        assert_eq!(projected.is_some(), shape);
        let field = large_prime_fields(1).next().unwrap();
        let table = ring.image(field).unwrap().unwrap();
        let (storage, stats) = ring.budget();
        let reference = walk(&table, &axes, &limits, storage, stats).unwrap();
        let actual = if shape {
            projected
        } else {
            image(&ring, &axes, &limits, field).unwrap()
        };
        assert_eq!(actual, reference);
    }
}

#[test]
fn separator_graph_and_multiple_roots_match_direct_lex_engines() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let p = |e| Polynomial::from_expr(&e).unwrap();
    let sub = |a, b| Expr::add([a, Expr::mul([Expr::integer(-1), b])]);
    let pow = |base: &Expr, degree| Expr::pow(base.clone(), degree).unwrap();
    let grid = vec![
        p(sub(pow(&x, 4), Expr::integer(2))),
        p(sub(pow(&y, 8), Expr::integer(3))),
    ];
    let mut separated = grid.clone();
    separated.push(p(sub(z, Expr::add([x.clone(), y.clone()]))));
    let graph = p(sub(pow(&y, 16), x.clone()));
    let nilpotent = vec![p(pow(&x, 2)), graph.clone()];
    let repeated = vec![p(pow(&sub(x, Expr::integer(1)), 2)), graph];
    let limits = GroebnerLimits::default();
    for (input, shape) in [
        (grid, false),
        (separated, true),
        (nilpotent, true),
        (repeated, true),
    ] {
        let source = GroebnerBasis::compute_grevlex(input.clone()).unwrap();
        let axes = directions(source.variables.len());
        let reducers = source_rows(&source.polynomials, &source.variables);
        let ring = QuotientRing::build(&reducers, &axes, &limits).unwrap();
        assert_eq!(ring.dimension(), 32);
        assert_eq!(projection(&ring, &axes, &limits).is_some(), shape);
        let converted = convert(&source.polynomials, &source.variables, &limits)
            .unwrap()
            .unwrap();
        let direct = f4::compute(&input, &source.variables, MonomialOrder::Lex, limits).unwrap();
        assert_eq!(converted, direct);
        let (exact, _) = GroebnerBasis::compute_with_stats(input, limits).unwrap();
        assert_eq!(converted, exact.polynomials);
    }
}

#[test]
fn exact_shape_certificate_rejects_matching_unlucky_primes() {
    let product: BigInt = crate::large_primes(2).map(BigInt::from).product();
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let [x, y] = ["x", "y"].map(Expr::symbol);
    // The projected eliminant is t^32 at both primes but not over Q.
    let source = [
        Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-product)]),
        Expr::add([Expr::pow(y, 16).unwrap(), Expr::mul([Expr::integer(-1), x])]),
    ]
    .map(|e| Polynomial::from_expr(&e).unwrap());
    let limits = GroebnerLimits::default();
    let rows = source_rows(&source, &variables);
    assert!(
        modular(
            &rows,
            &directions(2),
            &variables,
            &limits,
            large_prime_fields(2)
        )
        .unwrap()
        .is_none()
    );
    let certified = convert(&source, &variables, &limits).unwrap().unwrap();
    let (exact, _) = GroebnerBasis::compute_with_stats(source, limits).unwrap();
    assert_eq!(certified, exact.polynomials);
}

// x^n = 2, h(y) = x. T_y has O(D) entries but its powers fill in.
fn feedback(n: usize) -> [Polynomial; 2] {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let minus = |v| Expr::mul([Expr::integer(-1), v]);
    [
        Expr::add([Expr::pow(x.clone(), n).unwrap(), Expr::integer(-2)]),
        Expr::add([
            Expr::pow(y.clone(), n).unwrap(),
            minus(Expr::pow(y.clone(), n - 1).unwrap()),
            minus(y),
            minus(x),
            Expr::integer(-1),
        ]),
    ]
    .map(|e| Polynomial::from_expr(&e).unwrap())
}

#[test]
fn dense_krylov_powers_certify_in_linear_storage() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let axes = directions(2);
    for n in [8, 12, 16] {
        let d = n * n;
        let limits = GroebnerLimits::default().with_max_total_basis_terms(12 * d);
        let source = feedback(n);
        let rows = source_rows(&source, &variables);
        let ring = QuotientRing::build(&rows, &axes, &limits).unwrap();
        let projected = projection(&ring, &axes, &limits).unwrap();
        assert_eq!(projected.standard.len(), d);
        let converted = convert(&source, &variables, &limits).unwrap().unwrap();
        let x = Polynomial::from_expr(&Expr::symbol("x")).unwrap();
        let h = source[1].add(&x);
        let eliminant = Polynomial::from_expr(&Expr::pow(h.to_expr(), n).unwrap()).unwrap();
        let two = Polynomial::one().add(&Polynomial::one());
        assert_eq!(converted, vec![eliminant - two, x - h]);
    }
}

#[test]
fn projection_honors_cancellation_and_budget() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let axes = directions(2);
    let limits = GroebnerLimits::default();
    let rows = source_rows(&feedback(8), &variables);
    let ring = QuotientRing::build(&rows, &axes, &limits).unwrap();
    let table = ring
        .image(large_prime_fields(1).next().unwrap())
        .unwrap()
        .unwrap();
    let (storage, stats) = ring.budget();
    let run = |limits| wiedemann::shape(&table, &axes, &limits, storage, &mut stats.clone());
    let steps = stats.reduction_steps + ring.dimension();
    assert_eq!(
        run(limits.with_max_reduction_steps(steps)),
        Err(resource_error(GroebnerResource::ReductionSteps, steps))
    );
    let space = storage + 2 * ring.dimension();
    assert_eq!(
        run(limits.with_max_total_basis_terms(space)),
        Err(resource_error(GroebnerResource::BasisTerms, space))
    );
    let result = symrs_core::with_timeout(std::time::Duration::ZERO, || run(limits));
    assert_eq!(
        result,
        Err(GroebnerBasisError::Cancelled(
            symrs_core::Cancelled::timeout()
        ))
    );
}

#[test]
#[ignore = "manual kernel timings, run with --release --ignored --nocapture"]
fn measure_projection_against_walk() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let axes = directions(2);
    let limits = GroebnerLimits::unbounded();
    let field = large_prime_fields(1).next().unwrap();
    for n in [8, 12, 16, 24, 32] {
        let rows = source_rows(&feedback(n), &variables);
        let ring = QuotientRing::build(&rows, &axes, &limits).unwrap();
        let table = ring.image(field).unwrap().unwrap();
        let (storage, stats) = ring.budget();
        let mut timings = Vec::new();
        for _ in 0..3 {
            let now = std::time::Instant::now();
            let projected = wiedemann::shape(&table, &axes, &limits, storage, &mut stats.clone())
                .unwrap()
                .unwrap();
            let fast = now.elapsed();
            let now = std::time::Instant::now();
            let reference = walk(&table, &axes, &limits, storage, stats.clone())
                .unwrap()
                .unwrap();
            let baseline = now.elapsed();
            assert_eq!(projected, reference);
            timings.push((fast, baseline));
        }
        timings.sort_unstable();
        let fast = timings[1].0;
        timings.sort_unstable_by_key(|t| t.1);
        let baseline = timings[1].1;
        eprintln!(
            "D={} projected={fast:?} walk={baseline:?}",
            ring.dimension()
        );
    }
}
