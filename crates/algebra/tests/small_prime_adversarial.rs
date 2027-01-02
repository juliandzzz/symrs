//! Adversarial images, exact certificates, and exhaustion with tiny prime pools.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::factorization::{
    FactorizationLimits, FactorizationOutcome, FactorizationResource,
    factor_univariate_polynomial_with_primes,
};
use symrs_algebra::linear::solve_sparse_rational_modular_with_primes;
use symrs_algebra::modular::PrimePool;
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationLimits, MultivariateFactorizationOutcome,
    MultivariateFactorizationResource, factor_multivariate_polynomial_with_primes,
};
use symrs_algebra::{
    CompactPoly, Expr, FiniteFieldPolynomial, ModularSolveLimits, Polynomial, PrimeField,
    RationalFunction, SparseRationalFunctionMatrix, Symbol, UniPolynomial, crt_bigint,
    reconstruct_rational, reconstruct_univariate_rational_zp64,
};

const PRIMES: [u64; 9] = [5, 7, 11, 13, 17, 19, 23, 29, 31];
const BAD_PRODUCT: i64 = 5 * 7 * 11;

#[test]
fn signed_integer_and_rational_images_are_public_and_reject_poles() {
    for p in [5, 101, 18_446_744_073_709_551_557_u64] {
        let field = symrs_algebra::Zp64::new(p).unwrap();
        let multiple = BigInt::from(p) << 311_usize;
        let numerator = -&multiple - BigInt::from(3);
        assert_eq!(field.reduce_bigint(&numerator), p - 3);
        let fraction = BigRational::new(numerator.clone(), 2.into());
        assert_eq!(field.reduce_rational(&fraction), Some((p - 3) / 2));
        assert_eq!(
            field.reduce_rational(&BigRational::from_integer(numerator)),
            Some(p - 3)
        );
        assert_eq!(
            field.reduce_rational(&BigRational::new(BigInt::one(), multiple)),
            None
        );
    }
}

#[test]
fn prime_pool_preserves_order_and_rejects_nonfields_and_repeated_characteristics() {
    assert!(PrimePool::new(&[5, 9]).is_none());
    assert!(PrimePool::new(&[5, 7, 5]).is_none());
    assert!(PrimePool::new(&[1]).is_none());
    let pool = pool(&[31, 5, 11]);
    assert!(
        pool.fields()
            .map(|field| field.characteristic())
            .eq([31, 5, 11])
    );
}

#[test]
fn compact_gcd_matches_exact_prs_and_rational_normalization_in_128_adversarial_cases() {
    let unlucky = pool(&PRIMES[..3]);
    let all = pool(&PRIMES);
    let exact = pool(&[]);
    for index in 1..=128 {
        let (a, b, common_content) = if index % 2 == 0 {
            // The true GCD is one, but the distinct monic quadratics coincide
            // in each of the first three fields, so their image GCD has degree two.
            ([index, 1, 1], [index + BAD_PRODUCT, 1, 1], 1)
        } else {
            // Clear integer contents 35 and 55 first; both primitive inputs
            // still lose their quadratic term in each of the first three fields.
            (
                [35 * index, 35, 35 * BAD_PRODUCT],
                [55 * (index + 1), 55, 55 * BAD_PRODUCT],
                5,
            )
        };
        for &p in &PRIMES[..3] {
            if common_content == 1 {
                let a = univariate_mod(&a, p);
                let b = univariate_mod(&b, p);
                assert_eq!(a.gcd(&b).unwrap().degree(), Some(2));
            } else {
                assert_eq!(univariate_mod(&a.map(|c| c / 35), p).degree(), Some(1));
                assert_eq!(univariate_mod(&b.map(|c| c / 55), p).degree(), Some(1));
            }
        }
        let left = univariate(&a);
        let right = univariate(&b);
        assert_eq!(left.gcd(&right), UniPolynomial::one());
        let (left, right) = (compact_univariate(&left), compact_univariate(&right));
        let (numerator, denominator) = (left.to_polynomial(), right.to_polynomial());
        let leading = denominator.terms().next_back().unwrap().1;
        let scale =
            polynomial(Expr::rational(leading.denom().clone(), leading.numer().clone()).unwrap());
        let reduced = RationalFunction::new(numerator.clone(), denominator.clone()).unwrap();
        assert_eq!(reduced.numerator(), &numerator.mul(&scale).unwrap());
        assert_eq!(reduced.denominator(), &denominator.mul(&scale).unwrap());
        let prs = left.gcd_zp64_with_primes(&right, &exact).unwrap();
        assert_eq!(prs.to_polynomial().to_expr(), Expr::integer(common_content));
        for fields in [&unlucky, &all] {
            let actual = left.gcd_zp64_with_primes(&right, fields).unwrap();
            assert_eq!(actual, prs, "case {index}");
            assert!(left.div_exact(&actual).unwrap().is_some());
            assert!(right.div_exact(&actual).unwrap().is_some());
        }
    }
}

#[test]
fn compact_gcd_does_not_promote_frobenius_aliases_to_exact_factors() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let left = compact(&polynomial(Expr::add([x.clone(), y.clone()])));
    for p in PRIMES {
        // On the whole field x^p + y and x + y give the same evaluations,
        // but x + y does not divide x^p + y in the polynomial ring.
        let right = compact(&polynomial(Expr::add([
            Expr::pow(x.clone(), p as u32).unwrap(),
            y.clone(),
        ])));
        let gcd = left.gcd_zp64_with_primes(&right, &pool(&[p])).unwrap();
        assert_eq!(gcd.to_polynomial().to_expr(), Expr::integer(1));
    }
}

#[test]
fn compact_gcd_rejects_consecutive_excess_degree_images() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let factor = polynomial(Expr::add([
        x.clone(),
        Expr::mul([Expr::integer(2), y]),
        Expr::integer(137),
    ]));
    let x2 = Expr::pow(x, 2).unwrap();
    let left = factor
        .mul(&polynomial(Expr::add([x2.clone(), Expr::integer(2)])))
        .unwrap();
    let right = factor
        .mul(&polynomial(Expr::add([x2, Expr::integer(2 + BAD_PRODUCT)])))
        .unwrap();
    let (left, right) = (compact(&left), compact(&right));
    for fields in [
        pool(&[]),
        pool(&PRIMES[..3]),
        pool(&PRIMES),
        pool(&[18_446_744_073_709_551_557]),
    ] {
        let actual = left.gcd_zp64_with_primes(&right, &fields).unwrap();
        assert_eq!(actual, compact(&factor));
        assert!(left.div_exact(&actual).unwrap().is_some());
        assert!(right.div_exact(&actual).unwrap().is_some());
    }
}

#[test]
fn compact_gcd_recovers_shared_factor_across_incompatible_images() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let factor = polynomial(Expr::add([z, Expr::integer(1)]));
    let x3 = Expr::pow(x, 3).unwrap();
    let y6 = Expr::pow(y, 6).unwrap();
    let product = |constant| {
        factor
            .mul(&polynomial(Expr::add([
                x3.clone(),
                y6.clone(),
                Expr::integer(constant),
            ])))
            .unwrap()
    };
    let (left, right) = (product(2), product(2 + BAD_PRODUCT));
    let (left, right) = (compact(&left), compact(&right));
    for fields in [pool(&[]), pool(&PRIMES[..3]), pool(&PRIMES)] {
        let actual = left.gcd_zp64_with_primes(&right, &fields).unwrap();
        assert_eq!(actual.to_polynomial().to_expr(), factor.to_expr());
        assert!(left.div_exact(&actual).unwrap().is_some());
        assert!(right.div_exact(&actual).unwrap().is_some());
    }
}

#[test]
fn factorization_lifts_true_splits_and_rejects_false_splits_at_every_tiny_prime() {
    for p in PRIMES {
        let primes = pool(&[p]);
        let p = p as i64;
        // p² + 1 lies strictly between consecutive squares. The image is
        // (x−1)(x+1), but exhaustive recombination must reject both lifts.
        let irreducible = [-(p * p + 1), 0, 1];
        assert_eq!(
            univariate_factor_degrees_mod(&irreducible, p as u64),
            Some(vec![1, 1])
        );
        assert_factors(
            &irreducible,
            &primes,
            &[polynomial_univariate(&irreducible)],
        );

        let m = p * 1234;
        let product = [-m * (2 * m + 1), m + 1, 1];
        assert_factors(
            &product,
            &primes,
            &[
                polynomial_univariate(&[-m, 1]),
                polynomial_univariate(&[2 * m + 1, 1]),
            ],
        );
    }
}

#[test]
fn factorization_declines_square_free_collapse_and_retries_the_next_prime() {
    for p in PRIMES {
        let repeated_image = [0, p as i64, 1];
        assert_eq!(univariate_factor_degrees_mod(&repeated_image, p), None);
        let collapsed = factor_univariate_polynomial_with_primes(
            &polynomial_univariate(&repeated_image),
            FactorizationLimits::default(),
            &pool(&[p]),
        )
        .unwrap();
        assert!(
            matches!(collapsed, FactorizationOutcome::ResourceExhausted(limit) if limit.resource == FactorizationResource::PrimeCandidates)
        );
        assert_factors(
            &repeated_image,
            &pool(&[p, 37]),
            &[
                polynomial_univariate(&[0, 1]),
                polynomial_univariate(&[p as i64, 1]),
            ],
        );
    }
    // Inseparability with an identically zero derivative, rather than a
    // merely repeated root. Eisenstein at 5 proves irreducibility over Q.
    let eisenstein = [-5, 0, 0, 0, 0, 1];
    assert_eq!(univariate_factor_degrees_mod(&eisenstein, 5), None);
    assert_factors(
        &eisenstein,
        &pool(&[5, 7]),
        &[polynomial_univariate(&eisenstein)],
    );
}

#[test]
fn swinnerton_dyer_uses_complete_recombination_not_modular_split_patterns() {
    // Minimal polynomial of sqrt(2)+sqrt(3); the field has degree four and
    // a Klein-four Galois group, so no unramified prime gives an irreducible image.
    let swinnerton_dyer = [1, 0, -10, 0, 1];
    let input = polynomial_univariate(&swinnerton_dyer);
    for p in PRIMES {
        let degrees = univariate_factor_degrees_mod(&swinnerton_dyer, p).unwrap();
        assert!(degrees.iter().all(|&degree| degree <= 2));
        assert_factors(&swinnerton_dyer, &pool(&[p]), std::slice::from_ref(&input));
    }
    let p23 = pool(&[23]);
    assert_eq!(
        univariate_factor_degrees_mod(&swinnerton_dyer, 23),
        Some(vec![1; 4])
    );
    let insufficient = FactorizationLimits {
        max_recombination_subsets: 6,
        ..FactorizationLimits::default()
    };
    assert!(
        matches!(factor_univariate_polynomial_with_primes(&input, insufficient, &p23).unwrap(), FactorizationOutcome::ResourceExhausted(limit) if limit.resource == FactorizationResource::RecombinationSubsets)
    );
}

#[test]
fn multivariate_factorization_passes_primes_to_each_kronecker_image() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    for p in PRIMES {
        let c = (p * p - 1) / 4;
        // x+y−c maps to t²+t−c (discriminant p²), which has a double
        // root mod p. It is linear and irreducible before encoding.
        let affine = polynomial(Expr::add([
            x.clone(),
            y.clone(),
            Expr::integer(-(c as i64)),
        ]));
        let limits = MultivariateFactorizationLimits::default();
        let collapsed =
            factor_multivariate_polynomial_with_primes(&affine, limits, &pool(&[p])).unwrap();
        assert!(
            matches!(collapsed, MultivariateFactorizationOutcome::ResourceExhausted(limit) if limit.resource == MultivariateFactorizationResource::Univariate(FactorizationResource::PrimeCandidates))
        );
        let MultivariateFactorizationOutcome::Complete(result) =
            factor_multivariate_polynomial_with_primes(&affine, limits, &pool(&[p, 37])).unwrap()
        else {
            panic!("a good Kronecker prime should certify the affine factor");
        };
        assert_eq!(result.factors().len(), 1);
        assert_eq!(result.factors()[0].polynomial(), &affine);
        assert_eq!(result.factors()[0].multiplicity(), 1);
    }
}

#[test]
fn sparse_solve_isolates_rank_drops_and_skips_coefficient_denominator_primes() {
    let limits = ModularSolveLimits::new(PRIMES.len(), 0);
    let expected = vec![rational(4001, 2003), rational(1, 1)];
    // Separate matrices ensure the denominator rejection does not mask the
    // rank loss. Both are invertible over Q; the first has rank one mod 5,7,11.
    for coefficient in [rational(BAD_PRODUCT, 1), rational(1, BAD_PRODUCT)] {
        let a = SparseRationalFunctionMatrix::from_triplets(
            2,
            2,
            [(0, 0, coefficient.clone()), (1, 1, rational(1, 1))],
        )
        .unwrap();
        let b = [coefficient.mul(&expected[0]).unwrap(), expected[1].clone()];
        for count in 0..PRIMES.len() {
            assert_eq!(
                solve_sparse_rational_modular_with_primes(&a, &b, limits, &pool(&PRIMES[..count])),
                None,
                "prefix length {count}"
            );
        }
        let found =
            solve_sparse_rational_modular_with_primes(&a, &b, limits, &pool(&PRIMES)).unwrap();
        let exact_b = SparseRationalFunctionMatrix::from_triplets(
            2,
            1,
            [(0, 0, b[0].clone()), (1, 0, b[1].clone())],
        )
        .unwrap();
        let exact = a.solve(&exact_b).unwrap();
        assert_eq!(found, expected);
        for (row, value) in found.iter().enumerate() {
            assert_eq!(exact.get(row, 0), Some(value));
        }
        assert_eq!(coefficient.mul(&found[0]).unwrap(), b[0]);
        assert_eq!(found[1], b[1]);
    }
}

#[test]
fn sparse_solve_never_returns_a_wang_candidate_that_only_solves_the_image() {
    // mod 5, Wang returns 1 (inside its uniqueness bound), but x = 1 does
    // not solve the exact system. The accumulated modulus eventually yields 6.
    let a = SparseRationalFunctionMatrix::identity(1).unwrap();
    let b = [rational(6, 1)];
    let limits = ModularSolveLimits::new(PRIMES.len(), 0);
    assert_eq!(
        reconstruct_rational(&1.into(), &5.into()),
        Some(BigRational::one())
    );
    assert_eq!(
        solve_sparse_rational_modular_with_primes(&a, &b, limits, &pool(&[5])),
        None
    );
    assert_eq!(
        solve_sparse_rational_modular_with_primes(&a, &b, limits, &pool(&PRIMES)),
        Some(b.into())
    );
}

#[test]
fn sparse_solve_tries_the_last_distinct_nodes_between_interpolation_fit_sizes() {
    let a = SparseRationalFunctionMatrix::identity(1).unwrap();
    let t = RationalFunction::variable(Symbol::new("t"));
    // Only the fifth node can give a fit of total degree three and a holdout.
    let b = [t.pow(3).unwrap().add(&t).unwrap()];
    assert_eq!(
        solve_sparse_rational_modular_with_primes(
            &a,
            &b,
            ModularSolveLimits::new(1, 8),
            &pool(&[5])
        ),
        Some(b.into())
    );
}

#[test]
fn crt_wang_and_rational_interpolation_use_caller_supplied_tiny_images() {
    let fields = pool(&PRIMES);
    let fraction = BigRational::new(4001.into(), 2003.into());
    let mut congruences = Vec::new();
    for field in fields.fields() {
        let p = field.characteristic();
        let image = field.div(4001 % p, 2003 % p).unwrap();
        congruences.push((BigInt::from(image), BigInt::from(p)));
        let (residue, modulus) = crt_bigint(&congruences).unwrap();
        assert_eq!(&residue % p, BigInt::from(image));
        if p <= 17 {
            assert_ne!(
                reconstruct_rational(&residue, &modulus),
                Some(fraction.clone())
            );
        } else if p == 31 {
            assert_eq!(
                reconstruct_rational(&residue, &modulus),
                Some(fraction.clone())
            );
        }

        // Recover (t+2)/(t+1) at four distinct non-poles, including one holdout.
        let samples = (0..4)
            .map(|t| (t, field.div((t + 2) % p, t + 1).unwrap()))
            .collect::<Vec<_>>();
        let (fit, holdout) = samples.split_at(3);
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, fit, 1, 1, holdout[0]),
            Some((vec![2, 1], vec![1, 1]))
        );
        let (t, y) = holdout[0];
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, fit, 1, 1, (t, field.add(y, 1))),
            None
        );
        assert_eq!(
            reconstruct_univariate_rational_zp64(field, fit, 1, 1, fit[0]),
            None
        );
    }
    congruences.push(congruences[0].clone());
    assert_eq!(crt_bigint(&congruences), None);
}

fn pool(primes: &[u64]) -> PrimePool {
    PrimePool::new(primes).unwrap()
}

fn polynomial(expression: Expr) -> Polynomial {
    Polynomial::from_expr(&expression).unwrap()
}

fn univariate(coefficients: &[i64]) -> UniPolynomial {
    UniPolynomial::from_coefficients(
        coefficients
            .iter()
            .map(|&c| BigRational::from_integer(c.into())),
    )
}

fn polynomial_univariate(coefficients: &[i64]) -> Polynomial {
    univariate(coefficients).to_polynomial(&Symbol::new("x"))
}

fn compact_univariate(polynomial: &UniPolynomial) -> CompactPoly {
    compact(&polynomial.to_polynomial(&Symbol::new("x")))
}

fn compact(polynomial: &Polynomial) -> CompactPoly {
    CompactPoly::from_polynomial(polynomial).0
}

fn univariate_mod(coefficients: &[i64], prime: u64) -> FiniteFieldPolynomial {
    let coefficients: Vec<BigInt> = coefficients.iter().copied().map(BigInt::from).collect();
    let field = PrimeField::new(prime).unwrap();
    FiniteFieldPolynomial::from_integer_coefficients(field, &coefficients).unwrap()
}

fn univariate_factor_degrees_mod(coefficients: &[i64], prime: u64) -> Option<Vec<usize>> {
    let image = univariate_mod(coefficients, prime);
    let mut degrees: Vec<_> = image
        .factor_squarefree_monic()
        .unwrap()?
        .iter()
        .map(|factor| factor.degree().unwrap())
        .collect();
    degrees.sort_unstable();
    Some(degrees)
}

fn assert_factors(coefficients: &[i64], primes: &PrimePool, expected: &[Polynomial]) {
    let input = polynomial_univariate(coefficients);
    let FactorizationOutcome::Complete(result) =
        factor_univariate_polynomial_with_primes(&input, FactorizationLimits::default(), primes)
            .unwrap()
    else {
        panic!("expected complete factorization of {coefficients:?} with {primes:?}");
    };
    assert_eq!(result.unit(), &BigRational::one());
    assert_eq!(result.factors().len(), expected.len());
    let mut reconstructed = Polynomial::one();
    for factor in result.factors() {
        assert!(expected.contains(factor.polynomial()));
        assert_eq!(factor.multiplicity(), 1);
        reconstructed = reconstructed.mul(factor.polynomial()).unwrap();
    }
    assert_eq!(reconstructed, input);
}

fn rational(numerator: i64, denominator: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::new(numerator.into(), denominator.into()))
}
