use std::collections::BTreeMap;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use rayon::ThreadPoolBuilder;
use symrs_algebra::ntheory::*;

#[test]
fn primality_rejects_carmichael_and_strong_pseudoprimes() {
    for n in [
        0,
        1,
        4,
        561,
        1105,
        1729,
        2465,
        2821,
        6601,
        3_825_123_056_546_413_051,
    ] {
        assert!(!is_prime(&u(n)), "{n}");
    }
    for n in [2, 3, 5, 101, 2_147_483_647, 18_446_744_073_709_551_557] {
        assert!(is_prime(&u(n)), "{n}");
    }
    let mersenne = (BigUint::from(1u8) << 127usize) - 1u8;
    assert!(is_prime(&mersenne));
    assert!(!is_prime(&mersenne.pow(2)));
    assert!(!is_prime(&BigUint::from(
        318_665_857_834_031_151_167_461u128
    )));
}

#[test]
fn neighbor_and_count_boundaries_include_the_u64_transition() {
    assert_eq!(next_prime(&u(0)), u(2));
    assert_eq!(next_prime(&u(2)), u(3));
    assert_eq!(prev_prime(&u(2)), None);
    assert_eq!(prev_prime(&u(3)), Some(u(2)));
    let first_large = BigUint::from(18_446_744_073_709_551_629u128);
    let last_small = u(18_446_744_073_709_551_557);
    assert_eq!(next_prime(&last_small), first_large);
    assert_eq!(prev_prime(&first_large), Some(last_small));

    assert!(sieve_primes(0).is_empty());
    assert_eq!(sieve_primes(2), [2]);
    assert_eq!(sieve_primes(29), [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]);
    assert_eq!(prime_pi(1), 0);
    assert_eq!(prime_pi(2), 1);
    let million = sieve_primes(1_000_000);
    assert_eq!(million.len(), 78_498);
    assert_eq!(million.last(), Some(&999_983));
    assert_eq!(prime_pi(1_000_000), 78_498);
}

#[test]
fn pollard_brent_splits_machine_and_arbitrary_precision_semiprimes() {
    for (p, q) in [(1_000_003, 1_000_033), (4_294_967_311, 4_294_967_357)] {
        let (p, q) = (u(p), u(q));
        assert!(is_prime(&p) && is_prime(&q));
        assert_eq!(
            factor_int(&(&p * &q)),
            BTreeMap::from([(p.clone(), 1), (q, 1)])
        );
        assert_eq!(factor_int(&p.pow(2)), BTreeMap::from([(p, 2)]));
    }
    assert_eq!(factor_int(&u(2).pow(160)), BTreeMap::from([(u(2), 160)]));
}

#[test]
fn factor_arithmetic_uses_multiplicativity_and_carmichael_two_power_rule() {
    assert_eq!(factor_int(&u(0)), BTreeMap::from([(u(0), 1)]));
    assert!(divisors(&u(0)).is_empty());
    assert_eq!(divisor_count(&u(0)), u(0));
    assert!(factor_int(&u(1)).is_empty());
    assert_eq!(divisors(&u(1)), [u(1)]);
    assert_eq!(carmichael_lambda(&u(1)), u(1));
    assert_eq!(totient(&u(1)), u(1));
    assert_eq!(mobius(&u(1)), 1);

    let n = u(60);
    assert_eq!(
        divisors(&n),
        [1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60].map(u)
    );
    assert_eq!(divisor_count(&n), u(12));
    assert_eq!(divisor_sigma(&n, 0), u(12));
    assert_eq!(divisor_sigma(&n, 1), u(168));
    assert_eq!(divisor_sigma(&n, 2), u(5460));
    assert_eq!(totient(&n), u(16));
    assert_eq!(mobius(&n), 0);
    assert_eq!(mobius(&u(30)), -1);
    assert_eq!(mobius(&u(6)), 1);
    assert_eq!(carmichael_lambda(&n), u(4));
    assert_eq!(carmichael_lambda(&u(4)), u(2));
    assert_eq!(carmichael_lambda(&u(8)), u(2));
    assert_eq!(carmichael_lambda(&u(16)), u(4));
    assert_eq!(carmichael_lambda(&u(561)), u(80));
}

#[test]
fn rayon_batch_results_match_serial_and_preserve_order() {
    let values: Vec<_> = (0..256).rev().map(|n| u(33_000 + n * 571)).collect();
    let factors: Vec<_> = values.iter().map(factor_int).collect();
    let primality: Vec<_> = values.iter().map(is_prime).collect();
    assert!(factor_int_batch(&[]).is_empty());
    assert!(is_prime_batch(&[]).is_empty());
    for threads in [1, 2, 4] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let (batch_factors, batch_primality) =
            pool.install(|| (factor_int_batch(&values), is_prime_batch(&values)));
        assert_eq!(batch_factors, factors);
        assert_eq!(batch_primality, primality);
    }
}

#[test]
fn signed_inverse_and_generalized_crt_return_canonical_residues() {
    assert_eq!(mod_inverse(&z(-3), &z(11)), Some(z(7)));
    assert_eq!(mod_inverse(&z(6), &z(9)), None);
    assert_eq!(mod_inverse(&z(3), &z(0)), None);
    assert_eq!(mod_inverse(&z(-4), &z(1)), Some(z(0)));
    assert_eq!(crt(&[]), Some((z(0), z(1))));
    assert_eq!(crt(&[(z(-1), z(6)), (z(8), z(9))]), Some((z(17), z(18))));
    assert_eq!(crt(&[(z(-1), z(6)), (z(7), z(9))]), None);
    assert_eq!(crt(&[(z(0), z(-5))]), None);
}

#[test]
fn quadratic_symbols_include_signed_even_and_nonprime_denominators() {
    assert_eq!(legendre_symbol(&z(-1), &u(7)), Some(-1));
    assert_eq!(legendre_symbol(&z(2), &u(7)), Some(1));
    assert_eq!(legendre_symbol(&z(14), &u(7)), Some(0));
    assert_eq!(legendre_symbol(&z(2), &u(9)), None);
    assert_eq!(jacobi_symbol(&z(5), &u(9)), Some(1));
    assert_eq!(jacobi_symbol(&z(3), &u(9)), Some(0));
    assert_eq!(jacobi_symbol(&z(1), &u(2)), None);
    assert_eq!(kronecker_symbol(&z(-3), &z(-8)), 1);
    assert_eq!(kronecker_symbol(&z(3), &z(-8)), -1);
    assert_eq!(kronecker_symbol(&z(1), &z(0)), 1);
    assert_eq!(kronecker_symbol(&z(2), &z(0)), 0);
}

#[test]
fn modular_roots_handle_prime_powers_composites_and_singular_roots() {
    assert_eq!(sqrt_mod(&u(0), &u(0)), None);
    assert_eq!(sqrt_mod(&u(5), &u(1)), Some(u(0)));
    assert_eq!(sqrt_mod(&u(5), &u(9)), None);
    assert_eq!(sqrt_mod(&u(3), &u(97)), Some(u(10)));
    for (square, modulus) in [
        (36, 72),
        (36, 3u64.pow(8)),
        (144, 1 << 20),
        (49, 64 * 81 * 25),
    ] {
        let (a, m) = (u(square), u(modulus));
        let root = sqrt_mod(&a, &m).unwrap();
        assert!(root < m);
        assert_eq!(root.pow(2) % &m, a % m);
    }
}

#[test]
fn primitive_roots_and_pohlig_hellman_respect_subgroup_order() {
    for (modulus, generator) in [(2, 1), (4, 3), (9, 2), (14, 3), (18, 5)] {
        assert_eq!(primitive_root(&u(modulus)), Some(u(generator)));
    }
    assert_eq!(primitive_root(&u(8)), None);
    assert_eq!(primitive_root(&u(15)), None);
    let m = u(337);
    let g = primitive_root(&m).unwrap();
    let target = g.modpow(&u(211), &m);
    assert_eq!(discrete_log(&target, &g, &m), Some(u(211)));
    let subgroup = g.modpow(&u(12), &m);
    let target = subgroup.modpow(&u(37), &m);
    assert_eq!(discrete_log(&target, &subgroup, &m), Some(u(9)));
    assert_eq!(discrete_log(&g, &subgroup, &m), None);
    assert_eq!(discrete_log(&u(5), &u(2), &u(9)), Some(u(5)));
}

#[test]
fn exact_continued_fractions_handle_floor_and_periods() {
    let value = BigRational::new(z(415), z(93));
    let terms = continued_fraction_rational(&value);
    assert_eq!(terms, [4, 2, 6, 7].map(z));
    let fractions = convergents(&terms);
    assert_eq!(
        fractions,
        [
            BigRational::from_integer(z(4)),
            BigRational::new(z(9), z(2)),
            BigRational::new(z(58), z(13)),
            value,
        ]
    );
    let negative = BigRational::new(z(-5), z(3));
    let terms = continued_fraction_rational(&negative);
    assert_eq!(terms, [-2, 3].map(z));
    assert_eq!(convergents(&terms).last(), Some(&negative));
    assert_eq!(continued_fraction_sqrt(0), (0, vec![]));
    assert_eq!(continued_fraction_sqrt(16), (4, vec![]));
    assert_eq!(continued_fraction_sqrt(23), (4, vec![1, 3, 1, 8]));
    let k = u32::MAX as u64;
    assert_eq!(continued_fraction_sqrt(k * k + 1), (k, vec![2 * k]));
}

#[test]
fn linear_diophantine_family_spans_signed_and_degenerate_cases() {
    for (a, b, c) in [(-14, 21, 35), (14, -21, 35), (0, -3, 6), (-3, 0, 6)] {
        let (a, b, c) = (z(a), z(b), z(c));
        let Some(LinearDiophantineSolution::Family { origin, direction }) =
            diophantine_linear(&a, &b, &c)
        else {
            panic!("expected a linear family");
        };
        for t in -10..=10 {
            let x = &origin.0 + &direction.0 * t;
            let y = &origin.1 + &direction.1 * t;
            assert_eq!(&a * x + &b * y, c);
        }
        let gcd = symrs_algebra::integer_gcd(&a, &b);
        assert_eq!(direction, (&b / &gcd, -&a / gcd));
    }
    assert_eq!(
        diophantine_linear(&z(0), &z(0), &z(0)),
        Some(LinearDiophantineSolution::AllPairs)
    );
    assert_eq!(diophantine_linear(&z(0), &z(0), &z(1)), None);
    assert_eq!(diophantine_linear(&z(-14), &z(-21), &z(1)), None);
}

#[test]
fn pell_fundamental_solution_and_positive_family() {
    assert!(diophantine_pell(49).is_none());
    assert_eq!(diophantine_pell(2).unwrap().fundamental(), (&z(3), &z(2)));
    assert_eq!(diophantine_pell(3).unwrap().fundamental(), (&z(2), &z(1)));
    let solution = diophantine_pell(61).unwrap();
    let (a, b) = (z(1_766_319_049), z(226_153_980));
    assert_eq!(solution.fundamental(), (&a, &b));
    let family: Vec<_> = solution.solutions().take(5).collect();
    assert_eq!(family[1], (&a * &a + z(61) * &b * &b, 2 * &a * &b));
    for (x, y) in &family {
        assert_eq!(x * x - z(61) * y * y, z(1));
    }
    assert!(family.windows(2).all(|pair| pair[0] < pair[1]));
}

fn u(n: u64) -> BigUint {
    BigUint::from(n)
}

fn z(n: i64) -> BigInt {
    BigInt::from(n)
}
