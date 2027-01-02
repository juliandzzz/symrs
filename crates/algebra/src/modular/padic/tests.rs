use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_core::{CancellationToken, with_cancellation};

use super::*;
use crate::modular::reconstruct_modular;
use crate::{Zp64, large_primes, modular_inverse, modular_remainder};

const UNBOUNDED: BlackBoxReconstructLimits = BlackBoxReconstructLimits::unbounded();

fn integer(n: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(n.into()))
}

#[test]
fn signed_arithmetic_and_lifted_inverses_agree_with_exact_euclid() {
    for p in [2, 7, 97, 18_446_744_073_709_551_557] {
        let field = Zp64::new(p).unwrap();
        for h in [1, 2, 9, 65] {
            let ring = PadicRing::new(field, h).unwrap();
            let m = num_traits::pow(BigInt::from(p), h);
            assert_eq!(ring.modulus(), &m);
            let x = -(&m * &m + BigInt::from(173));
            let y = &m + BigInt::from(p) * 9 + BigInt::one();
            let reduce = |n: BigInt| modular_remainder(&n, &m).unwrap();
            assert_eq!(ring.add(&x, &y), reduce(&x + &y));
            assert_eq!(ring.sub(&x, &y), reduce(&x - &y));
            assert_eq!(ring.mul(&x, &y), reduce(&x * &y));
            assert_eq!(
                ring.div(&x, &y).unwrap(),
                reduce(&x * modular_inverse(&y, &m).unwrap())
            );
            assert_eq!(
                ring.inverse(&(-&y)).unwrap(),
                modular_inverse(&(-&y), &m).unwrap()
            );
            assert_eq!(ring.inverse(&BigInt::from(p)), Err(BlackBoxEvalError::Pole));
        }
        assert!(PadicRing::new(field, 0).is_err());
        assert!(PadicRing::new(field, usize::MAX).is_err());
    }
}

#[test]
fn signed_orders_leading_zeros_and_wide_carries_use_each_probe_once() {
    let wide: BigInt = (BigInt::one() << 137usize) + 13;
    let seen = Mutex::new(BTreeSet::new());
    let values = reconstruct_laurent(&[], -4..6, UNBOUNDED.with_max_primes(32), |ring, point| {
        assert!(point.is_empty());
        assert!(seen.lock().unwrap().insert(ring.prime()));
        let p = BigInt::from(ring.prime());
        ring.sample(-2, &(-&wide + 3 * &p), &(17 - &p))
    })
    .unwrap()
    .unwrap();
    let mut expected = vec![RationalFunction::zero(); 2];
    let mut coefficient = BigRational::new(-wide, 17.into());
    for degree in 0..8 {
        expected.push(RationalFunction::from_rational(coefficient.clone()));
        if degree == 0 {
            coefficient += BigInt::from(3);
        }
        coefficient /= BigInt::from(17);
    }
    assert_eq!(values, expected);
    assert!(seen.into_inner().unwrap().len() < 32);
}

#[test]
fn hidden_denominators_and_singular_origin_match_formal_series_division() {
    let variables = ["z", "x", "w", "y"].map(Symbol::new);
    let limits = UNBOUNDED
        .with_max_primes(16)
        .with_max_samples_per_prime(8192);
    let values = reconstruct_laurent(&variables, -2..3, limits, |ring, point| {
        let [z, x, w, y] = std::array::from_fn(|i| BigInt::from(point[i]));
        let p = BigInt::from(ring.prime());
        let d = 2 * x + &z;
        let n = &d + &p * (2 * &y + 1 + &p * z);
        ring.sample(-2, &n, &((w + 1) * (d + &p * (y + &p))))
    })
    .unwrap()
    .unwrap();

    // Independent long division over Q(z,x,w,y), including the removable
    // factor 2x+z at the leading order that reappears one order later.
    let [z, x, w, y] = variables.map(RationalFunction::variable);
    let d = x.mul(&integer(2)).unwrap().add(&z).unwrap();
    let fixed = w.add(&integer(1)).unwrap();
    let a = [
        d.clone(),
        y.mul(&integer(2)).unwrap().add(&integer(1)).unwrap(),
        z,
    ];
    let mut expected = Vec::new();
    for i in 0..5 {
        let mut r = a
            .get(i)
            .cloned()
            .unwrap_or_else(RationalFunction::zero)
            .div(&fixed)
            .unwrap();
        if i >= 1 {
            r = r.sub(&y.mul(&expected[i - 1]).unwrap()).unwrap();
        }
        if i >= 2 {
            r = r.sub(&expected[i - 2]).unwrap();
        }
        expected.push(r.div(&d).unwrap());
    }
    assert_eq!(values, expected);
}

#[test]
fn fresh_prime_holdouts_reject_a_corrupt_high_digit_and_count_against_budget() {
    let regular = Mutex::new(BTreeSet::new());
    let baseline =
        reconstruct_modular(&[], 1, UNBOUNDED, &|f: Zp64, _: &[u64], out: &mut [u64]| {
            regular.lock().unwrap().insert(f.characteristic());
            out[0] = 1;
            Ok(())
        })
        .unwrap()
        .unwrap();
    assert_eq!(baseline, [integer(1)]);
    let regular = regular.into_inner().unwrap();
    let fields = regular.len() + UNBOUNDED.verification_probes;
    let run = |budget, corrupt| {
        reconstruct_laurent(&[], 0..4, UNBOUNDED.with_max_primes(budget), |ring, _| {
            let p = BigInt::from(ring.prime());
            let mut sample = ring.sample(0, &BigInt::one(), &(1 - &p))?;
            if corrupt && !regular.contains(&ring.prime()) {
                sample.residue = ring.add(&sample.residue, &p.pow(3));
            }
            Ok(sample)
        })
        .unwrap()
    };
    assert_eq!(run(fields, false), Some(vec![integer(1); 4]));
    assert_eq!(run(fields - 1, false), None);
    assert_eq!(run(fields, true), None);
}

#[test]
fn invalid_ranges_malformed_samples_and_cancellation_stop_cleanly() {
    let absent = |_: &PadicRing, _: &[u64]| panic!("unexpected oracle call");
    assert_eq!(
        reconstruct_laurent(&[], 4..4, UNBOUNDED, absent).unwrap(),
        Some(vec![])
    );
    assert!(matches!(
        reconstruct_laurent(&[], Range { start: 1, end: 0 }, UNBOUNDED, absent),
        Err(LaurentError::InvalidOrders)
    ));
    assert!(reconstruct_laurent(&[], i64::MIN..i64::MAX, UNBOUNDED, absent).is_err());
    for malformed in [0, 1, 2] {
        let result = reconstruct_laurent(&[], 0..3, UNBOUNDED, |ring, _| {
            let sample = match malformed {
                0 => PadicSample {
                    order: -1,
                    residue: BigInt::one(),
                },
                1 => PadicSample {
                    order: 0,
                    residue: ring.modulus().clone(),
                },
                _ => PadicSample {
                    order: 0,
                    residue: (-1).into(),
                },
            };
            Ok(sample)
        });
        assert!(matches!(
            result,
            Err(LaurentError::Evaluation(BlackBoxEvalError::InvalidOutput))
        ));
    }
    let token = CancellationToken::new();
    let result = with_cancellation(&token, || {
        reconstruct_laurent(&[], 0..2, UNBOUNDED, |_, _| {
            token.cancel();
            Err(BlackBoxEvalError::Singularity)
        })
    });
    assert!(matches!(
        result,
        Err(LaurentError::Evaluation(BlackBoxEvalError::Cancelled(_)))
    ));
}

#[test]
fn a_singular_prime_and_zero_leading_digit_are_not_laurent_poles() {
    let bad = large_primes(1).next().unwrap();
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let limits = UNBOUNDED
        .with_max_primes(10)
        .with_max_singular_samples_per_prime(0);
    let result = reconstruct_laurent(&variables, 0..3, limits, |ring, pt| {
        if ring.prime() == bad {
            return Err(BlackBoxEvalError::Singularity);
        }
        ring.sample(0, &(BigInt::from(pt[0]) + ring.prime()), &BigInt::from(5))
    })
    .unwrap()
    .unwrap();
    let x = RationalFunction::variable(variables[0].clone());
    assert_eq!(
        result,
        [
            x.div(&integer(5)).unwrap(),
            integer(1).div(&integer(5)).unwrap(),
            integer(0)
        ]
    );
}

#[test]
fn four_variable_recycling_scales_past_the_interpolation_degree_budget() {
    let variables = ["s12", "s23", "s123", "m2"].map(Symbol::new);
    let d = variables.iter().fold(integer(1), |sum, s| {
        sum.add(&RationalFunction::variable(s.clone())).unwrap()
    });
    let limits = UNBOUNDED
        .with_max_primes(12)
        .with_max_samples_per_prime(512)
        .with_max_total_degree(1);
    for digits in [3u32, 5, 7] {
        let (result, probes) = geometric_series(&variables, digits, limits);
        let expected = (1..=digits)
            .map(|h| d.pow(h).unwrap().reciprocal().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(result, expected);
        assert!(probes < 512);
    }
}

#[test]
#[ignore = "manual probe-count and wall-time comparison on the same outputs"]
fn four_variable_probe_comparison() {
    let variables = ["s12", "s23", "s123", "m2"].map(Symbol::new);
    for digits in [3u32, 5, 7, 10] {
        let (series, probes) = geometric_series(&variables, digits, UNBOUNDED);
        let calls = AtomicUsize::new(0);
        let start = Instant::now();
        // This reference gets every b_i(x) mod p directly, without having
        // to extract them from f(x,p). It shares the probes across outputs.
        let direct = reconstruct_modular(
            &variables,
            series.len(),
            UNBOUNDED,
            &|f: Zp64, point: &[u64], out: &mut [u64]| {
                calls.fetch_add(1, Ordering::Relaxed);
                let d = point.iter().fold(1, |a, &x| f.add(a, x));
                let factor = f.inv(d).ok_or(BlackBoxEvalError::Pole)?;
                let mut coefficient = 1;
                for slot in out {
                    coefficient = f.mul(coefficient, factor);
                    *slot = coefficient;
                }
                Ok(())
            },
        )
        .unwrap()
        .unwrap();
        let elapsed = start.elapsed();
        let count = calls.into_inner();
        eprintln!("direct: vars=4 digits={digits} probes={count} time={elapsed:?}");
        assert_eq!(series, direct);
        assert!(probes < count);
    }
}

fn geometric_series(
    variables: &[Symbol],
    digits: u32,
    limits: BlackBoxReconstructLimits,
) -> (Vec<RationalFunction>, usize) {
    let calls = AtomicUsize::new(0);
    let start = Instant::now();
    let result = reconstruct_laurent(variables, 0..i64::from(digits), limits, |ring, point| {
        calls.fetch_add(1, Ordering::Relaxed);
        let den = point.iter().map(|&x| BigInt::from(x)).sum::<BigInt>() + 1 - ring.prime();
        ring.sample(0, &BigInt::one(), &den)
    })
    .unwrap()
    .unwrap();
    let elapsed = start.elapsed();
    let probes = calls.into_inner();
    let terms = result.last().unwrap().denominator().term_count();
    eprintln!(
        "p-adic: vars=4 digits={digits} final_den_terms={terms} probes={probes} time={elapsed:?}"
    );
    (result, probes)
}
