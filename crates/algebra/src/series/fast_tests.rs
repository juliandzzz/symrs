//! Compare accelerated kernels against independent coefficient recurrences.

use super::{SeriesError, TruncatedPowerSeries};
use crate::Zp64;
use crate::linear::{CanonicalRing, FieldRing};
use crate::modular::ff_kernel::splitmix64;
use num_bigint::BigInt;
use symrs_core::{CancellationToken, with_cancellation};

type Series = TruncatedPowerSeries<u64>;
const FRIENDLY: u64 = 998_244_353;
const NO_ROOT: u64 = 1_000_000_007;

fn dense(field: Zp64, n: usize, first: u64, mut seed: u64) -> Series {
    let mut values: Vec<_> = (0..n)
        .map(|_| field.normalize(splitmix64(&mut seed)))
        .collect();
    values[0] = first;
    Series::new(values)
}

#[test]
fn truncated_karatsuba_preserves_signed_coefficients_and_common_precision() {
    for n in [32, 63, 128, 257] {
        let signed =
            |len| TruncatedPowerSeries::new((0..len).map(|i| BigInt::from(i % 11 - 5)).collect());
        let a = signed(n);
        let b = signed(n + 11);
        assert_eq!(
            a.mul_karatsuba(&b, &CanonicalRing),
            a.mul(&b, &CanonicalRing)
        );
    }
}

#[test]
fn dense_kernels_match_scalar_cauchy_and_differential_recurrences() {
    for (p, lengths) in [
        (FRIENDLY, &[64, 129, 511, 1024, 2048][..]),
        (NO_ROOT, &[33, 257, 1025][..]),
        (18_446_744_069_414_584_321, &[513][..]),
        (18_446_744_073_709_551_557, &[257][..]),
    ] {
        let field = Zp64::new(p).unwrap();
        let ring = FieldRing(&field);
        for &n in lengths {
            let f = dense(field, n, 0, 7);
            let g = dense(field, n + 3, p - 1, 23);
            let product = f.mul(&g, &ring).unwrap();
            assert_eq!(f.mul_mod(&g, field).unwrap(), product);
            assert_eq!(g.mul_karatsuba(&f, &ring).unwrap(), product);
            assert_eq!(g.inv_mod(field).unwrap(), g.inv(&field).unwrap());
            let exp = f.exp_mod(field).unwrap();
            assert_eq!(exp, f.exp(&field).unwrap());
            assert_eq!(exp.log_mod(field).unwrap(), f);
            assert_eq!(exp.log(&field).unwrap(), f);
        }
    }
}

#[test]
fn block_composition_matches_horner_and_dense_geometric_substitution() {
    for p in [FRIENDLY, NO_ROOT] {
        let field = Zp64::new(p).unwrap();
        let ring = FieldRing(&field);
        let f = dense(field, 141, 9, 81);
        let g = dense(field, 137, 0, 13);
        let mut expected = Series::new(vec![0; g.precision()]);
        for &c in f.coefficients()[..g.precision()].iter().rev() {
            let mut next = expected.mul(&g, &ring).unwrap().into_coefficients();
            next[0] = field.add(next[0], c);
            expected = Series::new(next);
        }
        assert_eq!(f.compose(&g, &ring).unwrap(), expected);
        assert_eq!(f.compose_mod(&g, field).unwrap(), expected);
    }
    // (1−g)⁻¹ = (1−x)/(1−2x) with g=x/(1−x).
    let field = Zp64::new(FRIENDLY).unwrap();
    for n in [513, 1024, 2049] {
        let outer = Series::new(vec![1; n]);
        let mut inner = vec![1; n];
        inner[0] = 0;
        let composed = outer.compose_mod(&Series::new(inner), field).unwrap();
        assert_eq!(composed.precision(), n);
        assert_eq!(composed.coefficients()[0], 1);
        let mut value = 1;
        for &c in &composed.coefficients()[1..] {
            assert_eq!(c, value);
            value = field.add(value, value);
        }
    }
}

#[test]
fn modular_boundaries_and_small_characteristic() {
    let field = Zp64::new(2).unwrap();
    let empty = Series::default();
    let unit = Series::new(vec![1]);
    let x = Series::new(vec![0, 1]);
    assert_eq!(empty.mul_mod(&x, field), Ok(empty.clone()));
    assert_eq!(empty.compose_mod(&unit, field), Ok(empty.clone()));
    assert_eq!(empty.inv_mod(field), Err(SeriesError::NonUnit));
    assert_eq!(x.inv_mod(field), Err(SeriesError::NonUnit));
    assert_eq!(unit.exp_mod(field), Err(SeriesError::InvalidConstant));
    assert_eq!(x.log_mod(field), Err(SeriesError::InvalidConstant));
    assert_eq!(
        x.compose_mod(&unit, field),
        Err(SeriesError::InvalidConstant)
    );
    assert_eq!(unit.log_mod(field).unwrap().coefficients(), [0]);
    assert_eq!(x.exp_mod(field).unwrap().coefficients(), [1, 1]);
    let binary = dense(field, 513, 1, 31);
    assert_eq!(binary.inv_mod(field), binary.inv(&field));
    assert_eq!(binary.log_mod(field), Err(SeriesError::NonUnit));
    assert_eq!(
        dense(field, 3, 0, 13).exp_mod(field),
        Err(SeriesError::NonUnit)
    );
}

#[test]
fn fast_products_observe_cancellation() {
    let field = Zp64::new(FRIENDLY).unwrap();
    let f = dense(field, 2048, 0, 7);
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        assert!(matches!(
            f.mul_mod(&f, field),
            Err(SeriesError::Cancelled(_))
        ));
        assert!(matches!(
            f.mul_karatsuba(&f, &FieldRing(&field)),
            Err(SeriesError::Cancelled(_))
        ));
        assert!(matches!(f.exp_mod(field), Err(SeriesError::Cancelled(_))));
    });
}

#[test]
#[ignore = "release timings: series_scaling -- --ignored --nocapture"]
fn series_scaling() {
    use std::{hint::black_box, time::Instant};
    for p in [FRIENDLY, NO_ROOT] {
        let field = Zp64::new(p).unwrap();
        let ring = FieldRing(&field);
        for n in [
            32, 128, 129, 191, 192, 256, 257, 512, 513, 1024, 1025, 2048, 4096,
        ] {
            let mut rows = [[0; 12]; 5];
            for trial in 0..=rows.len() {
                let a = dense(field, n, 1, 41 + trial as u64);
                let b = dense(field, n, 0, 79 + trial as u64);
                let mut times = [0; 12];
                let mut compare =
                    |i: usize, first: &dyn Fn() -> Series, second: &dyn Fn() -> Series| {
                        let ops = [first, second];
                        let mut expected = None;
                        for index in [trial % 2, 1 - trial % 2] {
                            let start = Instant::now();
                            let value = black_box(ops[index]());
                            times[i + index] = start.elapsed().as_nanos();
                            if let Some(other) = expected {
                                assert_eq!(other, value);
                            }
                            expected = Some(value);
                        }
                    };
                compare(0, &|| a.mul(&b, &ring).unwrap(), &|| {
                    a.mul_karatsuba(&b, &ring).unwrap()
                });
                compare(
                    2,
                    &|| {
                        let mut out = vec![0; n];
                        for (i, &c) in a.coefficients().iter().enumerate() {
                            field.vec_fma_mod(&mut out[i..], &b.coefficients()[..n - i], c);
                        }
                        Series::new(out)
                    },
                    &|| a.mul_mod(&b, field).unwrap(),
                );
                compare(4, &|| a.inv(&field).unwrap(), &|| a.inv_mod(field).unwrap());
                compare(6, &|| b.exp(&field).unwrap(), &|| b.exp_mod(field).unwrap());
                compare(8, &|| a.log(&field).unwrap(), &|| a.log_mod(field).unwrap());
                if matches!(n, 32 | 128 | 257 | 512 | 1024 | 2048) {
                    compare(10, &|| a.compose(&b, &ring).unwrap(), &|| {
                        a.compose_mod(&b, field).unwrap()
                    });
                }
                if trial != 0 {
                    rows[trial - 1] = times;
                }
            }
            eprintln!(
                "series p={p} n={n} ns [mul,K,FMA,mod,inv,mod,exp,mod,log,mod,compose,mod]: {rows:?}"
            );
        }
    }
}
