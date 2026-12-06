use num_traits::ToPrimitive;

use super::*;
use crate::elliptic::{PointCountLimits, WeierstrassCurve};

#[test]
fn matches_direct_point_counts_on_all_small_short_models() {
    let limits = SchoofLimits::default();
    for p in [5_u64, 7, 11, 13] {
        for a in 0..p {
            for b in 0..p {
                if (4 * a * a * a + 27 * b * b).is_multiple_of(p) {
                    assert!(matches!(
                        SchoofCurve::new(p, a, b),
                        Err(AntError::InvalidInput(_))
                    ));
                    continue;
                }
                let curve = SchoofCurve::new(p, a, b).unwrap();
                let rational = WeierstrassCurve::from_integers([
                    0,
                    0,
                    0,
                    i64::try_from(a).unwrap(),
                    i64::try_from(b).unwrap(),
                ])
                .unwrap();
                let expected = rational
                    .count_points(p, PointCountLimits::default())
                    .unwrap();
                assert_eq!(
                    curve.count_points(limits).unwrap(),
                    expected,
                    "p={p}, a={a}, b={b}"
                );
            }
        }
    }
}

#[test]
fn matches_11a1_at_good_primes_including_the_degree_84_case() {
    let curve = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
    let invariants = curve.invariants();
    let short_a = -27 * invariants.c4.to_integer().to_i128().unwrap();
    let short_b = -54 * invariants.c6.to_integer().to_i128().unwrap();
    for p in [5_u64, 7, 13, 17, 37, 101, 1031, 524_287] {
        let a = u64::try_from(short_a.rem_euclid(i128::from(p))).unwrap();
        let b = u64::try_from(short_b.rem_euclid(i128::from(p))).unwrap();
        let expected = curve
            .frobenius_trace(p, PointCountLimits::default())
            .unwrap();
        let short = SchoofCurve::new(p, a, b).unwrap();
        assert_eq!(
            short.frobenius_trace(SchoofLimits::default()).unwrap(),
            expected,
            "p={p}"
        );
    }
}

#[test]
fn validates_characteristic_discriminant_and_crt_limits() {
    assert_eq!(
        SchoofCurve::new(1, 1, 1).unwrap_err(),
        AntError::NotPrime(1)
    );
    assert_eq!(
        SchoofCurve::new(49, 1, 1).unwrap_err(),
        AntError::NotPrime(49)
    );
    assert!(matches!(
        SchoofCurve::new(3, 1, 1),
        Err(AntError::Unsupported(_))
    ));
    assert!(matches!(
        SchoofCurve::new(7, 7, 14),
        Err(AntError::InvalidInput(_))
    ));
    let limits = SchoofLimits::default();
    let curve = SchoofCurve::new(101, 1, 1).unwrap();
    for cap in [0, 5, 17] {
        assert!(matches!(
            curve.frobenius_trace(limits.with_max_auxiliary_prime(cap)),
            Err(AntError::ResourceLimit(_))
        ));
    }
    let curve = SchoofCurve::new(1_000_000_007, 1, 1).unwrap();
    assert!(matches!(
        curve.frobenius_trace(limits),
        Err(AntError::ResourceLimit(_))
    ));
}
