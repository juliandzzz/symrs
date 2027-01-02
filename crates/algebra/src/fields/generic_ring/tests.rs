use std::{cmp::Ordering, sync::Arc, time::Duration};

use num_bigint::BigInt;
use num_rational::BigRational;

use super::*;
use crate::{Zp64, ball::ComplexBall};

fn q(x: i64) -> BigRational {
    BigRational::from_integer(x.into())
}

fn check_ring<S: RingStore>(store: S) {
    let r = store.ring();
    let one = r.one();
    let two = r.add(&one, &one);
    assert!(r.eq(&r.map_i64(-2), &r.neg(&two)).is_true());
    assert!(r.eq(&r.sub(&two, &one), &one).is_true());
    assert!(r.is_zero(&r.add(&r.neg(&one), &one)).is_true());
    assert!(r.eq(&r.mul(&one, &two), &two).is_true());
    assert!(r.eq(&r.try_inv(&one).unwrap(), &one).is_true());
    assert!(matches!(
        r.try_div(&one, &r.zero()),
        Err(AlgebraError::Domain(_))
    ));
}

#[test]
fn borrowed_and_shared_contexts_preserve_arithmetic() {
    let p = BinaryPrecision::new(192).unwrap();
    check_ring(&IntegerRing);
    check_ring(Arc::new(RationalRing));
    check_ring(&Zp64::new(2).unwrap());
    check_ring(&RealBallRing::new(p));
    check_ring(&ComplexBallRing::new(p));
    assert_eq!(size_of::<IntegerRing>(), 0);
    assert_eq!(size_of::<RationalRing>(), 0);
}

#[test]
fn exact_quotient_is_distinct_from_euclidean_division() {
    let p = BinaryPrecision::new(256).unwrap();
    for n in [64u32, 257, 2048] {
        let large = -(BigInt::from(1) << n);
        for d in [BigInt::from(-3), BigInt::from(3)] {
            let (quotient, remainder) = IntegerRing.div_rem(&large, &d).unwrap();
            assert_eq!(quotient * &d + &remainder, large);
            assert!(remainder > 0.into() && remainder < 3.into());
            assert!(matches!(
                IntegerRing.try_div(&large, &d),
                Err(AlgebraError::Domain(_))
            ));
            assert_eq!(IntegerRing.try_div(&(&large * &d), &d).unwrap(), large);
        }
        let x = BigRational::new(large.clone(), 3.into());
        let y = RationalRing.try_div(&x, &q(-2)).unwrap();
        assert_eq!(RationalRing.try_cmp(&x, &y), Ok(Ordering::Less));
        assert_eq!(RationalRing.embed_real(&x, p).unwrap().midpoint(), &x);
        assert_eq!(
            IntegerRing.embed_real(&large, p).unwrap().midpoint(),
            &(&q(3) * &x)
        );
    }
}

#[test]
fn sample_rejects_biased_prefix_and_respects_cancellation() {
    let f = Zp64::new(18_446_744_073_709_551_557).unwrap();
    let mut words = [0, 58, u64::MAX].into_iter();
    assert_eq!(f.sample(|| words.next().unwrap()).unwrap(), 58);
    assert_eq!(f.try_div(&58, &2).unwrap(), 29);
    assert_eq!(FiniteField::characteristic(&f), f.characteristic());
    assert_eq!(f.extension_degree(), 1);
    let timed = symrs_core::with_timeout(Duration::ZERO, || f.sample(|| 0));
    assert!(matches!(timed, Err(AlgebraError::Cancelled(_))));
    assert!(f.try_iso_from(&Zp64::new(7).unwrap(), &1).is_err());
    assert_eq!(f.try_iso_to(&f, &56), Ok(56));
}

#[test]
fn overlap_does_not_prove_equality_or_noninvertibility() {
    let p = BinaryPrecision::new(128).unwrap();
    let r = RealBallRing::new(p);
    let interval = |a, b| RealBall::from_bounds(q(a), q(b), p).unwrap();
    let x = interval(-1, 1);
    let y = interval(1, 2);
    assert_eq!(RingBase::eq(&r, &x, &x), TruthValue::Unknown);
    assert_eq!(RingBase::eq(&r, &x, &y), TruthValue::Unknown);
    assert!(matches!(r.try_cmp(&x, &y), Err(AlgebraError::Unable(_))));
    assert_eq!(r.try_cmp(&x, &interval(2, 3)), Ok(Ordering::Less));
    assert_eq!(r.is_zero(&x), TruthValue::Unknown);
    assert!(matches!(r.try_inv(&x), Err(AlgebraError::Unable(_))));
    assert!(matches!(
        r.try_div(&r.one(), &x),
        Err(AlgebraError::Unable(_))
    ));
    let low = RealBall::one(BinaryPrecision::new(32).unwrap());
    assert_eq!(RingBase::eq(&r, &low, &r.one()), TruthValue::True);
    let c = ComplexBallRing::new(p);
    let z = ComplexBall::new(x.clone(), x.clone());
    assert_eq!(c.is_zero(&z), TruthValue::Unknown);
    assert!(matches!(
        c.try_div(&c.one(), &z),
        Err(AlgebraError::Unable(_))
    ));
    assert!(matches!(c.try_inv(&z), Err(AlgebraError::Unable(_))));
    let w = ComplexBall::new(x, y);
    assert_eq!(RingBase::eq(&c, &w, &c.zero()), TruthValue::False);
    assert!(c.try_inv(&w).unwrap().contains(&q(0), &q(-1)));
}
