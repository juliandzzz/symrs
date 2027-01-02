use super::*;
use num_traits::One;
use symrs_core::{CancellationToken, Cancelled, with_cancellation};

fn limited(bits: u32) -> TowerContext {
    TowerContext::with_limits(TowerLimits::unbounded().with_max_precision(bits))
}

#[test]
fn algebraic_split_and_principal_torsion() -> AlgebraResult<()> {
    let mut t = limited(192);
    let two = t.integer(2);
    let eight = t.integer(8);
    let a = t.sqrt(&two)?;
    let b = t.sqrt(&eight)?;
    assert!(t.equal(&t.mul(&a, &two)?, &b)?.is_true());
    assert!(t.equal(&t.mul(&a, &b)?, &t.integer(4))?.is_true());
    assert_eq!(
        t.to_qqbar(&t.div(&b, &a)?)?.as_rational(),
        Some(BigRational::from_integer(2.into()))
    );
    let pi_i = t.mul(&t.pi(), &t.i())?;
    for n in [3u32, 7, 37, 257, 1021] {
        let u = t.div(&pi_i, &t.integer(n))?;
        let omega = t.exp(&u)?;
        assert!(t.equal(&t.pow(&omega, n)?, &t.integer(-1))?.is_true());
        assert!(t.equal(&t.pow(&omega, 2 * n)?, &t.integer(1))?.is_true());
    }
    let sixth = t.exp(&t.div(&pi_i, &t.integer(3))?)?;
    assert!(
        t.equal(&t.add(&t.pow(&sixth, 2)?, &t.integer(1))?, &sixth)?
            .is_true()
    );
    Ok(())
}

#[test]
fn product_logarithms_require_the_correct_lift() -> AlgebraResult<()> {
    let mut t = limited(192);
    let ipi = t.mul(&t.i(), &t.pi())?;
    let log_minus_one = t.log(&t.integer(-1))?;
    assert!(t.equal(&log_minus_one, &ipi)?.is_true());
    let log_one = t.log(&t.integer(1))?;
    let wrong = t.mul(&log_minus_one, &t.integer(2))?;
    assert!(t.equal(&wrong, &log_one)?.is_false());
    for x in [t.pi(), t.exp(&t.integer(1))?, t.sqrt(&t.integer(5))?] {
        let a = t.log(&t.sub(&x, &t.integer(1))?)?;
        let b = t.log(&t.add(&x, &t.integer(1))?)?;
        let c = t.log(&t.sub(&t.pow(&x, 2)?, &t.integer(1))?)?;
        assert!(t.equal(&t.add(&a, &b)?, &c)?.is_true());
    }
    Ok(())
}

#[test]
fn logarithmic_and_angular_pivots_compose() -> AlgebraResult<()> {
    let mut t = limited(256);
    let a = t.atan(&t.integer(1))?;
    let b = t.atan(&t.integer(2))?;
    let c = t.atan(&t.integer(3))?;
    let sum = t.add(&t.add(&a, &b)?, &c)?;
    assert!(t.equal(&sum, &t.pi())?.is_true());
    let u = t.atan(&t.div(&t.integer(1), &t.integer(5))?)?;
    let v = t.atan(&t.div(&t.integer(1), &t.integer(239))?)?;
    let machin = t.sub(&t.mul(&t.integer(16), &u)?, &t.mul(&t.integer(4), &v)?)?;
    assert!(t.equal(&machin, &t.pi())?.is_true());
    let sine = t.sin(&v)?;
    let cosine = t.cos(&v)?;
    assert!(
        t.equal(
            &t.add(&t.pow(&sine, 2)?, &t.pow(&cosine, 2)?)?,
            &t.integer(1)
        )?
        .is_true()
    );
    Ok(())
}

#[test]
fn exponentials_use_exact_additive_relations_and_radical_moduli() -> AlgebraResult<()> {
    let mut t = limited(192);
    let log3 = t.log(&t.integer(3))?;
    let square = t.exp(&t.mul(&log3, &t.integer(2))?)?;
    assert!(t.equal(&square, &t.integer(9))?.is_true());
    for d in [2, 5, 11, 23] {
        let radical = t.exp(&t.div(&log3, &t.integer(d))?)?;
        assert!(t.equal(&t.pow(&radical, d)?, &t.integer(3))?.is_true());
    }
    let delta = t.sqrt(&t.integer(2))?;
    let e = t.exp(&t.integer(1))?;
    let a = t.exp(&t.add(&t.integer(1), &delta)?)?;
    let b = t.exp(&t.sub(&t.integer(1), &delta)?)?;
    assert!(t.equal(&t.mul(&a, &b)?, &t.pow(&e, 2)?)?.is_true());
    Ok(())
}

#[test]
fn lambert_definitions_and_identification_are_branch_sensitive() -> AlgebraResult<()> {
    let mut t = limited(192);
    for k in [-7, -1, 0, 1, 13] {
        let z = t.add(&t.i(), &t.integer(2))?;
        let w = t.lambert_w(&z, k)?;
        let exp_w = t.exp(&w)?;
        assert!(t.equal(&t.mul(&w, &exp_w)?, &z)?.is_true());
    }
    let l = t.log(&t.integer(2))?;
    let z = t.neg(&t.div(&l, &t.integer(2))?)?;
    let w0 = t.lambert_w(&z, 0)?;
    let wm = t.lambert_w(&z, -1)?;
    assert!(t.equal(&w0, &t.neg(&l)?)?.is_true());
    assert!(t.equal(&wm, &t.mul(&l, &t.integer(-2))?)?.is_true());
    assert!(t.equal(&w0, &wm)?.is_false());
    Ok(())
}

#[test]
fn near_relations_are_never_proofs_and_precision_doubles() -> AlgebraResult<()> {
    for (exponent, budget) in [(96, 128), (192, 256), (384, 512), (768, 1024)] {
        for (limit, expected) in [(64, TruthValue::Unknown), (budget, TruthValue::False)] {
            let mut t = limited(limit);
            let delta = t.rational(BigRational::new(1.into(), BigInt::one() << exponent));
            let x = t.log(&t.integer(2))?;
            let y = t.log(&t.add(&t.integer(4), &delta)?)?;
            let difference = t.sub(&y, &t.mul(&t.integer(2), &x)?)?;
            assert_eq!(t.is_zero(&difference)?, expected);
            if expected.is_unknown() {
                assert!(matches!(
                    t.div(&difference, &difference),
                    Err(AlgebraError::Unable(_))
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn unreachable_generators_and_budgets_are_local() -> AlgebraResult<()> {
    let limits = TowerLimits::unbounded()
        .with_max_precision(96)
        .with_max_generators(2);
    let mut t = TowerContext::with_limits(limits);
    for n in 2..258 {
        let _ = t.exp(&t.integer(n))?;
    }
    let x = t.log(&t.integer(2))?;
    let y = t.log(&t.integer(4))?;
    let z = t.log(&t.integer(8))?;
    assert!(t.equal(&y, &t.mul(&x, &t.integer(2))?)?.is_true());
    assert!(t.equal(&z, &t.add(&x, &y)?)?.is_unknown());
    let wide = BinaryPrecision::new(97).unwrap();
    assert!(matches!(
        t.enclosure(&x, wide),
        Err(AlgebraError::Unable(_))
    ));
    let mut disabled = TowerContext::with_limits(limits.with_max_relation_power(1));
    let a = disabled.log(&disabled.integer(2))?;
    let b = disabled.log(&disabled.integer(4))?;
    assert!(
        disabled
            .equal(&b, &disabled.mul(&a, &disabled.integer(2))?)?
            .is_unknown()
    );
    Ok(())
}

#[test]
fn bad_domains_and_cancellation_remain_errors() -> AlgebraResult<()> {
    let mut t = TowerContext::new();
    let other = TowerContext::new();
    let zero = t.integer(0);
    assert!(matches!(
        t.add(&zero, &other.pi()),
        Err(AlgebraError::Domain(_))
    ));
    assert!(matches!(t.log(&zero), Err(AlgebraError::Domain(_))));
    assert!(matches!(t.atan(&t.i()), Err(AlgebraError::Domain(_))));
    assert!(matches!(t.nth_root(&zero, 0), Err(AlgebraError::Domain(_))));
    assert!(matches!(
        t.lambert_w(&zero, -1),
        Err(AlgebraError::Domain(_))
    ));
    let log_one = t.log(&t.integer(1))?;
    assert!(matches!(
        t.div(&log_one, &log_one),
        Err(AlgebraError::Domain(_))
    ));
    let token = CancellationToken::new();
    token.cancel();
    assert_eq!(
        with_cancellation(&token, || t.is_zero(&log_one)),
        Err(AlgebraError::Cancelled(Cancelled::requested()))
    );
    Ok(())
}
