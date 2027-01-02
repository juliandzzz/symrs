use super::*;

#[test]
fn construction_checks_prime_limits_and_exponent_range() {
    assert!(matches!(PadicField::new(1), Err(AntError::NotPrime(1))));
    assert!(matches!(PadicField::new(561), Err(AntError::NotPrime(561))));
    assert!(matches!(
        PadicField::new(18_446_744_073_709_551_557),
        Err(AntError::Unsupported(_))
    ));
    let field = PadicField::with_limits(
        5,
        PadicLimits::default()
            .with_max_digits(2)
            .with_max_coefficient_bits(5),
    )
    .unwrap();
    assert!(matches!(
        field.residue_ball(&3.into(), 0, 3),
        Err(AntError::ResourceLimit(_))
    ));
    assert!(matches!(
        field.residue_ball(&100.into(), 0, 1),
        Err(AntError::ResourceLimit(_))
    ));
    assert!(matches!(
        field.residue_ball(&1.into(), i64::MAX, 1),
        Err(AntError::ResourceLimit(_))
    ));
    let other = PadicField::new(3).unwrap();
    let x = field.residue_ball(&3.into(), 0, 1).unwrap();
    let y = other.residue_ball(&3.into(), 0, 1).unwrap();
    assert!(matches!(x.add(&y), Err(AntError::InvalidInput(_))));
}

#[test]
fn addition_tracks_cancellation_and_does_not_promote_a_zero_ball_to_exact_zero() {
    let field = PadicField::new(5).unwrap();
    let x = field.residue_ball(&3.into(), -2, 4).unwrap();
    let y = field.residue_ball(&2.into(), -2, 2).unwrap();
    let sum = x.add(&y).unwrap();
    assert_eq!(sum.valuation(), PadicValuation::Exact(-1));
    assert_eq!(sum.precision(), Some(0));
    assert_eq!(sum.unit_residue(), Some(&BigInt::from(1)));
    let cancellation = x.sub(&x).unwrap();
    assert_eq!(cancellation.valuation(), PadicValuation::AtLeast(2));
    assert!(cancellation.unit_residue().is_none());
    assert!(matches!(
        cancellation.inverse(),
        Err(AntError::InvalidInput(_))
    ));
    let zero = field.approximate_rational(&BigRational::zero(), 4).unwrap();
    assert_eq!(zero.valuation(), PadicValuation::Infinity);
    assert_eq!(zero.precision(), None);
    assert!(matches!(zero.inverse(), Err(AntError::Arithmetic(_))));
    assert_eq!(zero.mul(&cancellation).unwrap(), zero);
    assert_eq!(zero.add(&x).unwrap(), x);
    assert_eq!(
        zero.sub(&x).unwrap(),
        field.residue_ball(&(-3).into(), -2, 4).unwrap()
    );
}

#[test]
fn multiplication_and_division_keep_only_justified_digits_at_signed_valuations() {
    let field = PadicField::new(5).unwrap();
    let x = field
        .approximate_rational(&BigRational::new(2.into(), 25.into()), 4)
        .unwrap();
    let y = field
        .approximate_rational(&BigRational::new(125.into(), 3.into()), 2)
        .unwrap();
    assert_eq!(x.precision(), Some(2));
    assert_eq!(y.precision(), Some(5));
    let product = x.mul(&y).unwrap();
    assert_eq!(product.precision(), Some(3));
    assert_eq!(
        product,
        field
            .approximate_rational(&BigRational::new(10.into(), 3.into()), 2)
            .unwrap()
    );
    let quotient = x.div(&y).unwrap();
    assert_eq!(quotient.precision(), Some(-3));
    assert_eq!(
        quotient,
        field
            .approximate_rational(&BigRational::new(6.into(), 3125.into()), 2)
            .unwrap()
    );
    assert_eq!(
        y.inverse().unwrap(),
        field
            .approximate_rational(&BigRational::new(3.into(), 125.into()), 2)
            .unwrap()
    );
    let zero_ball = x.truncate(-4).unwrap();
    assert_eq!(
        zero_ball.mul(&y).unwrap().valuation(),
        PadicValuation::AtLeast(-1)
    );
    assert_eq!(
        zero_ball.div(&y).unwrap().valuation(),
        PadicValuation::AtLeast(-7)
    );
    assert_eq!(
        zero_ball.mul(&y.truncate(1).unwrap()).unwrap().valuation(),
        PadicValuation::AtLeast(-3)
    );
    assert!(matches!(x.truncate(3), Err(AntError::InvalidInput(_))));
}

#[test]
fn division_does_not_require_a_representable_intermediate_inverse() {
    let field = PadicField::new(2).unwrap();
    let x = field.residue_ball(&1.into(), i64::MIN, 4).unwrap();
    assert!(matches!(x.inverse(), Err(AntError::ResourceLimit(_))));
    assert_eq!(
        x.div(&x).unwrap(),
        field.residue_ball(&1.into(), 0, 4).unwrap()
    );
    let very_high = field.residue_ball(&1.into(), i64::MAX - 1, 1).unwrap();
    assert_eq!(very_high.add(&x).unwrap(), x);
    assert!(matches!(
        very_high.mul(&very_high),
        Err(AntError::ResourceLimit(_))
    ));
}
