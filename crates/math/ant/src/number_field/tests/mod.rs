use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{FractionalIdeal, NumberField, NumberFieldLimits, PrimeIdealFactor};
use crate::AntError;

#[test]
fn field_arithmetic_propagates_cancellation() {
    let element = field(&[-2, 0, 0, 1]).generator();
    let timeout = AntError::Cancelled(symrs_core::Cancelled::timeout());
    symrs_core::with_timeout(std::time::Duration::ZERO, || {
        assert_eq!(element.norm(), Err(timeout.clone()));
        assert_eq!(element.field().prime_decomposition(5), Err(timeout.clone()));
        assert_eq!(element.inverse(), Err(timeout.clone()));
        assert_eq!(NumberField::new(ints(&[-2, 0, 0, 1])), Err(timeout));
    });
}

#[test]
fn field_degree_obeys_the_selected_budget() {
    let degree = 65_537;
    let limits = NumberFieldLimits::default().with_max_degree(degree);
    assert!(limits.check_field_degree(degree).is_ok());
    assert!(matches!(
        limits.check_field_degree(degree + 1),
        Err(AntError::ResourceLimit(_))
    ));
}

#[test]
fn fractional_ideal_sum_product_and_inverse_normalize() {
    let field = field(&[0, 1]);
    let unit = field.unit_ideal();
    let half = FractionalIdeal::new(unit.clone(), 2.into()).unwrap();
    let third = FractionalIdeal::new(unit.clone(), 3.into()).unwrap();
    let sixth = FractionalIdeal::new(unit.clone(), 6.into()).unwrap();
    assert_eq!(half.add(&third).unwrap(), sixth);
    assert_eq!(half.mul(&third).unwrap(), sixth);
    assert_eq!(half.norm(), fraction(1, 2));
    assert_eq!(half.inverse().unwrap().norm(), q(2));
    assert_eq!(
        half.mul(&half.inverse().unwrap()).unwrap().denominator(),
        &BigInt::one()
    );
    assert!(matches!(
        FractionalIdeal::new(unit, 0.into()),
        Err(AntError::InvalidInput(_))
    ));

    let quadratic = self::field(&[5, 0, 1]);
    let primes = quadratic.prime_decomposition(3).unwrap();
    let ideal = primes[0].ideal();
    let inverse = ideal.inverse().unwrap();
    assert_eq!(inverse.norm(), fraction(1, 3));
    let integral = FractionalIdeal::new(ideal.clone(), BigInt::one()).unwrap();
    let product = integral.mul(&inverse).unwrap();
    assert_eq!(product.numerator(), &quadratic.unit_ideal());
    assert_eq!(product.denominator(), &BigInt::one());
    assert!(matches!(
        quadratic.zero_ideal().inverse(),
        Err(AntError::InvalidInput(_))
    ));
}

#[test]
fn checked_frobenius_acts_on_the_residue_field_not_the_presentation() {
    let quadratic = field(&[-5, 0, 1]);
    let omega = quadratic.element(vec![fraction(1, 2); 2]).unwrap();
    let factors = quadratic.prime_decomposition(2).unwrap();
    let inert = &factors[0];
    let image = inert.frobenius(&omega).unwrap();
    let expected = omega.add(&quadratic.one()).unwrap();
    assert!(
        inert
            .ideal()
            .contains(&image.sub(&expected).unwrap())
            .unwrap()
    );
    assert!(!inert.ideal().contains(&image.sub(&omega).unwrap()).unwrap());
    let second = inert.frobenius(&image).unwrap();
    assert!(
        inert
            .ideal()
            .contains(&omega.sub(&second).unwrap())
            .unwrap()
    );

    for split in quadratic.prime_decomposition(11).unwrap() {
        let image = split.frobenius(&omega).unwrap();
        assert!(split.ideal().contains(&image.sub(&omega).unwrap()).unwrap());
    }
    let nonintegral = quadratic.element(vec![fraction(1, 2)]).unwrap();
    assert!(matches!(
        inert.frobenius(&nonintegral),
        Err(AntError::InvalidInput(_))
    ));
    assert!(matches!(
        inert.frobenius(&field(&[-2, 0, 1]).one()),
        Err(AntError::InvalidInput(_))
    ));
}

#[test]
fn maximal_order_over_q_and_in_quadratic_presentations() {
    let rational = field(&[-7, 1]);
    assert_eq!(rational.signature(), (1, 0));
    assert_eq!(rational.discriminant(), &BigInt::one());
    assert_eq!(rational.generator().coefficients(), &[q(7)]);
    assert_eq!(
        splitting(&rational.prime_decomposition(2).unwrap()),
        [(1, 1)]
    );

    let real_quadratic = field(&[-20, 0, 1]);
    assert_eq!(real_quadratic.signature(), (2, 0));
    assert_eq!(real_quadratic.discriminant(), &BigInt::from(5));
    assert_eq!(real_quadratic.index(), &BigInt::from(4));
    let golden_ratio = real_quadratic
        .element(vec![fraction(1, 2), fraction(1, 4)])
        .unwrap();
    let coordinates = real_quadratic.integral_coordinates(&golden_ratio).unwrap();
    assert_eq!(
        real_quadratic.integral_element(&coordinates).unwrap(),
        golden_ratio
    );
    assert_eq!(golden_ratio.norm().unwrap(), q(-1));

    let imaginary_quadratic = field(&[3, 0, 1]);
    assert_eq!(imaginary_quadratic.signature(), (0, 1));
    assert_eq!(imaginary_quadratic.discriminant(), &BigInt::from(-3));
    assert_eq!(imaginary_quadratic.index(), &BigInt::from(2));
}

#[test]
fn round_two_enlarges_cubic_and_biquadratic_orders() {
    let pure = field(&[-10, 0, 0, 1]);
    assert_eq!(pure.signature(), (1, 1));
    assert_eq!(pure.discriminant(), &BigInt::from(-300));
    assert_eq!(pure.index(), &BigInt::from(3));
    let integer = pure.element(vec![fraction(1, 3); 3]).unwrap();
    assert!(pure.integral_coordinates(&integer).is_ok());
    assert_eq!(
        splitting(&pure.prime_decomposition(3).unwrap()),
        [(1, 1), (2, 1)]
    );
    check_prime_product(&pure, 3);

    // The biquadratic field has no Frobenius element acting as a four-cycle.
    let biquadratic = field(&[1, 0, -10, 0, 1]);
    assert_eq!(biquadratic.signature(), (4, 0));
    assert_eq!(biquadratic.discriminant(), &BigInt::from(2304));
    assert_eq!(biquadratic.index(), &BigInt::from(8));
    check_prime_product(&biquadratic, 2);
    check_prime_product(&biquadratic, 3);
}

#[test]
fn decomposes_at_an_index_prime_without_a_monogenic_residue_algebra() {
    let dedekind = field(&[-8, -2, -1, 1]);
    assert_eq!(dedekind.discriminant(), &BigInt::from(-503));
    assert_eq!(dedekind.index(), &BigInt::from(2));
    let factors = dedekind.prime_decomposition(2).unwrap();
    assert_eq!(splitting(&factors), [(1, 1), (1, 1), (1, 1)]);
    assert!(
        factors
            .windows(2)
            .all(|pair| pair[0].ideal() != pair[1].ideal())
    );
    check_prime_product(&dedekind, 2);
}

#[test]
fn distinguishes_split_inert_and_ramified_primes() {
    let quadratic = field(&[-5, 0, 1]);
    for (p, expected) in [
        (2, vec![(1, 2)]),
        (5, vec![(2, 1)]),
        (11, vec![(1, 1), (1, 1)]),
        (2_305_843_009_213_693_951, vec![(1, 1), (1, 1)]),
        (18_446_744_073_709_551_557, vec![(1, 2)]),
    ] {
        assert_eq!(
            splitting(&quadratic.prime_decomposition(p).unwrap()),
            expected
        );
        check_prime_product(&quadratic, p);
    }
}

#[test]
fn computes_exact_norms_and_inverses_of_elements() {
    let cubic = field(&[-2, 0, 0, 1]);
    assert_eq!(cubic.discriminant(), &BigInt::from(-108));
    assert_eq!(cubic.index(), &BigInt::one());
    let a = cubic.generator().add(&cubic.one()).unwrap();
    assert_eq!(a.norm().unwrap(), q(3));
    assert_eq!(a.mul(&a.inverse().unwrap()).unwrap(), cubic.one());
    assert_eq!(a.div(&a).unwrap(), cubic.one());
    assert_eq!(cubic.zero().norm().unwrap(), q(0));
    assert!(matches!(
        cubic.zero().inverse(),
        Err(AntError::InvalidInput(_))
    ));
    assert_eq!(
        cubic.principal_ideal(&a).unwrap().norm(),
        &a.norm().unwrap().abs().to_integer()
    );
}

#[test]
fn computes_integral_ideal_lattice_operations() {
    let quadratic = field(&[5, 0, 1]);
    let split = quadratic.prime_decomposition(3).unwrap();
    let (a, b) = (split[0].ideal(), split[1].ideal());
    let three = quadratic.element(vec![q(3)]).unwrap();
    let three_ideal = quadratic.principal_ideal(&three).unwrap();
    assert_eq!(a.mul(b).unwrap(), three_ideal);
    assert_eq!(a.intersection(b).unwrap(), three_ideal);
    assert_eq!(a.add(b).unwrap(), quadratic.unit_ideal());
    assert_eq!(a.complement().unwrap(), *b);
    assert!(a.contains(&three).unwrap());
    assert!(!a.contains(&quadratic.one()).unwrap());
    assert!(a.contains_ideal(&three_ideal).unwrap());

    let zero = quadratic.zero_ideal();
    assert_eq!(zero.norm(), &BigInt::zero());
    assert_eq!(quadratic.principal_ideal(&quadratic.zero()).unwrap(), zero);
    assert_eq!(zero.intersection(&zero).unwrap(), zero);
    assert_eq!(zero.intersection(a).unwrap(), zero);
    assert_eq!(zero.mul(a).unwrap(), zero);
    assert!(zero.contains(&quadratic.zero()).unwrap());
    assert!(matches!(zero.complement(), Err(AntError::InvalidInput(_))));
    let fraction = quadratic.element(vec![fraction(1, 2)]).unwrap();
    assert!(!quadratic.unit_ideal().contains(&fraction).unwrap());
    assert!(matches!(
        quadratic.principal_ideal(&fraction),
        Err(AntError::InvalidInput(_))
    ));
}

#[test]
fn rejects_untrusted_fields_elements_and_primes() {
    assert!(matches!(
        NumberField::new(ints(&[-1, 0, 1])),
        Err(AntError::InvalidInput(_))
    ));
    assert!(matches!(
        NumberField::new(ints(&[1, 2])),
        Err(AntError::InvalidInput(_))
    ));
    assert!(matches!(
        NumberField::new(ints(&[1])),
        Err(AntError::InvalidInput(_))
    ));
    assert!(matches!(
        NumberField::with_limits(
            ints(&[-2, 0, 0, 1]),
            NumberFieldLimits::default().with_max_degree(2)
        ),
        Err(AntError::ResourceLimit(_))
    ));
    assert!(matches!(
        NumberField::with_limits(
            ints(&[-2, 0, 1]),
            NumberFieldLimits::default().with_max_coefficient_bits(1)
        ),
        Err(AntError::ResourceLimit(_))
    ));
    let quadratic = NumberField::with_limits(
        ints(&[-5, 0, 1]),
        NumberFieldLimits::default().with_max_prime_split_trials(0),
    )
    .unwrap();
    assert_eq!(
        quadratic.prime_decomposition(49),
        Err(AntError::NotPrime(49))
    );
    assert!(matches!(
        quadratic.prime_decomposition(11),
        Err(AntError::ResourceLimit(_))
    ));
    assert!(matches!(
        quadratic.principal_ideal(&field(&[-2, 0, 1]).one()),
        Err(AntError::InvalidInput(_))
    ));
    assert!(matches!(
        quadratic.element(vec![BigRational::new_raw(1.into(), 0.into())]),
        Err(AntError::InvalidInput(_))
    ));
    assert_eq!(
        quadratic
            .element(vec![BigRational::new_raw((-2).into(), (-2).into())])
            .unwrap(),
        quadratic.one()
    );
}

fn check_prime_product(field: &NumberField, p: u64) {
    let factors = field.prime_decomposition(p).unwrap();
    let mut product = field.unit_ideal();
    let mut degree = 0;
    for factor in factors {
        assert_eq!(factor.prime(), p);
        assert_eq!(
            factor.ideal().norm(),
            &BigInt::from(p).pow(factor.residue_degree() as u32)
        );
        degree += factor.ramification_index() * factor.residue_degree();
        for _ in 0..factor.ramification_index() {
            product = product.mul(factor.ideal()).unwrap();
        }
    }
    assert_eq!(degree, field.degree());
    let p = field
        .element(vec![BigRational::from_integer(p.into())])
        .unwrap();
    assert_eq!(product, field.principal_ideal(&p).unwrap());
}

fn splitting(factors: &[PrimeIdealFactor]) -> Vec<(usize, usize)> {
    let mut invariants: Vec<_> = factors
        .iter()
        .map(|factor| (factor.ramification_index(), factor.residue_degree()))
        .collect();
    invariants.sort_unstable();
    invariants
}

fn field(polynomial: &[i64]) -> NumberField {
    NumberField::new(ints(polynomial)).unwrap()
}

fn ints(values: &[i64]) -> Vec<BigInt> {
    values.iter().copied().map(BigInt::from).collect()
}

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

#[test]
fn wide_quadratic_discriminant_has_a_hermite_integral_basis() {
    let scaled = NumberField::new(ints(&[-5_000_000_000_000_000_000, 0, 1])).unwrap();
    assert_eq!(*scaled.discriminant(), BigInt::from(5));
    assert_eq!(*scaled.index(), BigInt::from(2_000_000_000));
    assert_eq!(
        scaled.integral_basis(),
        [
            vec![
                BigRational::new(1.into(), 2.into()),
                BigRational::new(1.into(), 2_000_000_000.into())
            ],
            vec![
                BigRational::zero(),
                BigRational::new(1.into(), 1_000_000_000.into())
            ],
        ]
    );
    let gaussian = NumberField::new(ints(&[9_000_000_000_000_000_000, 0, 1])).unwrap();
    assert_eq!(*gaussian.discriminant(), BigInt::from(-4));
    assert_eq!(*gaussian.index(), BigInt::from(3_000_000_000_u64));
}
fn fraction(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

#[test]
fn scaled_quartic_keeps_the_presented_generator_and_index() {
    let base = field(&[881, 168, -66, -8, 1]);
    assert_eq!(*base.discriminant(), 2000.into());
    assert_eq!(*base.index(), 4864.into());
    for scale in [BigInt::from(3), 9.into(), 27.into(), BigInt::one() << 128] {
        let polynomial = vec![
            scale.pow(4) * 881,
            scale.pow(3) * 168,
            scale.pow(2) * -66,
            &scale * -8,
            1.into(),
        ];
        let scaled = NumberField::new(polynomial.clone()).unwrap();
        assert_eq!(scaled.polynomial(), polynomial);
        assert_eq!(scaled.discriminant(), base.discriminant());
        assert_eq!(*scaled.index(), base.index() * scale.pow(6));
        assert_eq!(scaled.generator().norm().unwrap(), q(881) * scale.pow(4));
        let root = scaled
            .element(vec![q(0), BigRational::new(1.into(), scale)])
            .unwrap();
        assert_eq!(root.norm().unwrap(), q(881));
        assert_eq!(
            scaled.integral_coordinates(&root).unwrap(),
            base.integral_coordinates(&base.generator()).unwrap()
        );
        check_prime_product(&scaled, 2);
    }
}

#[test]
fn wide_cubic_discriminant_uses_round_two() {
    let cubic = field(&[-2_000_000_002, 0, 0, 1]);
    let power_discriminant = BigInt::from(2_000_000_002).pow(2) * -27;
    assert_eq!(
        cubic.discriminant() * cubic.index().pow(2),
        power_discriminant
    );
    check_prime_product(&cubic, 3);
}

#[test]
fn totally_real_quartic_class_group() {
    let quartic = field(&[-2, -48, 44, -12, 1]);
    assert_eq!(quartic.signature(), (4, 0));
    assert_eq!(*quartic.discriminant(), BigInt::from(7168));
    // The only Minkowski primes have norms 2 and 7, generated by t and t−3.
    assert_eq!(quartic.generator().norm().unwrap(), q(-2));
    assert_eq!(
        quartic.element(vec![q(-3), q(1)]).unwrap().norm().unwrap(),
        q(7)
    );
    let group = super::class_group::class_group(&quartic).unwrap();
    assert_eq!(group.class_number(), BigInt::one());
}

#[test]
fn rational_quartic_uses_the_least_integral_multiple() {
    let polynomial = vec![
        fraction(881, 81),
        fraction(56, 9),
        fraction(-22, 3),
        fraction(-8, 3),
        q(1),
    ];
    let field = NumberField::from_rationals(polynomial.clone()).unwrap();
    assert_eq!(field.polynomial(), ints(&[881, 504, -594, -216, 81]));
    assert_eq!(field.discriminant(), &BigInt::from(2000));
    assert_eq!(field.index(), &BigInt::from(4864));
    assert_eq!(field.generator().norm().unwrap(), fraction(881, 81));
    assert_eq!(field.element(polynomial).unwrap(), field.zero());
    assert!(field.integral_coordinates(&field.generator()).is_err());
    let beta = field.element(vec![q(0), q(3)]).unwrap();
    let coordinates = field.integral_coordinates(&beta).unwrap();
    assert_eq!(field.integral_element(&coordinates).unwrap(), beta);
    assert_eq!(beta.norm().unwrap(), q(881));
    check_prime_product(&field, 5);
}

#[test]
fn rational_orders_normalize_nonmonic_input_and_reject_invalid_coefficients() {
    let field = NumberField::from_rationals(vec![q(-5), q(0), q(4)]).unwrap();
    assert_eq!(
        field,
        NumberField::from_rationals(vec![fraction(-5, 4), q(0), q(1)]).unwrap()
    );
    assert_eq!(*field.index(), BigInt::from(2));
    let units = super::units::unit_group(&field).unwrap();
    assert_eq!(units.fundamental_units()[0].norm().unwrap(), q(-1));
    assert_eq!(
        units.fundamental_units()[0].coefficients(),
        &[fraction(1, 2), q(1)]
    );
    let limits = NumberFieldLimits::default().with_max_degree(1);
    assert!(matches!(
        NumberField::from_rationals_with_limits(vec![q(-5), q(0), q(4)], limits),
        Err(AntError::ResourceLimit(_))
    ));
    for invalid in [
        vec![q(1)],
        vec![q(1), q(0)],
        vec![q(1), BigRational::new_raw(1.into(), 0.into())],
        vec![fraction(-1, 4), q(0), q(1)],
    ] {
        assert!(matches!(
            NumberField::from_rationals(invalid),
            Err(AntError::InvalidInput(_))
        ));
    }
}

#[test]
fn big_prime_radical_enlarges_a_nonmaximal_pure_cubic() {
    // p = 2^64 + 13, p² ≢ ±1 mod 9. The integral basis contains α²/p.
    let p: BigInt = (BigInt::one() << 64) + 13;
    let cubic = NumberField::new(vec![-p.pow(2), 0.into(), 0.into(), 1.into()]).unwrap();
    assert_eq!(cubic.index(), &p);
    assert_eq!(*cubic.discriminant(), p.pow(2) * -27);
    let beta = cubic
        .element(vec![q(0), q(0), BigRational::new(1.into(), p.clone())])
        .unwrap();
    assert_eq!(beta.norm().unwrap(), BigRational::from_integer(p));
    assert!(cubic.integral_coordinates(&beta).is_ok());
}

#[test]
fn perfect_cube_dilation_does_not_require_factoring_the_scale() {
    let scale = ((BigInt::one() << 127_usize) - 1_u32) * ((BigInt::one() << 89_usize) - 1_u32);
    let polynomial = vec![scale.pow(3) * -2, 0.into(), 0.into(), 1.into()];
    let field = NumberField::new(polynomial).unwrap();
    assert_eq!(field.discriminant(), &BigInt::from(-108));
    assert_eq!(field.index(), &scale.pow(3));
    let alpha = field
        .element(vec![q(0), BigRational::new(1.into(), scale)])
        .unwrap();
    assert_eq!(alpha.norm().unwrap(), q(2));
}
