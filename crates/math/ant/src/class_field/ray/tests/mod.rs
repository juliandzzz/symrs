use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::One;

use super::{RayClassLimits, RayClassModulus, ray_class_group};
use crate::AntError;
use crate::number_field::class_group::ClassGroupLimits;
use crate::number_field::{IntegralIdeal, NumberField};

fn field(polynomial: &[i64]) -> NumberField {
    NumberField::new(polynomial.iter().copied().map(BigInt::from).collect()).unwrap()
}

fn integer_ideal(field: &NumberField, integer: i64) -> IntegralIdeal {
    let value = field
        .element(vec![BigRational::from_integer(integer.into())])
        .unwrap();
    field.principal_ideal(&value).unwrap()
}

#[test]
fn rational_ray_group_gives_artin_coordinates_and_frobenius_orders() {
    let q = field(&[0, 1]);
    let modulus = RayClassModulus::new(integer_ideal(&q, 40), vec![0]).unwrap();
    let group = ray_class_group(&modulus, RayClassLimits::default()).unwrap();
    assert_eq!(group.conductor(), &modulus);
    assert_eq!(group.order(), 16);
    assert_eq!(group.invariant_factors(), &[2.into(), 2.into(), 4.into()]);

    let a = group.artin(&integer_ideal(&q, 3)).unwrap();
    let b = group.artin(&integer_ideal(&q, 7)).unwrap();
    let product = group.artin(&integer_ideal(&q, 21)).unwrap();
    for (((x, y), z), modulus) in a.iter().zip(&b).zip(product).zip(group.invariant_factors()) {
        assert_eq!((x + y).mod_floor(modulus), z);
    }
    let three = &q.prime_decomposition(3).unwrap()[0];
    let forty_one = &q.prime_decomposition(41).unwrap()[0];
    assert_eq!(group.frobenius(three).unwrap(), a);
    assert_eq!(group.residue_degree(three).unwrap(), 4.into());
    assert!(group.splits_completely(forty_one).unwrap());
}

#[test]
fn conductor_removes_redundant_finite_and_infinite_conditions() {
    let q = field(&[0, 1]);
    let modulus = RayClassModulus::new(integer_ideal(&q, 10), vec![]).unwrap();
    let group = ray_class_group(&modulus, RayClassLimits::default()).unwrap();
    assert_eq!(group.order(), 2);
    assert_eq!(group.conductor().finite_ideal(), &integer_ideal(&q, 5));
    assert!(group.conductor().real_places().is_empty());
    let two = &q.prime_decomposition(2).unwrap()[0];
    let five = &q.prime_decomposition(5).unwrap()[0];
    assert!(!group.splits_completely(two).unwrap());
    assert!(matches!(
        group.frobenius(five),
        Err(AntError::InvalidInput(_))
    ));

    let k = field(&[-5, 0, 1]);
    let all_real = RayClassModulus::new(k.unit_ideal(), vec![1, 0]).unwrap();
    let narrow = ray_class_group(&all_real, RayClassLimits::default()).unwrap();
    assert_eq!(narrow.order(), 1);
    assert!(narrow.conductor().real_places().is_empty());
}

#[test]
fn narrow_real_quadratic_group_certifies_signs_at_both_places() {
    let k = field(&[-3, 0, 1]);
    let modulus = RayClassModulus::new(k.unit_ideal(), vec![0, 1]).unwrap();
    let narrow = ray_class_group(&modulus, RayClassLimits::default()).unwrap();
    assert_eq!(narrow.invariant_factors(), &[2.into()]);
    assert_eq!(narrow.conductor(), &modulus);
    let two = &k.prime_decomposition(2).unwrap()[0];
    let seven = &k.prime_decomposition(7).unwrap()[0];
    assert!(!narrow.splits_completely(two).unwrap());
    assert!(narrow.splits_completely(seven).unwrap());
}

#[test]
fn quadratic_ray_group_recovers_a_nonsplit_class_group_extension() {
    let k = field(&[5, 0, 1]);
    let modulus = RayClassModulus::new(integer_ideal(&k, 2), vec![]).unwrap();
    let group = ray_class_group(&modulus, RayClassLimits::default()).unwrap();
    assert_eq!(group.conductor(), &modulus);
    assert_eq!(group.invariant_factors(), &[4.into()]);
    let threes = k.prime_decomposition(3).unwrap();
    assert_eq!(threes.len(), 2);
    assert_eq!(group.residue_degree(&threes[0]).unwrap(), 4.into());
    let sum = &group.frobenius(&threes[0]).unwrap()[0] + &group.frobenius(&threes[1]).unwrap()[0];
    assert_eq!(sum, BigInt::from(4));
    assert_eq!(group.artin(&integer_ideal(&k, 3)).unwrap(), vec![0.into()]);
}

#[test]
fn quadratic_ray_groups_at_ramified_moduli() {
    let k = field(&[6, 0, 1]);
    // Adjoin a prime over 5 to (O/m)×/{±1}: its ordinary class has
    // order two and its square is the principal ideal (1 ± 2√−6).
    let cases: &[(i64, usize, &[i64])] = &[
        (3, 6, &[6]),
        (8, 32, &[4, 8]),
        (12, 48, &[4, 12]),
        (24, 192, &[2, 4, 24]),
    ];
    let limits = RayClassLimits::default().with_class_group_limits(
        ClassGroupLimits::default().with_max_principality_candidates(10_000),
    );
    let primes = k.prime_decomposition(5).unwrap();
    for &(m, order, factors) in cases {
        let modulus = RayClassModulus::new(integer_ideal(&k, m), vec![]).unwrap();
        let group = ray_class_group(&modulus, limits).unwrap();
        assert_eq!(group.order(), order, "modulus {m}");
        assert_eq!(
            group.invariant_factors(),
            factors
                .iter()
                .copied()
                .map(BigInt::from)
                .collect::<Vec<_>>(),
            "modulus {m}",
        );
        assert_eq!(
            group.residue_degree(&primes[0]).unwrap(),
            BigInt::from(*factors.last().unwrap()),
            "modulus {m}",
        );
    }
}

#[test]
fn a_prime_above_the_same_rational_prime_as_the_modulus_can_split_or_be_inert() {
    let k = field(&[1, 0, 1]);
    let thirteens = k.prime_decomposition(13).unwrap();
    assert_eq!(thirteens.len(), 2);
    let modulus = RayClassModulus::new(thirteens[0].ideal().clone(), vec![]).unwrap();
    let group = ray_class_group(&modulus, RayClassLimits::default()).unwrap();
    assert_eq!(group.invariant_factors(), &[3.into()]);
    assert_eq!(group.residue_degree(&thirteens[1]).unwrap(), 3.into());
    assert!(matches!(
        group.frobenius(&thirteens[0]),
        Err(AntError::InvalidInput(_))
    ));
}

#[test]
fn complex_cubic_finite_and_real_conditions_can_interact() {
    let k = field(&[-2, 0, 0, 1]);
    let two = &k.prime_decomposition(2).unwrap()[0];
    let three = &k.prime_decomposition(3).unwrap()[0];
    let modulus = RayClassModulus::new(three.ideal().clone(), vec![0]).unwrap();
    let group = ray_class_group(&modulus, RayClassLimits::default()).unwrap();
    assert_eq!(group.invariant_factors(), &[2.into()]);
    assert_eq!(group.conductor(), &modulus);
    assert_eq!(group.residue_degree(two).unwrap(), 2.into());
}

#[test]
fn ordinary_ideal_classes_give_hilbert_class_field_frobenius() {
    let k = field(&[23, 0, 1]);
    let modulus = RayClassModulus::new(k.unit_ideal(), vec![]).unwrap();
    let group = ray_class_group(&modulus, RayClassLimits::default()).unwrap();
    assert_eq!(group.invariant_factors(), &[3.into()]);
    assert_eq!(group.conductor(), &modulus);
    let two = &k.prime_decomposition(2).unwrap()[0];
    let five = &k.prime_decomposition(5).unwrap()[0];
    assert_eq!(group.residue_degree(two).unwrap(), 3.into());
    assert!(group.residue_degree(five).unwrap().is_one());
}

#[test]
fn invalid_inputs_and_resource_exhaustion_do_not_produce_a_group() {
    let q = field(&[0, 1]);
    assert!(RayClassModulus::new(q.zero_ideal(), vec![]).is_err());
    assert!(RayClassModulus::new(q.unit_ideal(), vec![0, 0]).is_err());
    assert!(RayClassModulus::new(q.unit_ideal(), vec![1]).is_err());
    let modulus = RayClassModulus::new(integer_ideal(&q, 5), vec![0]).unwrap();
    for limit in [
        RayClassLimits::default().with_max_classes(3),
        RayClassLimits::default().with_max_generator_prime(1),
        RayClassLimits::default().with_max_modulus_norm(4),
        RayClassLimits::default().with_max_unit_images(1),
    ] {
        assert!(matches!(
            ray_class_group(&modulus, limit),
            Err(AntError::ResourceLimit(_))
        ));
    }
}
