use super::*;
use symrs_algebra::factorization::cyclotomic_polynomial;

#[test]
fn real_place_changes_rational_ray_class_field() {
    let limits = CyclotomicLimits::default();
    let full = rational_ray_class_field(5, true, limits).unwrap();
    assert_eq!(full.kernel(), &[1]);
    assert_eq!(full.conductor(), 5);
    assert_eq!(full.defining_polynomial(), &polynomial(&[1, 1, 1, 1, 1]));
    assert!(!full.is_totally_real());

    let real = rational_ray_class_field(5, false, limits).unwrap();
    assert_eq!(real.kernel(), &[1, 4]);
    assert_eq!(real.conductor(), 5);
    assert!(real.is_totally_real());
    assert_eq!(real.defining_polynomial(), &polynomial(&[-1, 1, 1]));
    assert_eq!(real.generator_polynomial(), &polynomial(&[-1, 0, -1, -1]));
    assert_splitting(&real, 2, (1, 2, 1, Some(2)));
    assert_splitting(&real, 19, (1, 1, 2, Some(1)));
    assert_splitting(&real, 5, (2, 1, 1, None));
}

#[test]
fn subgroup_construction_is_independent_of_generating_set() {
    let limits = CyclotomicLimits::default();
    let field = cyclotomic_subfield(24, &[5, 7], limits).unwrap();
    assert_eq!(field.kernel(), &[1, 5, 7, 11]);
    assert_eq!(field.conductor(), 24);
    assert_eq!(field.defining_polynomial(), &polynomial(&[6, 0, 1]));
    assert_eq!(
        field,
        cyclotomic_subfield(24, &[11, 29, 11], limits).unwrap()
    );
    let generator = field.generator_polynomial();
    let relation = (generator * generator) + polynomial(&[6]);
    assert!(
        relation
            .div_rem(&cyclotomic_polynomial(24).unwrap())
            .unwrap()
            .1
            .is_zero()
    );
}

#[test]
fn conductor_distinguishes_ramification_from_the_input_modulus() {
    let limits = CyclotomicLimits::default();
    let descended = cyclotomic_subfield(12, &[7], limits).unwrap();
    let full = rational_ray_class_field(6, true, limits).unwrap();
    for field in [descended, full] {
        assert_eq!(field.conductor(), 3);
        assert_eq!(field.defining_polynomial(), &polynomial(&[1, 1, 1]));
        assert_splitting(&field, 2, (1, 2, 1, Some(2)));
        assert_splitting(&field, 3, (2, 1, 1, None));
    }
    let ramified = rational_ray_class_field(40, true, limits).unwrap();
    assert_splitting(&ramified, 5, (4, 2, 2, None));
    let real = rational_ray_class_field(40, false, limits).unwrap();
    assert_splitting(&real, 5, (4, 2, 1, None));
}

#[test]
fn trivial_field_uses_the_unique_residue_modulo_one() {
    let limits = CyclotomicLimits::default();
    for (modulus, sign) in [(1, true), (2, true), (4, false)] {
        let field = rational_ray_class_field(modulus, sign, limits).unwrap();
        assert_eq!(field.modulus(), modulus);
        assert_eq!(field.conductor(), 1);
        assert!(field.is_totally_real());
        assert_eq!(field.defining_polynomial(), &polynomial(&[0, 1]));
        assert_splitting(&field, 2, (1, 1, 1, Some(0)));
    }
}

#[test]
fn invalid_inputs_and_resource_limits_return_typed_errors() {
    let limits = CyclotomicLimits::default();
    assert!(matches!(
        cyclotomic_subfield(0, &[], limits),
        Err(AntError::InvalidInput(_))
    ));
    assert!(matches!(
        cyclotomic_subfield(12, &[6], limits),
        Err(AntError::InvalidInput(_))
    ));
    assert!(matches!(
        cyclotomic_subfield(5, &[], limits.with_max_modulus(4)),
        Err(AntError::ResourceLimit("cyclotomic modulus"))
    ));
    assert!(matches!(
        cyclotomic_subfield(5, &[], limits.with_max_degree(3)),
        Err(AntError::ResourceLimit("cyclotomic subfield degree"))
    ));
    assert!(matches!(
        cyclotomic_subfield(24, &[5, 7], limits.with_max_coefficient_bits(2)),
        Err(AntError::ResourceLimit("cyclotomic coefficient bits"))
    ));
    let field = rational_ray_class_field(5, false, limits).unwrap();
    assert_eq!(field.prime_splitting(4), Err(AntError::NotPrime(4)));
}

fn assert_splitting(
    field: &CyclotomicSubfield,
    prime: u64,
    expected: (usize, usize, usize, Option<u64>),
) {
    let splitting = field.prime_splitting(prime).unwrap();
    let (e, f, g) = (
        splitting.ramification_index,
        splitting.residue_degree,
        splitting.prime_count,
    );
    assert_eq!((e, f, g, splitting.artin_symbol), expected);
    assert_eq!(e * f * g, field.degree());
}

fn polynomial(coefficients: &[i32]) -> UniPolynomial {
    UniPolynomial::from_coefficients(
        coefficients
            .iter()
            .map(|&c| BigRational::from_integer(c.into())),
    )
}
