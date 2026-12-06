use super::*;

fn poly(coefficients: &[i64]) -> UniPolynomial {
    UniPolynomial::from_coefficients(
        coefficients
            .iter()
            .map(|&c| BigRational::from_integer(c.into())),
    )
}

#[test]
fn classifies_degrees_one_to_four() {
    use GaloisGroup::*;
    let cases: &[(&[i64], GaloisGroup)] = &[
        (&[3, 2], Trivial),
        (&[-2, 0, 1], C2),
        (&[-1, -2, 1, 1], C3),
        (&[-2, 0, 0, 1], S3),
        (&[1, 1, 1, 1, 1], C4),
        (&[1, 0, 0, 0, 1], V4),
        (&[-2, 0, 0, 0, 1], D4),
        (&[12, 8, 0, 0, 1], A4),
        (&[-1, -1, 0, 0, 1], S4),
    ];
    for &(coefficients, group) in cases {
        assert_eq!(
            galois_group(&poly(coefficients)),
            Ok(group),
            "{coefficients:?}"
        );
    }
}

#[test]
fn classifies_all_quintic_groups_without_cycle_search() {
    use GaloisGroup::*;
    let cases: &[(&[i64], GaloisGroup)] = &[
        (&[1, 3, -3, -4, 1, 1], C5),
        (&[1, 0, -1, 2, -2, 1], D5),
        (&[-2, 0, 0, 0, 0, 1], F20),
        (&[16, 20, 0, 0, 0, 1], A5),
        (&[-1, -1, 0, 0, 0, 1], S5),
    ];
    let limits = GaloisLimits::default().with_max_prime(0);
    for &(coefficients, group) in cases {
        assert_eq!(
            galois_group_with_limits(&poly(coefficients), limits),
            Ok(group),
            "{coefficients:?}"
        );
    }
}

#[test]
fn certifies_requested_quintic_examples_under_default_limits() {
    assert_eq!(
        galois_group(&poly(&[-1, -1, 0, 0, 0, 1])),
        Ok(GaloisGroup::S5)
    );
    assert_eq!(
        galois_group(&poly(&[-2, 0, 0, 0, 0, 1])),
        Ok(GaloisGroup::F20)
    );
}

#[test]
fn certifies_cyclotomic_sextics_without_prime_search() {
    let limits = GaloisLimits::default().with_max_prime(0);
    for coefficients in [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 0, 0, 1],
        [1, -1, 1, -1, 1, -1, 1],
        [1, 0, 0, -1, 0, 0, 1],
    ] {
        let group = galois_group_with_limits(&poly(&coefficients), limits).unwrap();
        assert_eq!(group, GaloisGroup::C6);
        assert_eq!(group.order(), 6);
        assert!(group.is_solvable());
    }
}

#[test]
fn certifies_a_sextic_or_returns_a_typed_unresolved_result() {
    let sextic = poly(&[-1, -1, 0, 0, 0, 0, 1]);
    assert_eq!(galois_group(&sextic), Ok(GaloisGroup::S6));
    assert_eq!(
        galois_group(&poly(&[-80, -48, 0, 0, 0, 0, 1])),
        Ok(GaloisGroup::A6),
    );
    assert_eq!(
        galois_group_with_limits(&sextic, GaloisLimits::default().with_max_prime(1)),
        Err(AntError::ResourceLimit(
            "no certified sextic Galois group within prime bound"
        )),
    );
    assert!(matches!(
        galois_group(&poly(&[-2, 0, 0, 0, 0, 0, 1])),
        Err(AntError::ResourceLimit(_))
    ));
}

#[test]
fn validates_irreducibility_degree_and_coefficient_bounds() {
    for input in [poly(&[]), poly(&[1]), poly(&[-1, 0, 1]), poly(&[1, -2, 1])] {
        assert!(matches!(
            galois_group(&input),
            Err(AntError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        galois_group(&poly(&[-2, 0, 0, 0, 0, 0, 0, 1])),
        Err(AntError::Unsupported(_)),
    ));
    let limited = GaloisLimits::default().with_max_coefficient_bits(1);
    assert!(matches!(
        galois_group_with_limits(&poly(&[-2, 0, 1]), limited),
        Err(AntError::ResourceLimit(_)),
    ));
}

#[test]
fn handles_rational_coefficient_models() {
    let rational = UniPolynomial::from_coefficients([
        BigRational::new((-1).into(), 5.into()),
        BigRational::new((-1).into(), 7.into()),
        BigRational::default(),
        BigRational::default(),
        BigRational::default(),
        BigRational::new(1.into(), 7.into()),
    ]);
    assert_eq!(galois_group(&rational), Ok(GaloisGroup::S5));
}

#[test]
fn validates_raw_rational_representations() {
    let invalid = UniPolynomial::from_coefficients([
        BigRational::one(),
        BigRational::new_raw(1.into(), 0.into()),
    ]);
    assert!(matches!(
        galois_group(&invalid),
        Err(AntError::InvalidInput(_))
    ));
    let equivalent_to_x_cubed_minus_two = UniPolynomial::from_coefficients([
        BigRational::new_raw(6.into(), (-3).into()),
        BigRational::default(),
        BigRational::default(),
        BigRational::new_raw((-6).into(), (-6).into()),
    ]);
    assert_eq!(
        galois_group(&equivalent_to_x_cubed_minus_two),
        Ok(GaloisGroup::S3)
    );
}

#[test]
fn certifies_root_field_automorphisms_and_discriminant_subfield() {
    let quartic = poly(&[1, 0, 0, 0, 1]);
    let field = root_field(quartic.coefficients().to_vec()).unwrap();
    let images = root_field_automorphisms(&field).unwrap();
    assert_eq!(images.len(), 4);
    assert_eq!(images[0], field.generator());
    assert!(
        images
            .iter()
            .all(|image| image.pow(4).unwrap().add(&field.one()).unwrap().is_zero())
    );
    assert_eq!(discriminant_quadratic_subfield(&field).unwrap(), None);

    let cubic = poly(&[-2, 0, 0, 1]);
    let field = root_field(cubic.coefficients().to_vec()).unwrap();
    assert_eq!(
        root_field_automorphisms(&field).unwrap(),
        vec![field.generator()]
    );
    assert_eq!(
        discriminant_quadratic_subfield(&field).unwrap(),
        Some(poly(&[108, 0, 1]))
    );
}
