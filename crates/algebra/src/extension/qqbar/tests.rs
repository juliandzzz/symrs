use super::*;
use crate::ball::RealBall;

fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn integer(n: i64) -> Qqbar {
    Qqbar::from_rational(q(n))
}

fn p(bits: u32) -> BinaryPrecision {
    BinaryPrecision::new(bits).unwrap()
}

fn poly(c: &[i64]) -> UniPolynomial {
    UniPolynomial::from_coefficients(c.iter().copied().map(q))
}

fn interval(a: i64, b: i64) -> RealBall {
    RealBall::from_bounds(q(a), q(b), p(96)).unwrap()
}

fn coefficients(a: &Qqbar, c: &[i64]) {
    assert_eq!(
        a.minimal_polynomial(),
        c.iter().copied().map(BigInt::from).collect::<Vec<_>>()
    );
}

#[test]
fn closed_isolator_removes_multiplicity_and_rejects_missing_or_ambiguous_roots() {
    let f = poly(&[-2, 0, 1]);
    let repeated = f.mul(&f).mul(&poly(&[1, 0, 1])).scale(&(-q(3) / q(7)));
    let select =
        |a, b| Qqbar::from_isolating_ball(&repeated, &ComplexBall::from_real(interval(a, b)));
    let root = select(1, 2).unwrap();
    coefficients(&root, &[-2, 0, 1]);
    assert_eq!(root, integer(2).nth_root(2).unwrap());
    assert_eq!(select(-2, -1).unwrap(), root.neg().unwrap());
    assert_eq!(select(-2, 2), Err(ExtensionError::AmbiguousEmbedding));
    assert_eq!(select(0, 1), Err(ExtensionError::AmbiguousEmbedding));
    assert_eq!(
        Qqbar::from_isolating_ball(&UniPolynomial::zero(), &ComplexBall::zero(p(64))),
        Err(ExtensionError::InvalidMinimalPolynomial)
    );
}

#[test]
fn boundary_and_partial_overlaps_are_not_decided_by_midpoint_or_tolerance() {
    // The irrational root i*sqrt(2) is exactly on the left side of this box.
    let f = poly(&[2, 0, 1]);
    let side = ComplexBall::new(interval(0, 1), interval(1, 2));
    let root = Qqbar::from_isolating_ball(&f, &side).unwrap();
    assert_eq!(root, integer(-2).nth_root(2).unwrap());
    let approx = root.enclosure(p(256)).unwrap();
    let below = ComplexBall::new(
        interval(-1, 1),
        RealBall::from_bounds(q(1), approx.imaginary().lower(), p(256)).unwrap(),
    );
    assert_eq!(
        Qqbar::from_isolating_ball(&f, &below),
        Err(ExtensionError::AmbiguousEmbedding)
    );
    let above = ComplexBall::new(
        interval(-1, 1),
        RealBall::from_bounds(q(1), approx.imaginary().upper(), p(256)).unwrap(),
    );
    assert_eq!(Qqbar::from_isolating_ball(&f, &above).unwrap(), root);
}

#[test]
fn nested_radicals_recover_the_minimal_factor_and_embedding() {
    let a = integer(2).nth_root(2).unwrap();
    let b = integer(3).nth_root(2).unwrap();
    let sum = a.add(&b).unwrap();
    coefficients(&sum, &[1, 0, -10, 0, 1]);
    let square = integer(5).add(&integer(24).nth_root(2).unwrap()).unwrap();
    assert_eq!(sum.pow(2).unwrap(), square);
    assert_eq!(square.nth_root(2).unwrap(), sum);
    let diff = b.sub(&a).unwrap();
    assert_ne!(diff, sum);
    assert_eq!(sum.mul(&diff).unwrap(), integer(1));
    assert_eq!(sum.pow(-1).unwrap(), diff);
    let three = sum.add(&integer(5).nth_root(2).unwrap()).unwrap();
    assert_eq!(three.degree(), 8);
    assert_eq!(three.sub(&sum).unwrap(), integer(5).nth_root(2).unwrap());
}

#[test]
fn complex_projections_and_principal_roots_respect_the_cut() {
    let z = integer(-8).nth_root(3).unwrap();
    coefficients(&z, &[4, -2, 1]);
    assert_eq!(z.pow(3).unwrap(), integer(-8));
    assert_eq!(z.real_part().unwrap(), integer(1));
    assert_eq!(z.imag_part().unwrap(), integer(3).nth_root(2).unwrap());
    assert_eq!(z.abs().unwrap(), integer(2));
    assert_eq!(z.cmp_real(&z.conjugate()).unwrap(), Ordering::Equal);
    assert_ne!(z, z.conjugate());
    assert_eq!(z.div(&z.conjugate()).unwrap().pow(3).unwrap(), integer(1));
    let below = integer(-1).sub(&Qqbar::i()).unwrap();
    let root = below.nth_root(2).unwrap();
    assert!(
        root.enclosure(p(256))
            .unwrap()
            .imaginary()
            .is_strictly_negative()
    );
    assert_eq!(root.pow(2).unwrap(), below);
}

#[test]
fn exact_comparison_and_refinement_resolve_three_hundred_bit_cancellation() {
    let delta = BigRational::new(BigInt::one(), BigInt::one() << 300);
    let small = Qqbar::from_rational(delta);
    let a = integer(2).nth_root(2).unwrap();
    let b = a.add(&small).unwrap();
    assert_eq!(a.cmp_real(&b).unwrap(), Ordering::Less);
    assert_eq!(b.sub(&a).unwrap(), small);
    let c = Qqbar::i().add(&a).unwrap();
    for bits in [96, 256, 768] {
        let z = c.enclosure(p(bits)).unwrap();
        let tolerance = BigRational::new(BigInt::one(), BigInt::one() << bits);
        assert!(z.real().radius() <= &tolerance && z.imaginary().radius() <= &tolerance);
        assert!(z.imaginary().contains(&q(1)));
        assert!(z.real().lower().pow(2) < q(2) && z.real().upper().pow(2) > q(2));
    }
}

#[test]
fn nonmonic_resultants_agree_with_exact_quadratic_field_arithmetic() {
    let a = integer(2).nth_root(2).unwrap().div(&integer(3)).unwrap();
    let b = integer(3).nth_root(2).unwrap().div(&integer(5)).unwrap();
    coefficients(&a, &[-2, 0, 9]);
    coefficients(&a.mul(&b).unwrap(), &[-2, 0, 75]);
    let sum = a.add(&b).unwrap();
    // ((x² - (2/9+3/25))² - 4*2*3/(9*25)) * 225².
    coefficients(&sum, &[529, 0, -34650, 0, 50625]);
    assert_eq!(sum.sub(&b).unwrap(), a);
    assert_eq!(
        sum.mul(&a.sub(&b).unwrap()).unwrap().as_rational(),
        Some(q(23) / q(225))
    );
    assert_eq!(a.div(&b).unwrap().mul(&b).unwrap(), a);
}

#[test]
fn repeated_squaring_deflates_degrees_without_pairwise_products() {
    for degree in [8, 16, 32, 64] {
        let root = integer(2).nth_root(degree).unwrap();
        assert_eq!(root.degree(), degree as usize);
        let half_power = root.pow(i64::from(degree / 2)).unwrap();
        assert_eq!(half_power, integer(2).nth_root(2).unwrap());
        assert_eq!(half_power.pow(2).unwrap(), integer(2));
    }
}

#[test]
fn odd_deflation_and_non_even_cubic_powers_agree_with_the_defining_relations() {
    let root = integer(2).nth_root(27).unwrap();
    let cube_root = root.pow(9).unwrap();
    assert_eq!(cube_root, integer(2).nth_root(3).unwrap());
    assert_eq!(cube_root.pow(3).unwrap(), integer(2));
    let f = poly(&[1, -3, 0, 1]);
    let z = Qqbar::from_isolating_ball(&f, &ComplexBall::from_real(interval(1, 2))).unwrap();
    // In Q[z]/(z³ - 3z + 1), z⁻¹ = 3 - z² and z⁴ = 3z² - z.
    let square = z.pow(2).unwrap();
    assert_eq!(z.pow(-1).unwrap(), integer(3).sub(&square).unwrap());
    assert_eq!(
        z.pow(4).unwrap(),
        integer(3).mul(&square).unwrap().sub(&z).unwrap()
    );
    assert_eq!(
        z.pow(-5).unwrap().mul(&z.pow(5).unwrap()).unwrap(),
        integer(1)
    );
}

#[test]
fn tiny_negative_radicals_keep_their_sign_before_absolute_value() {
    let delta = BigRational::new(BigInt::one(), BigInt::one() << 160);
    let a = Qqbar::from_rational(q(1) + delta).nth_root(2).unwrap();
    let negative = integer(1).sub(&a).unwrap();
    assert!(negative.is_real() && !negative.is_zero());
    assert_eq!(negative.cmp_real(&integer(0)).unwrap(), Ordering::Less);
    assert_eq!(negative.abs().unwrap(), a.sub(&integer(1)).unwrap());
}

#[test]
fn exact_constants_extreme_exponents_and_resource_failures() {
    let half = Qqbar::from_rational(BigRational::new_raw((-2).into(), (-4).into()));
    coefficients(&half, &[-1, 2]);
    assert_eq!(half.as_rational(), Some(q(1) / q(2)));
    assert!(integer(0).nth_root(2).unwrap().is_zero());
    assert_eq!(integer(0).pow(0).unwrap(), integer(1));
    assert_eq!(integer(0).pow(-1), Err(ExtensionError::DivisionByZero));
    assert_eq!(
        integer(0).div(&integer(0)),
        Err(ExtensionError::DivisionByZero)
    );
    assert_eq!(Qqbar::i().pow(i64::MIN).unwrap(), integer(1));
    assert_eq!(integer(2).pow(i64::MAX), Err(ExtensionError::ResourceLimit));
    assert_eq!(
        integer(2).nth_root(2).unwrap().pow(i64::MIN),
        Err(ExtensionError::ResourceLimit)
    );
    assert_eq!(
        integer(2).nth_root(0),
        Err(ExtensionError::InvalidRootOrder)
    );
    assert_eq!(
        integer(2).nth_root(u32::MAX),
        Err(ExtensionError::ResourceLimit)
    );
    assert!(matches!(
        symrs_core::with_timeout(std::time::Duration::ZERO, || integer(2).nth_root(32)),
        Err(ExtensionError::Cancelled(_))
    ));
}

#[test]
fn distinct_roots_split_multiplicities_and_keep_complex_embeddings() {
    let repeated = poly(&[1, 0, 1]).try_pow(5).unwrap();
    let input = repeated.mul(&poly(&[0, -1, 3])).mul(&poly(&[-2, 0, 1]));
    let roots = Qqbar::roots(&input).unwrap();
    let sqrt_two = integer(2).nth_root(2).unwrap();
    let i = Qqbar::i();
    let expected = [
        integer(0),
        Qqbar::from_rational(q(1) / q(3)),
        sqrt_two.neg().unwrap(),
        sqrt_two,
        i.conjugate(),
        i,
    ];
    assert_eq!(roots.len(), expected.len());
    assert!(expected.iter().all(|z| roots.contains(z)));
    assert!(Qqbar::roots(&poly(&[9])).unwrap().is_empty());
    assert_eq!(
        Qqbar::roots(&UniPolynomial::zero()),
        Err(ExtensionError::ZeroPolynomial)
    );
}

#[test]
fn polynomial_images_preserve_branch_and_drop_to_proper_subfields() {
    let f = poly(&[-2, 0, 0, 0, 3]);
    let roots = Qqbar::roots(&f).unwrap();
    let g = poly(&[1, 0, -2]).scale(&(q(1) / q(5)));
    let images = Qqbar::evaluate_univariate_many(&g, &roots).unwrap();
    assert_eq!(images.len(), 4);
    for (z, image) in roots.iter().zip(&images) {
        // (1 - 5y)^2 = 4z^4 = 8/3.
        coefficients(image, &[-1, -6, 15]);
        let expected = integer(1)
            .sub(&integer(2).mul(&z.pow(2).unwrap()).unwrap())
            .unwrap()
            .div(&integer(5))
            .unwrap();
        assert_eq!(*image, expected);
    }
    let shifted = g.add(&f.mul(&poly(&[0, 1, 2, 3])));
    assert_eq!(roots[0].evaluate_univariate(&shifted).unwrap(), images[0]);
    assert_eq!(roots[0].evaluate_univariate(&f).unwrap(), integer(0));
}

#[test]
fn polynomial_images_group_conjugates_without_reordering_mixed_arguments() {
    let mut roots = Qqbar::roots(&poly(&[-2, 0, 0, 1])).unwrap();
    roots.insert(1, integer(7));
    roots.push(Qqbar::i());
    let g = poly(&[3, -1, 1]);
    let images = Qqbar::evaluate_univariate_many(&g, &roots).unwrap();
    assert_eq!(images.len(), roots.len());
    for (z, image) in roots.iter().zip(&images) {
        assert_eq!(
            *image,
            z.sub(&integer(1))
                .unwrap()
                .mul(z)
                .unwrap()
                .add(&integer(3))
                .unwrap()
        );
    }
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            Qqbar::roots(&g),
            Err(ExtensionError::Cancelled(_))
        ));
        assert!(matches!(
            roots[0].evaluate_univariate(&g),
            Err(ExtensionError::Cancelled(_))
        ));
    });
}

#[test]
fn one_orbit_of_eighteen_coordinates_collapses_to_three_distinct_values() {
    let f = UniPolynomial::monomial(18, q(1)).sub(&poly(&[2]));
    let roots = Qqbar::roots(&f).unwrap();
    assert_eq!(roots.len(), 18);
    let images =
        Qqbar::evaluate_univariate_many(&UniPolynomial::monomial(6, q(1)), &roots).unwrap();
    let cubic = Qqbar::roots(&poly(&[-2, 0, 0, 1])).unwrap();
    assert_eq!(cubic.len(), 3);
    for value in cubic {
        assert_eq!(images.iter().filter(|z| **z == value).count(), 6);
    }
}
