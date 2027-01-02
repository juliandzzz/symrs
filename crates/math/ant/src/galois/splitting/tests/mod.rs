use super::*;

#[test]
fn splitting_preserves_cancellation() {
    let error = symrs_core::with_timeout(std::time::Duration::ZERO, || {
        splitting_field(&polynomial(&[-2, 0, 0, 1])).unwrap_err()
    });
    assert_eq!(error, AntError::Cancelled(symrs_core::Cancelled::timeout()));
}

#[test]
fn splits_an_irreducible_cubic_and_enumerates_its_full_s3_action() {
    let input = polynomial(&[-2, 0, 0, 1]);
    let splitting = splitting_field(&input).unwrap();
    assert_eq!(splitting.field().degree(), 6);
    verify_factorization(&input, &splitting);
    assert_eq!(
        splitting.automorphism_permutations().unwrap(),
        [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0]
        ],
    );
}

#[test]
fn constructs_a_degree_eight_splitting_field() {
    let input = polynomial(&[-2, 0, 0, 0, 1]);
    let splitting = splitting_field(&input).unwrap();
    assert_eq!(splitting.field().degree(), 8);
    verify_factorization(&input, &splitting);
    let action = splitting.automorphism_permutations().unwrap();
    assert_eq!(action.len(), 8);
    for permutation in action {
        let mut indices = permutation;
        indices.sort_unstable();
        assert_eq!(indices, [0, 1, 2, 3]);
    }
}

#[test]
fn preserves_multiplicities_and_rational_roots_across_adjunctions() {
    let quadratic = polynomial(&[-2, 0, 1]);
    let input = (&quadratic * &quadratic * polynomial(&[-3, 0, 1]) * polynomial(&[1, 1]))
        .scale(&BigRational::new(1.into(), 2.into()));
    let splitting = splitting_field(&input).unwrap();
    assert_eq!(splitting.field().degree(), 4);
    assert_eq!(splitting.roots().len(), 5);
    assert!(
        splitting.roots().iter().any(|(root, multiplicity)| {
            root.as_rational() == Some(q(-1)) && *multiplicity == 1
        })
    );
    assert_eq!(splitting.roots().iter().filter(|(_, m)| *m == 2).count(), 2);
    verify_factorization(&input, &splitting);
}

#[test]
fn retries_a_nonseparating_primitive_scale() {
    let field = AlgebraicExtension::new(
        polynomial(&[-2, 0, 1]).coefficients().iter().cloned(),
        Expr::symbol("a"),
    )
    .unwrap();
    // The roots are -alpha +/- sqrt(3), so theta = alpha + beta is not primitive.
    let factor = ExtPoly::new(
        &field,
        vec![
            field.from_rational(q(-1)),
            field.generator().add(&field.generator()).unwrap(),
            field.one(),
        ],
    )
    .unwrap();
    let limits = SplittingLimits::default();
    assert!(matches!(
        adjoin(&factor, limits.with_max_primitive_scales(1)),
        Err(AntError::ResourceLimit("exact splitting-field algebra")),
    ));
    let adjunction = adjoin(&factor, limits.with_max_primitive_scales(2)).unwrap();
    assert_eq!(adjunction.scale(), &q(2));
    assert_eq!(adjunction.field().degree(), 4);
    let lifted = adjunction.lift_polynomial(&factor).unwrap();
    assert!(lifted.evaluate(adjunction.new_root()).unwrap().is_zero());
}

#[test]
fn certifies_constant_and_rational_cases() {
    let constant = splitting_field(&polynomial(&[7])).unwrap();
    assert_eq!(constant.field().degree(), 1);
    assert!(constant.roots().is_empty());
    assert_eq!(
        constant.automorphism_permutations().unwrap(),
        [Vec::<usize>::new()]
    );
    let input = polynomial(&[-6, 1, 1]);
    let rational = splitting_field(&input).unwrap();
    assert_eq!(rational.field().degree(), 1);
    verify_factorization(&input, &rational);
    assert_eq!(rational.automorphism_permutations().unwrap(), [[0, 1]]);
}

#[test]
fn rejects_zero_and_applies_input_and_field_limits() {
    assert!(matches!(
        splitting_field(&UniPolynomial::zero()),
        Err(AntError::InvalidInput(_))
    ));
    let input = polynomial(&[-2, 0, 0, 1]);
    let limits = SplittingLimits::default();
    for limited in [
        limits.with_max_field_degree(5),
        limits.with_max_polynomial_degree(2),
        limits.with_max_coefficient_bits(1),
        limits.with_max_primitive_scales(0),
    ] {
        assert!(matches!(
            splitting_field_with_limits(&input, limited),
            Err(AntError::ResourceLimit(_))
        ));
    }
}

#[test]
fn validates_and_normalizes_raw_rational_coefficients() {
    let invalid =
        UniPolynomial::from_coefficients([BigRational::new_raw(1.into(), 0.into()), q(1)]);
    assert!(matches!(
        splitting_field(&invalid),
        Err(AntError::InvalidInput(_))
    ));
    let input = UniPolynomial::from_coefficients([
        BigRational::new_raw(2.into(), (-2).into()),
        BigRational::new_raw(3.into(), 3.into()),
    ]);
    let field = splitting_field(&input).unwrap();
    assert_eq!(field.roots()[0].0.as_rational(), Some(q(1)));
}

#[test]
fn splits_frobenius_quintic() {
    for input in [
        polynomial(&[5, 5, 50, 10, 25, 1]),
        polynomial(&[5, 10, 200, 80, 400, 32]),
    ] {
        let splitting = splitting_field(&input).unwrap();
        assert_eq!(splitting.field().degree(), 20);
        verify_factorization(&input, &splitting);
        let action = splitting.automorphisms().unwrap();
        assert_eq!(action.len(), 20);
        assert_eq!(action[0].image, splitting.field.generator());
    }
}

#[test]
fn frobenius_splitting_scales_and_respects_limits() {
    for scale in [1i64, 3, 17] {
        let input = polynomial(&[-2, 0, 0, 0, 0, scale.pow(5)]);
        let limits = SplittingLimits::default()
            .with_max_field_degree(20)
            .with_max_primitive_scales(2);
        let splitting = splitting_field_with_limits(&input, limits).unwrap();
        assert_eq!(splitting.field().degree(), 20);
        verify_factorization(&input, &splitting);
        let permutations = splitting.automorphism_permutations().unwrap();
        assert_eq!(permutations.len(), 20);
        assert!(permutations.windows(2).all(|pair| pair[0] < pair[1]));
        for mut images in permutations {
            images.sort_unstable();
            assert_eq!(images, [0, 1, 2, 3, 4]);
        }
    }
    let input = polynomial(&[-2, 0, 0, 0, 0, 1]);
    let limits = SplittingLimits::default();
    for restricted in [
        limits.with_max_primitive_scales(1),
        limits.with_max_field_degree(19),
        limits.with_max_coefficient_bits(4),
    ] {
        assert!(matches!(
            splitting_field_with_limits(&input, restricted),
            Err(AntError::ResourceLimit(_))
        ));
    }
}

#[test]
fn affine_permutations_agree_with_substitution_at_generator_images() {
    let splitting = splitting_field(&polynomial(&[-2, 0, 0, 0, 0, 1])).unwrap();
    let coordinates: Vec<_> = splitting
        .roots()
        .iter()
        .map(|(root, _)| lift_coordinates(root, splitting.field()))
        .collect();
    let action = splitting.automorphisms().unwrap();
    // Multiplication by two and translation by one generate the affine group.
    for permutation in [[0, 2, 4, 1, 3], [1, 2, 3, 4, 0]] {
        let automorphism = action
            .iter()
            .find(|a| a.permutation == permutation)
            .unwrap();
        assert_eq!(
            splitting
                .root_permutation(&automorphism.image, &coordinates)
                .unwrap(),
            permutation
        );
    }
}

fn verify_factorization(input: &UniPolynomial, splitting: &SplittingField) {
    let field = splitting.field();
    let original = ExtPoly::from_rationals(field, input.coefficients().iter().cloned());
    let leading = original.leading_coefficient().unwrap().clone();
    let mut product = ExtPoly::constant(leading);
    for (i, (root, multiplicity)) in splitting.roots().iter().enumerate() {
        assert!(*multiplicity > 0);
        assert!(
            splitting.roots()[..i]
                .iter()
                .all(|(earlier, _)| earlier != root)
        );
        let linear = ExtPoly::new(field, vec![root.neg(), field.one()]).unwrap();
        product = product.mul(&linear.pow(*multiplicity).unwrap()).unwrap();
    }
    assert_eq!(product, original);
}

fn polynomial(coefficients: &[i64]) -> UniPolynomial {
    UniPolynomial::from_coefficients(coefficients.iter().copied().map(q))
}

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}
