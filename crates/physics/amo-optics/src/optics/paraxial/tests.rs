use super::*;

#[test]
fn ray_propagation_composes_in_travel_order() {
    let ray = Ray {
        height: 1.into(),
        angle: 2.into(),
    };
    let translation = AbcdMatrix::free_space(3);
    let lens = AbcdMatrix::thin_lens(7).expect("nonzero focal length");
    let system = translation.then(&lens);
    let output = system.propagate_ray(&ray);
    assert_eq!(output, lens.propagate_ray(&translation.propagate_ray(&ray)));
    assert_eq!(
        output,
        Ray {
            height: 7.into(),
            angle: 1.into()
        }
    );
    assert_eq!(system.determinant(), 1.into());
}

#[test]
fn free_space_moves_the_waist_parameter_then_a_lens_focuses_it() {
    let translation = AbcdMatrix::free_space(3);
    let lens = AbcdMatrix::thin_lens(3).expect("nonzero focal length");
    let waist = GaussianQ::new(0, 2).expect("positive Rayleigh range");
    let translated = translation.propagate_q(&waist).expect("unit determinant");
    assert_eq!(
        translated,
        GaussianQ::new(3, 2).expect("positive Rayleigh range")
    );
    let focused = lens.propagate_q(&translated).expect("unit determinant");
    assert_eq!(
        focused.parts(),
        (
            &Expr::integer(-3),
            &Expr::rational(9, 2).expect("positive ratio")
        )
    );
    assert_eq!(translation.then(&lens).propagate_q(&waist), Ok(focused));
}

#[test]
fn propagation_supports_positive_nonunit_determinants() {
    let index_step = AbcdMatrix::new([[1.into(), 0.into()], [0.into(), 2.into()]]);
    let incoming = GaussianQ::new(4, 6).expect("positive Rayleigh range");
    assert_eq!(index_step.propagate_q(&incoming), GaussianQ::new(2, 3));
}

#[test]
fn propagates_symbolic_q_with_positivity_conditions() {
    let z = Expr::symbol("z");
    let z_r = Expr::symbol("z_R");
    let waist = GaussianQ::new(0, &z_r).expect("symbolic Rayleigh range");
    let translated = AbcdMatrix::free_space(&z)
        .propagate_q(&waist)
        .expect("unit determinant");
    let positive_range = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [z_r.clone()]);
    assert_eq!(
        translated.parts().0,
        &z.with_domain_condition(positive_range.clone())
    );
    assert_eq!(
        translated.parts().1,
        &z_r.with_domain_condition(positive_range)
    );

    let scale = Expr::symbol("n_ratio");
    let index_step = AbcdMatrix::new([[1.into(), 0.into()], [0.into(), scale.clone()]]);
    let result = index_step
        .propagate_q(&translated)
        .expect("symbolic determinant");
    let positive_det = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [scale]);
    assert!(result.parts().0.domain_conditions().contains(&positive_det));
    assert!(result.parts().1.domain_conditions().contains(&positive_det));
}

#[test]
fn rejects_nonphysical_gaussian_inputs_and_zero_focal_length() {
    assert_eq!(
        GaussianQ::new(0, 0),
        Err(ParaxialError::NonPositiveImaginaryPart)
    );
    assert_eq!(
        GaussianQ::new(0, -1),
        Err(ParaxialError::NonPositiveImaginaryPart)
    );
    let waist = GaussianQ::new(0, 1).expect("positive Rayleigh range");
    for d in [0, -1] {
        let matrix = AbcdMatrix::new([[1.into(), 0.into()], [0.into(), d.into()]]);
        assert_eq!(
            matrix.propagate_q(&waist),
            Err(ParaxialError::NonPositiveDeterminant)
        );
    }
    assert!(matches!(
        AbcdMatrix::thin_lens(0),
        Err(ParaxialError::Expression(_))
    ));
}
