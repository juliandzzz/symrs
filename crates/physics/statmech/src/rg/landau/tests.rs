use super::*;

#[test]
fn leading_term_selects_ordinary_and_tricritical_exponents() {
    for (point, expected) in [
        (
            MeanFieldPoint::Critical,
            [frac(0, 1), frac(1, 2), frac(1, 1), frac(3, 1)],
        ),
        (
            MeanFieldPoint::Tricritical,
            [frac(1, 2), frac(1, 4), frac(1, 1), frac(5, 1)],
        ),
    ] {
        let ThermalExponents {
            alpha,
            beta,
            gamma,
            delta,
        } = point.exponents();
        assert_eq!([alpha, beta, gamma, delta], expected);
    }
}

#[test]
fn triple_point_matches_stationarity_and_equal_depths() -> Result<(), LandauError> {
    let binodal = LandauPotential::zero_field_coexistence(frac(-4, 1), frac(3, 1))?;
    let f = binodal.potential();
    assert_eq!(*binodal.squared_jump(), frac(1, 1));
    assert_eq!(*f.controls().0, frac(1, 1));
    for a in [frac(-1, 1), frac(0, 1), frac(1, 1)] {
        assert!(f.free_energy(&a).is_zero() && f.equation_of_state(&a).is_zero());
        assert!(f.curvature(&a).is_positive());
    }
    Ok(())
}

#[test]
fn wing_common_tangent_factorization_and_clapeyron_signs() -> Result<(), LandauError> {
    let (a, b, w) = (frac(1, 2), frac(2, 1), frac(3, 2));
    let f = LandauPotential::wing_coexistence(w.clone(), &a, &b)?;
    assert_eq!(f.equation_of_state(&a), *f.controls().1);
    assert_eq!(f.equation_of_state(&b), *f.controls().1);
    for n in -5..5 {
        let x = frac(n, 2);
        let shifted = (&x + &a + &b).pow(2) + &a * &b;
        assert_eq!(
            f.free_energy(&x) - f.free_energy(&a),
            &w * frac(1, 6) * (&x - &a).pow(2) * (&x - &b).pow(2) * shifted
        );
    }
    let heat = f.coexistence_heat(&a, &b, &frac(2, 1), [&frac(1, 1), &Q::zero(), &Q::zero()])?;
    assert_eq!(heat.entropy_jump, frac(-15, 8));
    assert_eq!(heat.field_slope, frac(5, 4));
    assert_eq!(heat.latent_heat, frac(-15, 4));
    Ok(())
}

#[test]
fn local_degenerate_minima_can_be_metastable() -> Result<(), LandauError> {
    let f = LandauPotential::new(frac(5, 2), frac(-7, 2), frac(1, 1), Q::zero())?;
    // The pair ±1 is stationary and degenerate, but consists of maxima.
    assert!(f.equation_of_state(&frac(1, 1)).is_zero());
    assert_eq!(
        f.coexistence_heat(&frac(-1, 1), &frac(1, 1), &frac(1, 1), [&Q::zero(); 3]),
        Err(LandauError::NotCoexisting)
    );
    // ±1 are now strict local minima, but the origin has lower energy.
    let f = LandauPotential::new(frac(4, 5), frac(-9, 5), frac(1, 1), Q::zero())?;
    assert!(f.curvature(&frac(1, 1)).is_positive());
    assert!(f.free_energy(&frac(1, 1)).is_positive());
    assert!(!f.are_coexisting(&frac(-1, 1), &frac(1, 1)));
    Ok(())
}

#[test]
fn spinodal_annihilates_first_two_variations() -> Result<(), LandauError> {
    for x in [frac(0, 1), frac(-2, 3), frac(7, 4)] {
        let f = LandauPotential::spinodal(frac(-2, 1), frac(1, 1), &x)?;
        assert_eq!(f.equation_of_state(&x), *f.controls().1);
        assert!(f.curvature(&x).is_zero());
    }
    assert_eq!(
        LandauPotential::new(frac(1, 1), frac(-1, 1), Q::zero(), Q::zero()),
        Err(LandauError::UnstablePotential)
    );
    let binodal = LandauPotential::zero_field_coexistence(frac(-1, 1), frac(1, 1))?;
    assert_eq!(binodal.squared_jump(), &frac(3, 4));
    assert_eq!(
        binodal.melting_heat(&frac(2, 1), [&frac(1, 1), &Q::zero(), &Q::zero()])?,
        frac(3, 4)
    );
    Ok(())
}
