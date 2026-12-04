use super::*;

#[test]
fn chiral_series_recovers_the_logarithm_and_identity() {
    let log_series = chiral_series(&q(1), 8).unwrap();
    assert_eq!(
        log_series,
        (1..=9).map(|n| q(n).recip()).collect::<Vec<_>>()
    );
    assert_eq!(chiral_series(&q(0), 2).unwrap(), [q(1), q(0), q(0)]);
}

#[test]
fn radial_casimir_matches_both_exact_dolan_osborn_forms() {
    for dimension in [2, 4] {
        for (delta, spin) in [(q(7) / q(2), 0), (q(29) / q(7), 2), (q(4), 2)] {
            let radial = RadialExpansion::from_casimir(dimension, &delta, spin, 10).unwrap();
            let closed = RadialExpansion::from_dolan_osborn(dimension, &delta, spin, 10).unwrap();
            assert_eq!(closed, radial, "d={dimension}, delta={delta}, spin={spin}");
            assert!(closed.verifies_casimir());
        }
    }
}

#[test]
fn exact_casimir_equation_in_three_and_six_dimensions() {
    let scalar_3d = RadialExpansion::from_casimir(3, &q(3), 0, 2).unwrap();
    assert_eq!(
        scalar_3d.homogeneous_level(2).unwrap(),
        &[q(3) / q(8), q(9) / q(20), q(3) / q(8)],
    );
    for dimension in [3, 6] {
        for spin in [0, 1, 3] {
            let delta = q(2 * dimension + 1) / q(2) + q(spin);
            let series = RadialExpansion::from_casimir(dimension, &delta, spin, 9).unwrap();
            assert!(series.verifies_casimir(), "d={dimension}, spin={spin}");
            assert!(
                series
                    .homogeneous_level(1)
                    .unwrap()
                    .iter()
                    .all(Zero::is_zero)
            );
            assert!(
                series
                    .homogeneous_level(2)
                    .unwrap()
                    .iter()
                    .any(|c| !c.is_zero())
            );
        }
        let mut wrong = RadialExpansion::from_casimir(dimension, &q(7), 2, 4).unwrap();
        wrong.levels[2][2] += q(1);
        assert!(!wrong.verifies_casimir());
    }
}

#[test]
fn high_precision_diagonal_agrees_with_radial_series() {
    let prec = BinaryPrecision::new(192).unwrap();
    let z = q(16) / q(25);
    let rho = q(1) / q(4);
    let delta = q(7) / q(2);
    let closed = dolan_osborn_value(4, &delta, 0, (&z, &z), 256, prec).unwrap();
    let radial = RadialExpansion::from_casimir(4, &delta, 0, 46)
        .unwrap()
        .evaluate(&rho, &q(1), prec)
        .unwrap();
    assert!(
        (closed.to_rational() - radial.to_rational()).abs() < Q::new(1.into(), BigInt::one() << 80)
    );
}

#[test]
fn crossing_identity_has_exact_normalization_and_parity() {
    let phi = q(1) / q(2);
    let antisym =
        crossing_derivatives(4, &q(0), 0, &phi, 5, CrossingParity::Antisymmetric).unwrap();
    let sym = crossing_derivatives(4, &q(0), 0, &phi, 5, CrossingParity::Symmetric).unwrap();
    assert_eq!(antisym.entries().len(), 12);
    for (anti, sym) in antisym.entries().iter().zip(sym.entries()) {
        let (m, n) = anti.order();
        assert!(m <= n && m + n <= 5);
        let zero = if (m + n) % 2 == 0 { anti } else { sym };
        assert_eq!(zero.coefficients(), &[q(0), q(0), q(0), q(0)]);
    }
    let prec = BinaryPrecision::new(128).unwrap();
    let values = antisym.evaluate(4, prec).unwrap();
    // For the identity direct minus crossed is sqrt(v) - sqrt(u).
    assert_eq!(values[0].to_rational(), q(0));
    assert_eq!(values[1].to_rational(), q(-1));
}

#[test]
fn fourth_dimensional_crossing_value_uses_the_wronskian_on_the_diagonal() {
    let half = q(1) / q(2);
    let prec = BinaryPrecision::new(128).unwrap();
    let table = crossing_derivatives(4, &q(4), 2, &q(0), 2, CrossingParity::Symmetric).unwrap();
    let value = dolan_osborn_value(4, &q(4), 2, (&half, &half), 120, prec).unwrap();
    let difference =
        table.evaluate(120, prec).unwrap()[0].to_rational() - q(2) * value.to_rational();
    assert!(difference.abs() <= Q::new(1.into(), BigInt::one() << 126));
}

#[test]
fn radial_crossing_derivatives_are_exact_over_the_quadratic_field() {
    let series = RadialExpansion::from_casimir(3, &q(2), 0, 0).unwrap();
    let data = series
        .crossing_derivatives(&(q(1) / q(2)), 3, CrossingParity::Antisymmetric)
        .unwrap();
    assert_eq!(data[1].order(), (0, 1));
    assert_eq!(data[1].coefficients(), [&q(-2), &q(4)]);
    assert_eq!(data[2].coefficients(), [&q(0), &q(0)]);
}

#[test]
fn radial_crossing_derivatives_converge_to_the_independent_closed_form() {
    let delta = q(4);
    let phi = q(1) / q(2);
    let prec = BinaryPrecision::new(192).unwrap();
    let exact = crossing_derivatives(4, &delta, 2, &phi, 3, CrossingParity::Antisymmetric).unwrap();
    let exact = exact.evaluate(192, prec).unwrap();
    let radial = RadialExpansion::from_casimir(4, &delta, 2, 26).unwrap();
    let radial = radial
        .crossing_derivatives(&phi, 3, CrossingParity::Antisymmetric)
        .unwrap();
    let sqrt_two = HighPrecisionReal::from_rational(&q(2), prec)
        .unwrap()
        .sqrt()
        .unwrap()
        .to_rational();
    let rho = q(3) - q(2) * &sqrt_two;
    let scale = (q(4) * rho).pow(4) / q(2);
    let tolerance = Q::new(1.into(), BigInt::one() << 36);
    for (from_closed, from_radial) in exact.iter().zip(radial) {
        let [a, b] = from_radial.coefficients();
        let approximate = &scale * (a + b * &sqrt_two);
        assert!(
            (from_closed.to_rational() - approximate).abs() < tolerance,
            "{:?}",
            from_radial.order()
        );
    }
}
