use super::*;

#[test]
fn quarter_waveplate_converts_diagonal_linear_to_circular() {
    let plate = JonesMatrix::waveplate(&0.into(), &half_pi());
    let input = [ComplexExpr::from_real(1), ComplexExpr::from_real(1)];
    let certificate = PurePolarizationCertificate::new(plate.apply(&input));
    let incident = PurePolarizationCertificate::new(input).stokes();
    assert_eq!(
        certificate.field(),
        &[ComplexExpr::from_real(1), ComplexExpr::new(0, 1)]
    );
    assert_eq!(certificate.stokes(), stokes([2, 0, 0, 2]));
    let mueller = plate.to_mueller();
    assert_eq!(
        mueller.entries(),
        &[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]]
            .map(|row| row.map(Expr::integer))
    );
    assert_eq!(mueller.apply(&incident), certificate.stokes());
    assert_eq!(certificate.degree_of_polarization(), Ok(1.into()));
}

#[test]
fn half_waveplate_and_rotator_act_with_the_documented_angle() {
    let quarter_pi = symrs::pi().div(&4.into()).expect("nonzero denominator");
    let horizontal = stokes([1, 1, 0, 0]);
    let rotated = JonesMatrix::rotator(&quarter_pi)
        .to_mueller()
        .apply(&horizontal);
    assert_eq!(rotated, stokes([1, 0, 1, 0]));
    let half_waveplate = JonesMatrix::waveplate(&quarter_pi, &symrs::pi());
    let output = half_waveplate.to_mueller().apply(&horizontal);
    assert_eq!(output, stokes([1, -1, 0, 0]));
    let polarizer = JonesMatrix::linear_polarizer(&quarter_pi).to_mueller();
    assert_eq!(polarizer.apply(&stokes([2, 0, 0, 0])), stokes([1, 0, 1, 0]));
}

#[test]
fn propagation_order_and_extinction_use_jones_fields() {
    let polarizer = JonesMatrix::linear_polarizer(&0.into());
    let rotator = JonesMatrix::rotator(&half_pi());
    let horizontal = [ComplexExpr::from_real(1), ComplexExpr::from_real(0)];
    let reverse = polarizer.then(&rotator).apply(&horizontal);
    assert_eq!(
        reverse,
        [ComplexExpr::from_real(0), ComplexExpr::from_real(1)]
    );
    let extinguished =
        PurePolarizationCertificate::new(rotator.then(&polarizer).apply(&horizontal));
    assert_eq!(extinguished.stokes(), stokes([0, 0, 0, 0]));
    assert_eq!(
        extinguished.degree_of_polarization(),
        Err(PolarizationError::ZeroIntensity)
    );
}

#[test]
fn conversion_matches_symbolic_action_for_arbitrary_complex_jones_entries() {
    let matrix = JonesMatrix::new([
        [symbolic("a"), symbolic("b")],
        [symbolic("c"), symbolic("d")],
    ]);
    let input = PurePolarizationCertificate::new([symbolic("x"), symbolic("y")]);
    let output = PurePolarizationCertificate::new(matrix.apply(input.field()));
    let propagated = matrix.to_mueller().apply(&input.stokes());
    assert_eq!(output.verify_stokes(&propagated), Ok(true));
    assert_eq!(output.verify_stokes(&stokes([1, 0, 0, 0])), Ok(false));
}

#[test]
fn purity_is_an_exact_polynomial_identity_with_nonzero_intensity_required() {
    let certificate = PurePolarizationCertificate::new([symbolic("x"), symbolic("y")]);
    let pure = certificate.stokes();
    let [i, q, u, v] = pure.components();
    let residual = i * i - q * q - u * u - v * v;
    assert_eq!(expand(&residual), Ok(0.into()));
    let degree = certificate
        .degree_of_polarization()
        .expect("symbolic intensity");
    assert_eq!(
        degree,
        Expr::integer(1).with_domain_condition(DomainCondition::NonZero(i.clone()))
    );
}

fn stokes(components: [i64; 4]) -> StokesVector {
    StokesVector::new(components.map(Expr::integer))
}

fn half_pi() -> Expr {
    symrs::pi().div(&2.into()).expect("nonzero denominator")
}

fn symbolic(name: &str) -> ComplexExpr {
    ComplexExpr::new(
        Expr::symbol(format!("{name}_r")),
        Expr::symbol(format!("{name}_i")),
    )
}
