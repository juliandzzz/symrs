use super::*;
use crate::parse_expr;

#[test]
fn laplace_quartic_correction_and_degenerate_scale() {
    let x = Symbol::new("x");
    let point = Expr::integer(0);
    let one = Expr::integer(1);
    let phase = parse_expr("-x^2-x^4").unwrap();
    let result = laplace_interior(&one, &phase, &x, &point, 2).unwrap();
    assert_eq!(result.leading_power, rat(-1, 2));
    assert_eq!(
        result.coefficients,
        [one.clone(), rational(-3, 4), rational(105, 32)]
    );
    let phase = parse_expr("-x^4").unwrap();
    let result = real_phase(
        &one,
        &phase,
        &x,
        &point,
        RealPhaseModel::LaplaceInterior,
        4,
        1,
    )
    .unwrap();
    assert_eq!(result.leading_power, rat(-1, 4));
    assert_eq!(result.step_power, rat(-1, 2));
    assert_eq!(
        result.coefficients,
        [Expr::mul([rational(1, 2), gamma(rat(1, 4))]), point]
    );
}

#[test]
fn watson_and_opposite_oscillatory_endpoint_signs() {
    let x = Symbol::new("x");
    let one = Expr::integer(1);
    let result = watson(&parse_expr("1+x+x^2").unwrap(), &x, &rat(0, 1), 2).unwrap();
    assert_eq!(result.leading_power, rat(-1, 1));
    assert_eq!(
        result.coefficients,
        [one.clone(), one.clone(), Expr::integer(2)]
    );
    for (side, orientation) in [(EndpointSide::Left, 1), (EndpointSide::Right, -1)] {
        let result =
            stationary_phase_endpoint(&one, &Expr::from(&x), &x, &Expr::integer(0), side, 1)
                .unwrap();
        assert_eq!(
            result.prefactor,
            Expr::mul([Expr::integer(orientation), i()])
        );
        assert!(result.coefficients[1].is_zero());
    }
}

#[test]
fn simple_saddles_validate_stationarity_and_orientation() {
    let x = Symbol::new("x");
    let point = Expr::integer(0);
    let one = Expr::integer(1);
    let phase = parse_expr("x^2+x^4").unwrap();
    let real = stationary_phase(&one, &phase, &x, &point, 1).unwrap();
    assert_eq!(real.coefficients[1], Expr::mul([rational(-3, 4), i()]));
    assert!(stationary_phase(&one, &phase, &x, &one, 0).is_err());
    let saddle = steepest_descent(&one, &phase, &x, &point, &i(), 1).unwrap();
    assert_eq!(saddle.coefficients[1], rational(3, 4));
    assert!(steepest_descent(&one, &phase, &x, &point, &one, 0).is_err());
    assert!(steepest_descent_angle(&phase, &x, &point).is_ok());
}

#[test]
fn airy_division_remains_regular_at_coalescence() {
    let zero = Expr::integer(0);
    let zeta = Expr::symbol("zeta");
    let result = uniform_airy(
        &[zero.clone(), zero.clone(), zero.clone(), Expr::integer(1)],
        &zero,
        &zeta,
        1,
    )
    .unwrap();
    assert_eq!(result.a, [zero.clone(), Expr::integer(-1)]);
    assert_eq!(result.b, [zeta, zero]);
}
