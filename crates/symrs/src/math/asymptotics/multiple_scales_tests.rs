use super::*;
use symrs_core::expand;

fn oscillator(nonlinearity: Expr) -> WeakOscillator {
    WeakOscillator::new("x".into(), "dx".into(), Expr::integer(1), nonlinearity).unwrap()
}

#[test]
fn duffing_frequency_holds_initial_displacement_fixed() {
    let model = oscillator(Expr::symbol("x").pow_i64(3).unwrap());
    let phase = Symbol::new("theta");
    let result = lindstedt_poincare(&model, &phase, &Expr::integer(1), 2).unwrap();
    assert_eq!(
        result.frequency_coefficients,
        [Expr::integer(1), rational(3, 8), rational(-21, 256)]
    );
    let first = &result.profile_coefficients[1];
    assert_eq!(
        first,
        &(rational(1, 32) * Expr::apply("cos", [3 * Expr::from(&phase)])
            - rational(1, 32) * Expr::apply("cos", [Expr::from(&phase)]))
    );
}

#[test]
fn van_der_pol_selects_and_corrects_the_periodic_amplitude() {
    let model = oscillator((Expr::symbol("x").pow_i64(2).unwrap() - 1) * Expr::symbol("dx"));
    let phase = Symbol::new("theta");
    let a = Expr::symbol("A");
    let slow = multiple_scales(&model, &phase, &a).unwrap();
    assert!(
        normalize(
            &expand(
                &(slow.amplitude_rate - &a * rational(1, 2)
                    + a.pow_i64(3).unwrap() * rational(1, 8))
            )
            .unwrap()
        )
        .is_zero()
    );
    assert!(slow.phase_rate.is_zero());
    let result = lindstedt_poincare(&model, &phase, &Expr::integer(2), 2).unwrap();
    assert_eq!(
        result.frequency_coefficients,
        [Expr::integer(1), Expr::integer(0), rational(-1, 16)]
    );
    assert_eq!(
        at(&result.profile_coefficients[2], &phase, &Expr::integer(0)).unwrap(),
        rational(1, 96)
    );
}

#[test]
fn damping_has_slow_decay_and_no_periodic_nonzero_amplitude() {
    let model = oscillator(2 * Expr::symbol("dx"));
    let phase = Symbol::new("theta");
    let slow = multiple_scales(&model, &phase, &Expr::integer(3)).unwrap();
    assert_eq!(slow.amplitude_rate, Expr::integer(-3));
    assert!(slow.phase_rate.is_zero());
    assert!(slow.profile_correction.is_zero());
    assert!(matches!(
        lindstedt_poincare(&model, &phase, &Expr::integer(3), 1),
        Err(AsymptoticsError::Degenerate(_))
    ));
}

#[test]
fn averaging_projects_products_of_integer_harmonics() {
    let phase = Symbol::new("theta");
    let theta = Expr::from(&phase);
    let s = Expr::apply("sin", [2 * &theta]);
    let c = Expr::apply("cos", [3 * &theta]);
    assert_eq!(
        periodic_average(&(s.pow_i64(2).unwrap() * c.pow_i64(2).unwrap()), &phase).unwrap(),
        rational(1, 4)
    );
    assert!(matches!(
        periodic_average(&theta, &phase),
        Err(AsymptoticsError::Unsupported(_))
    ));
}
