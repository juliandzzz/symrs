use symrs::{DomainCondition, Expr, PredicateDecision, Symbol, SymbolicExprMatrix, exact_equal};
use symrs_sde::{SdeConvention, SdeSystem};

use super::{ResponseError, check_equilibrium_fdt, msrjd_integrand};

#[test]
fn scalar_ou_action_uses_standard_brownian_normalization() {
    let x = Expr::symbol("x");
    let v = Expr::symbol("v");
    let p = Expr::symbol("p");
    let system = SdeSystem::scalar(
        Symbol::new("x"),
        Symbol::new("t"),
        SdeConvention::Ito,
        times(-6, x.clone()),
        Expr::integer(3),
    )
    .unwrap();
    let action =
        msrjd_integrand(&system, std::slice::from_ref(&v), std::slice::from_ref(&p)).unwrap();
    let expected = Expr::add([
        Expr::mul([p.clone(), Expr::add([v, times(6, x)])]),
        Expr::mul([Expr::rational(-9, 2).unwrap(), square(p)]),
    ]);
    assert_eq!(exact_equal(&action, &expected), PredicateDecision::True);
}

#[test]
fn rank_one_two_state_noise_retains_both_cross_terms() {
    let [p, q, v, w] = ["p", "q", "v", "w"].map(Expr::symbol);
    let noise = SymbolicExprMatrix::from_rows(vec![vec![Expr::integer(1)], vec![Expr::integer(2)]])
        .unwrap();
    let system = SdeSystem::new(
        vec![Symbol::new("x"), Symbol::new("y")],
        Symbol::new("t"),
        SdeConvention::Ito,
        vec![Expr::integer(0), Expr::integer(0)],
        noise,
    )
    .unwrap();
    let action =
        msrjd_integrand(&system, &[v.clone(), w.clone()], &[p.clone(), q.clone()]).unwrap();
    let expected = Expr::add([
        Expr::mul([p.clone(), v]),
        Expr::mul([q.clone(), w]),
        Expr::mul([Expr::integer(-2), p.clone(), q.clone()]),
        Expr::mul([Expr::rational(-1, 2).unwrap(), square(p)]),
        times(-2, square(q)),
    ]);
    assert_eq!(exact_equal(&action, &expected), PredicateDecision::True);
}

#[test]
fn multiplicative_stratonovich_noise_shifts_the_prepoint_drift() {
    let [x, v, p] = ["x", "v", "p"].map(Expr::symbol);
    let system = SdeSystem::scalar(
        Symbol::new("x"),
        Symbol::new("t"),
        SdeConvention::Stratonovich,
        times(-1, x.clone()),
        times(2, x.clone()),
    )
    .unwrap();
    let action =
        msrjd_integrand(&system, std::slice::from_ref(&v), std::slice::from_ref(&p)).unwrap();
    let expected = Expr::add([
        Expr::mul([p.clone(), Expr::add([v, times(-1, x.clone())])]),
        Expr::mul([Expr::integer(-2), square(x), square(p)]),
    ]);
    assert_eq!(exact_equal(&action, &expected), PredicateDecision::True);
}

#[test]
fn deterministic_action_accepts_evaluated_fields_and_checks_shape() {
    let system = SdeSystem::new(
        vec![Symbol::new("x")],
        Symbol::new("t"),
        SdeConvention::Ito,
        vec![Expr::integer(1)],
        SymbolicExprMatrix::zeros(1, 0).unwrap(),
    )
    .unwrap();
    let value = [Expr::integer(2)];
    assert_eq!(msrjd_integrand(&system, &value, &value).unwrap(), value[0]);
    assert_eq!(
        msrjd_integrand(&system, &[], &value),
        Err(ResponseError::FieldShape {
            velocities: 0,
            fields: 1
        }),
    );
    assert!(matches!(
        msrjd_integrand(&system, &[], &[]),
        Err(ResponseError::Sde(_)),
    ));
}

#[test]
fn covariance_domain_survives_even_when_the_noise_term_vanishes() {
    let guard = DomainCondition::NonZero(Expr::symbol("x"));
    let system = SdeSystem::scalar(
        Symbol::new("x"),
        Symbol::new("t"),
        SdeConvention::Ito,
        Expr::integer(0),
        Expr::integer(0).with_domain_condition(guard.clone()),
    )
    .unwrap();
    let action = msrjd_integrand(&system, &[Expr::integer(0)], &[Expr::integer(0)]).unwrap();
    assert_eq!(action, Expr::integer(0).with_domain_condition(guard));
}

#[test]
fn equilibrium_fdt_checks_the_ou_response_to_a_conjugate_field() {
    let lag = Symbol::new("tau");
    let decay = Expr::apply("exp", [times(-6, Expr::symbol("tau"))]);
    // Mobility 3, stiffness 2, k_B T = 3/2: relaxation rate 6 and variance 3/4.
    let correlation = Expr::mul([Expr::rational(3, 4).unwrap(), decay.clone()]);
    let response = times(3, decay);
    let thermal_energy = Expr::rational(3, 2).unwrap();
    let check = check_equilibrium_fdt(&lag, &thermal_energy, &response, &correlation).unwrap();
    assert_eq!(check.decision(), PredicateDecision::True);
    assert!(check.residual().is_zero());

    let wrong_sign = times(-1, response);
    let check = check_equilibrium_fdt(&lag, &thermal_energy, &wrong_sign, &correlation).unwrap();
    assert_eq!(check.decision(), PredicateDecision::False);
}

#[test]
fn fdt_is_conditional_on_positive_lag_energy_and_input_domain() {
    let lag = Symbol::new("tau");
    let lag_expr = Expr::symbol("tau");
    let thermal_energy = Expr::symbol("kT");
    let input_guard = DomainCondition::NonZero(Expr::add([lag_expr.clone(), Expr::integer(-3)]));
    let correlation = Expr::mul([thermal_energy.clone(), times(-1, lag_expr.clone())])
        .with_domain_condition(input_guard.clone());
    let check =
        check_equilibrium_fdt(&lag, &thermal_energy, &Expr::integer(1), &correlation).unwrap();
    let positive =
        |value| DomainCondition::predicate(symrs::REAL_POSITIVE_DOMAIN_PREDICATE, [value]);
    assert_eq!(check.decision(), PredicateDecision::True);
    assert_eq!(
        check.residual(),
        &Expr::integer(0).with_conditions([
            input_guard,
            positive(lag_expr),
            positive(thermal_energy)
        ]),
    );
}

#[test]
fn fdt_does_not_decide_an_unknown_response_amplitude() {
    let check = check_equilibrium_fdt(
        &Symbol::new("tau"),
        &Expr::integer(1),
        &Expr::symbol("amplitude"),
        &times(-1, Expr::symbol("tau")),
    )
    .unwrap();
    assert_eq!(check.decision(), PredicateDecision::Unknown);
    assert!(!check.residual().is_zero());
}

#[test]
fn fdt_rejects_nonphysical_energy_and_unsupported_differentiation() {
    let lag = Symbol::new("tau");
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    for energy in [Expr::integer(-1), zero.clone()] {
        assert_eq!(
            check_equilibrium_fdt(&lag, &energy, &zero, &zero),
            Err(ResponseError::NonPositiveThermalEnergy),
        );
    }
    let lag_expr = Expr::symbol("tau");
    assert_eq!(
        check_equilibrium_fdt(&lag, &lag_expr, &zero, &zero),
        Err(ResponseError::LagDependentThermalEnergy),
    );
    let opaque = Expr::apply("Opaque", [lag_expr]);
    assert!(matches!(
        check_equilibrium_fdt(&lag, &one, &zero, &opaque),
        Err(ResponseError::Differentiation(_)),
    ));
}

fn times(coefficient: i32, value: Expr) -> Expr {
    Expr::mul([Expr::integer(coefficient), value])
}

fn square(value: Expr) -> Expr {
    Expr::pow(value, 2).unwrap()
}
