use symrs::math::{Assumptions, PiecewiseEvaluation};
use symrs::{RationalFunction, differentiate};

use super::*;

use crate::SdeConvention;
#[test]
fn rectangular_stratonovich_variation_uses_ito_jacobians_and_driver_order() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let noise = matrix(vec![
        vec![x.clone(), int(0), int(2)],
        vec![y.clone(), x.clone(), int(0)],
    ]);
    let system = SdeSystem::new(
        vec![Symbol::new("x"), Symbol::new("y")],
        Symbol::new("t"),
        SdeConvention::Stratonovich,
        vec![Expr::mul([x.clone(), y.clone()]), int(0)],
        noise.clone(),
    )
    .unwrap();
    let variation = malliavin_variation(&system).unwrap();
    assert_eq!(variation.jump(), &noise);
    assert_eq!(
        variation.drift_jacobian(),
        &matrix(vec![
            vec![Expr::add([y, frac(1, 2)]), x],
            vec![int(0), frac(1, 2)],
        ])
    );
    assert_eq!(
        variation.diffusion_jacobians(),
        &[
            SymbolicExprMatrix::identity(2).unwrap(),
            matrix(vec![vec![int(0), int(0)], vec![int(1), int(0)]]),
            SymbolicExprMatrix::zeros(2, 2).unwrap(),
        ]
    );
}

#[test]
fn deterministic_variation_has_no_brownian_columns() {
    let system = SdeSystem::new(
        vec![Symbol::new("x")],
        Symbol::new("t"),
        SdeConvention::Ito,
        vec![Expr::symbol("x")],
        SymbolicExprMatrix::zeros(1, 0).unwrap(),
    )
    .unwrap();
    let variation = malliavin_variation(&system).unwrap();
    assert_eq!(variation.jump().shape(), (1, 0));
    assert!(variation.diffusion_jacobians().is_empty());
    assert_eq!(
        bel_delta_weight(
            &system,
            &SymbolicExprMatrix::identity(1).unwrap(),
            &[int(1)],
            &int(1),
        ),
        Err(MalliavinError::DegenerateDiffusion),
    );
}

#[test]
fn ou_derivative_has_exponential_decay_and_exact_time_cutoff() {
    let k = Expr::symbol("kappa");
    let sigma = Expr::symbol("sigma");
    let drift = Expr::mul([
        k.clone(),
        Expr::add([
            Expr::symbol("mean"),
            Expr::mul([int(-1), Expr::symbol("x")]),
        ]),
    ]);
    let variation = malliavin_variation(&scalar(drift, sigma.clone())).unwrap();
    let ds = |elapsed: &Expr| {
        variation
            .scalar_affine_derivative(elapsed, &Expr::symbol("dw"), &int(3), &int(4))
            .unwrap()
            .unwrap()
    };
    let elapsed = Expr::symbol("dt");
    assert_eq!(
        ds(&elapsed).branches()[0].value,
        Expr::mul([
            sigma.clone(),
            Expr::apply("exp", [Expr::mul([int(-1), k, elapsed])])
        ]),
    );
    assert_eq!(selected(&ds(&int(0))), sigma);
    assert_eq!(selected(&ds(&int(-1))), int(0));
}

#[test]
fn gbm_derivative_has_ito_exponential_times_the_current_noise_jump() {
    let x = Expr::symbol("x");
    let r = Expr::symbol("mu");
    let sigma = Expr::symbol("sigma");
    let elapsed = Expr::symbol("dt");
    let dw = Expr::symbol("dw");
    let xs = Expr::symbol("x_s");
    let model = scalar(
        Expr::mul([r.clone(), x.clone()]),
        Expr::mul([sigma.clone(), x]),
    );
    let derivative = malliavin_variation(&model)
        .unwrap()
        .scalar_affine_derivative(&elapsed, &dw, &xs, &Expr::symbol("s"))
        .unwrap()
        .unwrap();
    let expected_exponent = Expr::add([
        Expr::mul([
            Expr::add([r, Expr::mul([frac(-1, 2), pow(sigma.clone(), 2)])]),
            elapsed,
        ]),
        Expr::mul([sigma.clone(), dw]),
    ]);
    assert_eq!(
        derivative.branches()[0].value,
        Expr::mul([
            sigma.clone(),
            xs.clone(),
            Expr::apply("exp", [expected_exponent])
        ]),
    );
    assert_eq!(derivative.branches()[1].value, Expr::mul([sigma, xs]));
    assert_eq!(derivative.default(), Some(&int(0)));
}

#[test]
fn closed_form_substitutes_noise_time_without_changing_terminal_time() {
    let current_time = Expr::symbol("t");
    let noise_time = Expr::symbol("s");
    let diffusion = Expr::add([Expr::symbol("x"), current_time.clone()]);
    let elapsed = Expr::add([current_time, Expr::mul([int(-1), noise_time.clone()])]);
    let solution = malliavin_variation(&scalar(int(0), diffusion))
        .unwrap()
        .scalar_affine_derivative(&elapsed, &Expr::symbol("dw"), &int(3), &noise_time)
        .unwrap()
        .unwrap();
    assert_eq!(
        solution.branches()[0].condition,
        Predicate::positive(elapsed)
    );
    assert_eq!(
        solution.branches()[1].value,
        Expr::add([int(3), noise_time])
    );
}

#[test]
fn closed_form_does_not_promote_state_time_or_path_domain_to_constants() {
    let x = Expr::symbol("x");
    let state_guard = DomainCondition::NonZero(x.clone());
    for drift in [
        pow(x.clone(), 2),
        Expr::mul([Expr::symbol("t"), x.clone()]),
        x.with_domain_condition(state_guard),
    ] {
        let variation = malliavin_variation(&scalar(drift, int(1))).unwrap();
        assert_eq!(
            variation
                .scalar_affine_derivative(&int(1), &int(1), &int(1), &int(1))
                .unwrap(),
            None,
        );
    }
}

#[test]
fn guarded_implicit_zero_noise_preserves_the_variation_domain() {
    let condition = DomainCondition::NonZero(Expr::symbol("p"));
    let model = scalar(int(0), int(0).with_domain_condition(condition.clone()));
    let variation = malliavin_variation(&model).unwrap();
    assert_eq!(
        variation.jump().domain_conditions(),
        std::slice::from_ref(&condition)
    );
    assert_eq!(
        variation.diffusion_jacobians()[0].domain_conditions(),
        &[condition]
    );
}

#[test]
fn bel_delta_uses_a_right_inverse_for_rectangular_noise() {
    let system = SdeSystem::new(
        vec![Symbol::new("x"), Symbol::new("y")],
        Symbol::new("t"),
        SdeConvention::Ito,
        vec![Expr::symbol("y"), int(0)],
        matrix(vec![
            vec![int(2), int(0), int(2)],
            vec![int(0), int(2), int(0)],
        ]),
    )
    .unwrap();
    let jacobian_at_one = matrix(vec![vec![int(1), int(1)], vec![int(0), int(1)]]);
    let weight = bel_delta_weight(&system, &jacobian_at_one, &[int(3), int(-1)], &int(2)).unwrap();
    assert_eq!(
        weight.integrand(),
        &matrix(vec![vec![frac(1, 4)], vec![frac(-1, 4)], vec![frac(1, 4)]])
    );
}

#[test]
fn bel_delta_rejects_bad_rank_shape_time_and_path_dependent_direction() {
    let id = SymbolicExprMatrix::identity(1).unwrap();
    let zero_noise = scalar(int(0), int(0));
    assert_eq!(
        bel_delta_weight(&zero_noise, &id, &[int(1)], &int(1)),
        Err(MalliavinError::DegenerateDiffusion),
    );
    let one_noise = scalar(int(0), int(1));
    assert_eq!(
        bel_delta_weight(&one_noise, &id, &[], &int(1)),
        Err(MalliavinError::DeltaShape { states: 1 })
    );
    assert_eq!(
        bel_delta_weight(&one_noise, &id, &[int(1)], &int(0)),
        Err(MalliavinError::NonPositiveHorizon)
    );
    assert_eq!(
        bel_delta_weight(&one_noise, &id, &[Expr::symbol("x")], &int(1)),
        Err(MalliavinError::NonConstantDeltaInput),
    );
}

#[test]
fn bel_delta_retains_non_degeneracy_and_positive_horizon_even_for_zero_direction() {
    let sigma = Expr::symbol("sigma");
    let horizon = Expr::symbol("T");
    let system = scalar(int(0), sigma.clone());
    let identity = SymbolicExprMatrix::identity(1).unwrap();
    let result = bel_delta_weight(&system, &identity, &[int(0)], &horizon).unwrap();
    let conditions = result.integrand().domain_conditions();
    assert!(conditions.iter().any(|condition| matches!(condition, DomainCondition::NonZero(value) if value.contains_symbol(&Symbol::new("sigma")))));
    assert!(conditions.contains(&DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [horizon]
    )));
    assert_eq!(result.integrand().entry(0, 0).unwrap(), int(0));
}

#[test]
fn gbm_vega_matches_the_lognormal_score_at_fixed_terminal_value() {
    let sigma = Expr::symbol("sigma");
    let horizon = Expr::symbol("T");
    let w = Expr::symbol("w");
    let log_return = Expr::symbol("log_return");
    let mean = Expr::mul([
        Expr::add([
            Expr::symbol("mu"),
            Expr::mul([frac(-1, 2), pow(sigma.clone(), 2)]),
        ]),
        horizon.clone(),
    ]);
    let residual = Expr::add([log_return.clone(), Expr::mul([int(-1), mean.clone()])]);
    let log_density_at_fixed_value = Expr::mul([
        int(-1),
        Expr::add([
            Expr::apply("log", [sigma.clone()]),
            Expr::mul([
                frac(1, 2),
                pow(residual, 2),
                pow(sigma.clone(), -2),
                pow(horizon.clone(), -1),
            ]),
        ]),
    ]);
    let score = differentiate(&log_density_at_fixed_value, &Symbol::new("sigma")).unwrap();
    let at_path = substitute(
        &score,
        &[(
            log_return,
            Expr::add([mean, Expr::mul([sigma.clone(), w.clone()])]),
        )]
        .into_iter()
        .collect(),
    )
    .unwrap();
    let actual = gbm_vega_weight(&sigma, &horizon, &w).unwrap();
    assert_eq!(
        RationalFunction::from_expr_algebraic(&actual).unwrap(),
        RationalFunction::from_expr_algebraic(&at_path).unwrap()
    );
    assert!(
        actual
            .domain_conditions()
            .contains(&DomainCondition::NonZero(sigma))
    );
    assert!(
        actual
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [horizon]
            ))
    );
}

#[test]
fn vega_rejects_invalid_inputs_and_keeps_the_skorohod_correction() {
    assert_eq!(
        gbm_vega_weight(&int(0), &int(1), &int(0)),
        Err(MalliavinError::ZeroVolatility)
    );
    assert_eq!(
        gbm_vega_weight(&int(1), &int(-1), &int(0)),
        Err(MalliavinError::NonPositiveHorizon)
    );
    assert_eq!(
        gbm_vega_weight(&frac(1, 2), &int(4), &int(0)).unwrap(),
        int(-2)
    );
}

fn selected(solution: &Piecewise) -> Expr {
    let PiecewiseEvaluation::Selected { value, .. } = solution.evaluate(&Assumptions::new()) else {
        panic!("expected a decided time branch");
    };
    value
}

fn scalar(drift: Expr, diffusion: Expr) -> SdeSystem {
    SdeSystem::scalar(
        Symbol::new("x"),
        Symbol::new("t"),
        SdeConvention::Ito,
        drift,
        diffusion,
    )
    .unwrap()
}

fn matrix(rows: Vec<Vec<Expr>>) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(rows).unwrap()
}

fn int(value: i64) -> Expr {
    Expr::integer(value)
}

fn frac(num: i64, den: i64) -> Expr {
    Expr::rational(num, den).unwrap()
}

fn pow(base: Expr, exponent: i64) -> Expr {
    Expr::pow(base, exponent).unwrap()
}
