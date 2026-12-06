use num_rational::BigRational;
use symrs::{
    AlgebraicRewrite, DomainCondition, ExactConstant, Expr, ExprView,
    REAL_POSITIVE_DOMAIN_PREDICATE, RationalFunction, RewriteRule, Symbol, SymbolicExprMatrix,
};

use super::*;

#[test]
fn diffusion_calculus_is_available_on_the_model() {
    let x = Expr::symbol("x");
    let model = scalar("x", Expr::integer(0), Expr::integer(1));
    let observable = square(x);
    assert_eq!(
        model.ito_lemma(&observable).unwrap().drift(),
        &Expr::integer(1)
    );
    assert_eq!(
        model.infinitesimal_generator(&observable).unwrap(),
        Expr::integer(1)
    );
    let equation = |pde: SdePde| pde.symbolic_equation("u").unwrap();
    assert_eq!(
        equation(model.fokker_planck().unwrap()),
        equation(fokker_planck(&model).unwrap())
    );
    assert_eq!(
        equation(model.backward_equation().unwrap()),
        equation(model.feynman_kac(&Expr::integer(0)).unwrap()),
    );
}

#[test]
fn ito_on_an_unknown_field_reuses_the_backward_equation_jets() {
    let x = Expr::symbol("x");
    let t = Expr::symbol("t");
    let model = scalar("x", Expr::integer(0), Expr::integer(1));
    let field = Expr::apply("f", [x.clone(), t.clone()]);
    let result = model.ito_lemma(&field).unwrap();
    let (backward, _) = model
        .backward_equation()
        .unwrap()
        .symbolic_equation("f")
        .unwrap();
    assert_eq!(result.drift(), &backward);
    let dt = Expr::apply("symrs::systems::sde::partial", [field.clone(), t]);
    let dxx = Expr::apply(
        "symrs::systems::sde::partial",
        [field.clone(), x.clone(), x.clone()],
    );
    assert_eq!(result.drift(), &Expr::add([dt, mul([frac(1, 2), dxx])]));
    assert_eq!(
        result.brownian_coefficients(),
        &[Expr::apply("symrs::systems::sde::partial", [field, x])],
    );
}

#[test]
fn cir_moments_close_for_the_named_square_root_on_its_real_domain() {
    let x = Expr::symbol("x");
    let model = scalar(
        "x",
        Expr::add([Expr::integer(1), mul([Expr::integer(-1), x.clone()])]),
        Expr::apply("sqrt", [x.clone()]),
    );
    let moments = model.moment_odes(2).unwrap();
    let (mean, mean_rate) = moments.equation(&[1]).unwrap().unwrap();
    let (second, second_rate) = moments.equation(&[2]).unwrap().unwrap();
    assert_eq!(
        mean_rate,
        Expr::add([Expr::integer(1), mul([Expr::integer(-1), mean.clone()])])
    );
    assert_eq!(
        second_rate,
        Expr::add([
            mul([Expr::integer(3), mean]),
            mul([Expr::integer(-2), second])
        ])
    );
    assert_eq!(
        moments.process_domain(),
        &[DomainCondition::predicate(
            symrs::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
            [x],
        )]
    );
}

#[test]
fn forward_residual_is_zero_for_the_standard_ou_gaussian() {
    let x = Expr::symbol("x");
    let model = scalar("x", mul([Expr::integer(-1), x.clone()]), Expr::integer(1));
    let density = Expr::apply("exp", [mul([Expr::integer(-1), square(x)])]);
    let pde = model.fokker_planck().unwrap();
    assert_eq!(pde.residual(&density).unwrap(), Expr::integer(0));
    assert_eq!(pde.residual(&Expr::integer(1)).unwrap(), Expr::integer(-1));
}

#[test]
fn ito_log_gbm_has_the_quadratic_correction_and_preserves_its_domain() {
    let s = Expr::symbol("S");
    let mu = Expr::symbol("mu");
    let sigma = Expr::symbol("sigma");
    let model = scalar(
        "S",
        mul([mu.clone(), s.clone()]),
        mul([sigma.clone(), s.clone()]),
    );
    let log_s = Expr::apply("log", [s.clone()]);
    let differential = ito_lemma(&model, &log_s).unwrap();
    assert_algebraic(
        differential.drift(),
        &Expr::add([mu, mul([frac(-1, 2), square(sigma.clone())])]),
    );
    assert_algebraic(&differential.brownian_coefficients()[0], &sigma);
    let positive = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [s]);
    assert!(differential.drift().domain_conditions().contains(&positive));
}

#[test]
fn multidimensional_conversion_and_ito_include_cross_covariance_and_time() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let t = Expr::symbol("t");
    let stratonovich = SdeSystem::new(
        vec![Symbol::new("x"), Symbol::new("y")],
        Symbol::new("t"),
        SdeConvention::Stratonovich,
        vec![Expr::integer(0); 2],
        SymbolicExprMatrix::from_rows(vec![
            vec![x.clone(), Expr::integer(0)],
            vec![x.clone(), y.clone()],
        ])
        .unwrap(),
    )
    .unwrap();
    let ito = stratonovich.in_convention(SdeConvention::Ito).unwrap();
    assert_algebraic(&ito.drift()[0], &mul([frac(1, 2), x.clone()]));
    assert_algebraic(
        &ito.drift()[1],
        &mul([frac(1, 2), Expr::add([x.clone(), y.clone()])]),
    );
    let converted = ito.in_convention(SdeConvention::Stratonovich).unwrap();
    for drift in converted.drift() {
        assert_algebraic(drift, &Expr::integer(0));
    }
    let differential = ito_lemma(
        &stratonovich,
        &Expr::add([mul([x.clone(), y.clone()]), square(t.clone())]),
    )
    .unwrap();
    assert_algebraic(
        differential.drift(),
        &Expr::add([
            mul([Expr::integer(2), t]),
            mul([x.clone(), y.clone()]),
            mul([frac(3, 2), square(x.clone())]),
        ]),
    );
    assert_eq!(differential.brownian_coefficients().len(), 2);
    assert_algebraic(
        &differential.brownian_coefficients()[0],
        &Expr::add([square(x.clone()), mul([x.clone(), y.clone()])]),
    );
    assert_algebraic(&differential.brownian_coefficients()[1], &mul([x, y]));
}

#[test]
fn feynman_kac_from_risk_neutral_gbm_is_black_scholes() {
    let s = Expr::symbol("S");
    let r = Expr::symbol("r");
    let sigma = Expr::symbol("sigma");
    let model = scalar(
        "S",
        mul([r.clone(), s.clone()]),
        mul([sigma.clone(), s.clone()]),
    );
    let (lhs, rhs) = feynman_kac(&model, &r)
        .unwrap()
        .symbolic_equation("V")
        .unwrap();
    let t = Expr::symbol("t");
    let value = Expr::apply("V", [s.clone(), t.clone()]);
    let derivative = |variables: Vec<Expr>| {
        Expr::apply(
            "symrs::systems::sde::partial",
            std::iter::once(value.clone()).chain(variables),
        )
    };
    let expected = Expr::add([
        derivative(vec![t]),
        mul([r.clone(), s.clone(), derivative(vec![s.clone()])]),
        mul([
            frac(1, 2),
            square(sigma),
            square(s.clone()),
            derivative(vec![s.clone(), s]),
        ]),
        mul([Expr::integer(-1), r, value]),
    ]);
    assert_algebraic(&lhs, &expected);
    assert_eq!(rhs, Expr::integer(0));
}

#[test]
fn forward_equation_accepts_formal_state_dependent_drift_and_noise() {
    let x = Expr::symbol("x");
    let t = Expr::symbol("t");
    let mu = Expr::apply("mu", [x.clone(), t.clone()]);
    let sigma = Expr::apply("sigma", [x.clone(), t.clone()]);
    let model = scalar("x", mu.clone(), sigma.clone());
    let (lhs, rhs) = fokker_planck(&model)
        .unwrap()
        .symbolic_equation("p")
        .unwrap();
    let p = Expr::apply("p", [x.clone(), t.clone()]);
    let partial = |value, coords: Vec<Expr>| {
        Expr::apply(
            "symrs::systems::sde::partial",
            std::iter::once(value).chain(coords),
        )
    };
    assert_eq!(lhs, partial(p.clone(), vec![t]));
    assert_eq!(
        rhs,
        Expr::add([
            mul([
                Expr::integer(-1),
                partial(mul([mu, p.clone()]), vec![x.clone()])
            ]),
            partial(mul([frac(1, 2), square(sigma), p]), vec![x.clone(), x]),
        ])
    );
}

#[test]
fn fokker_planck_annihilates_the_ou_stationary_gaussian() {
    let x = Expr::symbol("x");
    let theta = Expr::symbol("theta");
    let kappa = Expr::symbol("kappa");
    let sigma = Expr::symbol("sigma");
    let centered = Expr::add([x, mul([Expr::integer(-1), theta])]);
    let model = scalar(
        "x",
        mul([Expr::integer(-1), kappa.clone(), centered.clone()]),
        sigma.clone(),
    );
    let inverse_variance_scale = Expr::pow(sigma, -2).unwrap();
    let precision_scale = mul([kappa, inverse_variance_scale]);
    let normalization = sqrt(mul([
        precision_scale.clone(),
        Expr::pow(Expr::exact_constant(ExactConstant::Pi), -1).unwrap(),
    ]));
    let density = mul([
        normalization,
        Expr::apply(
            "exp",
            [mul([Expr::integer(-1), precision_scale, square(centered)])],
        ),
    ]);
    let residual = fokker_planck(&model).unwrap().residual(&density).unwrap();
    assert_algebraic(&residual, &Expr::integer(0));
}

#[test]
fn ou_and_cir_have_exact_mean_and_variance_odes() {
    let x = Expr::symbol("x");
    let theta = Expr::symbol("theta");
    let kappa = Expr::symbol("kappa");
    let sigma = Expr::symbol("sigma");
    let drift = mul([
        kappa.clone(),
        Expr::add([theta.clone(), mul([Expr::integer(-1), x.clone()])]),
    ]);
    for (diffusion, is_cir) in [
        (sigma.clone(), false),
        (mul([sigma.clone(), sqrt(x)]), true),
    ] {
        let model = scalar("x", drift.clone(), diffusion);
        let odes = model.moment_odes(3).unwrap();
        let (mean, mean_rhs) = odes.equation(&[1]).unwrap().unwrap();
        assert_algebraic(
            &mean_rhs,
            &mul([
                kappa.clone(),
                Expr::add([theta.clone(), mul([Expr::integer(-1), mean.clone()])]),
            ]),
        );
        let (variance, rhs) = odes.variance_equation(0).unwrap().unwrap();
        let noise = mul([
            square(sigma.clone()),
            if is_cir {
                mean.clone()
            } else {
                Expr::integer(1)
            },
        ]);
        assert_algebraic(
            &rhs,
            &Expr::add([noise, mul([Expr::integer(-2), kappa.clone(), variance])]),
        );
        let (second, _) = odes.equation(&[2]).unwrap().unwrap();
        let (third, third_rhs) = odes.equation(&[3]).unwrap().unwrap();
        let expected = Expr::add([
            mul([
                Expr::integer(3),
                kappa.clone(),
                theta.clone(),
                second.clone(),
            ]),
            mul([Expr::integer(-3), kappa.clone(), third]),
            mul([
                Expr::integer(3),
                square(sigma.clone()),
                if is_cir { second } else { mean },
            ]),
        ]);
        assert_algebraic(&third_rhs, &expected);
        assert_eq!(odes.process_domain().is_empty(), !is_cir);
    }
}

#[test]
fn gbm_variance_contains_the_variance_and_squared_mean_noise_terms() {
    let x = Expr::symbol("X");
    let mu = Expr::symbol("mu");
    let sigma = Expr::symbol("sigma");
    let model = scalar("X", mul([mu.clone(), x.clone()]), mul([sigma.clone(), x]));
    let odes = model.moment_odes(2).unwrap();
    let (mean, mean_rhs) = odes.equation(&[1]).unwrap().unwrap();
    assert_algebraic(&mean_rhs, &mul([mu.clone(), mean.clone()]));
    let (variance, rhs) = odes.variance_equation(0).unwrap().unwrap();
    assert_algebraic(
        &rhs,
        &Expr::add([
            mul([
                Expr::add([mul([Expr::integer(2), mu]), square(sigma.clone())]),
                variance,
            ]),
            mul([square(sigma), square(mean)]),
        ]),
    );
}

#[test]
fn mixed_moment_uses_shared_brownian_driver_once() {
    let model = SdeSystem::new(
        vec![Symbol::new("x"), Symbol::new("y")],
        Symbol::new("t"),
        SdeConvention::Ito,
        vec![Expr::integer(0); 2],
        SymbolicExprMatrix::from_rows(vec![vec![Expr::integer(2)], vec![Expr::integer(3)]])
            .unwrap(),
    )
    .unwrap();
    let odes = model.moment_odes(2).unwrap();
    assert_eq!(odes.equation(&[1, 1]).unwrap().unwrap().1, Expr::integer(6));
    assert_eq!(
        odes.equation(&[0, 0]).unwrap().unwrap(),
        (Expr::integer(1), Expr::integer(0))
    );
    assert!(odes.equation(&[3, 0]).unwrap().is_none());
    let unclosed = scalar("x", square(Expr::symbol("x")), Expr::integer(0));
    assert_eq!(
        unclosed.moment_odes(2).unwrap_err(),
        MomentError::NotClosed {
            requested: vec![2],
            required: vec![3],
        }
    );
}

#[test]
fn validates_model_and_moment_size_before_building_equations() {
    let x = Symbol::new("x");
    assert_eq!(
        SdeSystem::scalar(
            x.clone(),
            x,
            SdeConvention::Ito,
            Expr::integer(0),
            Expr::integer(0)
        )
        .unwrap_err(),
        SdeError::InvalidCoordinates
    );
    let model = scalar("x", Expr::integer(0), Expr::integer(0));
    assert!(matches!(
        model.moment_odes(u32::MAX),
        Err(MomentError::Limit { .. })
    ));
}

fn scalar(state: &str, drift: Expr, diffusion: Expr) -> SdeSystem {
    SdeSystem::scalar(
        Symbol::new(state),
        Symbol::new("t"),
        SdeConvention::Ito,
        drift,
        diffusion,
    )
    .unwrap()
}

fn mul<const N: usize>(values: [Expr; N]) -> Expr {
    Expr::mul(values)
}

fn square(value: Expr) -> Expr {
    Expr::pow(value, 2).unwrap()
}

fn sqrt(value: Expr) -> Expr {
    Expr::pow_rational(value, BigRational::new(1.into(), 2.into())).unwrap()
}

fn frac(num: i64, den: i64) -> Expr {
    Expr::rational(num, den).unwrap()
}

fn assert_algebraic(actual: &Expr, expected: &Expr) {
    // Treat identical opaque functions as identical indeterminates, then normalize exactly.
    struct LiftOpaque;
    impl RewriteRule for LiftOpaque {
        fn apply(&self, value: &Expr) -> Option<Expr> {
            matches!(
                value.view(),
                ExprView::Function { .. } | ExprView::RationalPow { .. }
            )
            .then(|| Expr::symbol(format!("test::opaque::{value}")))
        }
    }
    let map = |expr| {
        let lifted = AlgebraicRewrite.rewrite(expr, &LiftOpaque).unwrap();
        RationalFunction::from_expr_algebraic(&lifted).unwrap()
    };
    assert_eq!(map(actual), map(expected), "{actual} != {expected}");
}
