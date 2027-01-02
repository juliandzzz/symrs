use std::collections::HashMap;

use symrs::{Expr, Symbol, SymbolicExprMatrix, substitute};

use crate::{SdeConvention, SdeSystem};

use super::{CodegenError, FeynmanKacKernel, SdeScheme, SymbolicStep, TerminalPayoff};

#[test]
fn milstein_adds_gbm_and_cir_corrections() {
    let x = Expr::symbol("x");
    let sigma = Expr::symbol("sigma");
    let scalar_cases = [
        (
            Expr::mul([sigma.clone(), x.clone()]),
            Expr::mul([q(1, 2), power(sigma.clone(), 2), x.clone()]),
        ),
        (
            Expr::mul([
                sigma.clone(),
                Expr::pow_rational(x, num_rational::BigRational::new(1.into(), 2.into())).unwrap(),
            ]),
            Expr::mul([q(1, 4), power(sigma, 2)]),
        ),
    ];
    for (diffusion, coefficient) in scalar_cases {
        let model = scalar(Expr::integer(0), diffusion);
        let euler = step(&model, SdeScheme::EulerMaruyama);
        let milstein = step(&model, SdeScheme::Milstein);
        let expected = Expr::mul([
            coefficient,
            Expr::add([power(Expr::symbol("dw"), 2), minus(Expr::symbol("dt"))]),
        ]);
        let difference = Expr::add([
            milstein.expressions()[0].clone(),
            minus(euler.expressions()[0].clone()),
            minus(expected),
        ]);
        for x in [9, 16] {
            for dw in [-2, 0, 3] {
                assert!(
                    sub(
                        &difference,
                        &[("x", x), ("dw", dw), ("dt", 1), ("sigma", 2)]
                    )
                    .is_zero(),
                    "{difference}"
                );
            }
        }
    }
}

#[test]
fn milstein_checks_brackets_and_retains_cross_term() {
    let x = Expr::symbol("x");
    let fields = |scale: Expr| {
        SdeSystem::new(
            vec![Symbol::new("x"), Symbol::new("y")],
            Symbol::new("t"),
            SdeConvention::Ito,
            vec![Expr::integer(0); 2],
            SymbolicExprMatrix::from_rows(vec![
                vec![x.clone(), scale],
                vec![Expr::integer(0), Expr::integer(0)],
            ])
            .unwrap(),
        )
        .unwrap()
    };
    let increments = || vec![Symbol::new("u"), Symbol::new("v")];
    let ok = SymbolicStep::new(
        &fields(Expr::mul([Expr::integer(2), x.clone()])),
        SdeScheme::Milstein,
        Symbol::new("dt"),
        increments(),
    )
    .unwrap();
    assert_eq!(
        sub(
            &ok.expressions()[0],
            &[("x", 1), ("dt", 0), ("u", 1), ("v", 1)]
        ),
        q(17, 2)
    );
    let failed = SymbolicStep::new(
        &fields(Expr::integer(1)),
        SdeScheme::Milstein,
        Symbol::new("dt"),
        increments(),
    );
    assert!(matches!(
        failed,
        Err(CodegenError::NonCommuting {
            first: 0,
            second: 1
        })
    ));
}

#[test]
fn milstein_certifies_hyperbolic_and_exponential_forms_of_the_same_driver() {
    let x = Expr::symbol("x");
    let sinh = Expr::apply("sinh", [x.clone()]);
    let positive = Expr::apply("exp", [x.clone()]);
    let negative = Expr::apply("exp", [minus(x)]);
    let exponential_form = Expr::mul([
        q(1, 2),
        Expr::add([positive.clone(), minus(negative.clone())]),
    ]);
    let model = SdeSystem::new(
        vec![Symbol::new("x")],
        Symbol::new("t"),
        SdeConvention::Ito,
        vec![Expr::integer(0)],
        SymbolicExprMatrix::from_rows(vec![vec![sinh.clone(), exponential_form]]).unwrap(),
    )
    .unwrap();
    let step = SymbolicStep::new(
        &model,
        SdeScheme::Milstein,
        Symbol::new("dt"),
        vec![Symbol::new("u"), Symbol::new("v")],
    )
    .unwrap();
    let du = symrs::differentiate(&step.expressions()[0], &Symbol::new("u")).unwrap();
    let cross = symrs::differentiate(&du, &Symbol::new("v")).unwrap();
    assert_eq!(
        cross,
        Expr::mul([sinh, q(1, 2), Expr::add([positive, negative])])
    );
}

#[test]
fn weak_taylor_matches_the_first_two_gbm_moment_expansions() {
    let x = Expr::symbol("x");
    let model = scalar(x.clone(), Expr::mul([Expr::integer(2), x]));
    let weak = step(&model, SdeScheme::WeakTaylor2);
    // For X0=1, G=x d/dx+2x² d²/dx² gives Gx=x and G(x²)=6x².
    // A three-point increment {−3,0,3} with weights {1/6,2/3,1/6} for h=3ε²
    // verifies coefficients through ε⁴ without floating-point regressions.
    let epsilon = Expr::symbol("epsilon");
    #[allow(clippy::mutable_key_type)]
    let replace = |node: i64| {
        HashMap::from([
            (Expr::symbol("x"), Expr::integer(1)),
            (
                Expr::symbol("dt"),
                Expr::mul([Expr::integer(3), power(epsilon.clone(), 2)]),
            ),
            (
                Expr::symbol("dw"),
                Expr::mul([Expr::integer(node), epsilon.clone()]),
            ),
        ])
    };
    for (n, generator) in [(1, 1), (2, 6)] {
        let mean = Expr::add([(-3, q(1, 6)), (0, q(2, 3)), (3, q(1, 6))].into_iter().map(
            |(node, p)| {
                Expr::mul([
                    p,
                    power(
                        substitute(&weak.expressions()[0], &replace(node)).unwrap(),
                        n,
                    ),
                ])
            },
        ));
        let approximation = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(3 * generator), power(epsilon.clone(), 2)]),
            Expr::mul([q(9 * generator * generator, 2), power(epsilon.clone(), 4)]),
        ]);
        let mut residual = Expr::add([mean, minus(approximation)]);
        for degree in 0..=4 {
            assert!(
                sub(&residual, &[("epsilon", 0)]).is_zero(),
                "degree {degree}"
            );
            if degree < 4 {
                residual = symrs::differentiate(&residual, &Symbol::new("epsilon")).unwrap();
            }
        }
    }
}

#[test]
fn heun_uses_the_stratonovich_drift_and_predictor_time() {
    let model = scalar(Expr::symbol("t"), Expr::symbol("x"));
    let heun = step(&model, SdeScheme::StratonovichHeun);
    // Itô to Stratonovich gives b=t-x/2; predict 4, then average the two increments 2 and 4.
    assert_eq!(
        sub(
            &heun.expressions()[0],
            &[("x", 2), ("t", 1), ("dt", 1), ("dw", 1)]
        ),
        Expr::integer(5)
    );
}

#[test]
fn cancelled_simulation_does_not_return_a_partial_mean() {
    let model = scalar(Expr::integer(0), Expr::integer(1));
    let step = step(&model, SdeScheme::EulerMaruyama);
    let payoff = TerminalPayoff::Expression(Expr::symbol("x"));
    let kernel = FeynmanKacKernel::new(&step, &[], &Expr::integer(0), payoff, None).unwrap();
    let token = symrs::CancellationToken::new();
    token.cancel();
    let result = symrs::with_cancellation(&token, || kernel.run(&[1.0], &[], 0.0..1.0, 4, 10, 0));
    assert!(matches!(result, Err(CodegenError::Cancelled(_))));
    assert!(kernel.run(&[1.0], &[], 0.0..1.0, 4, 10, 0).is_ok());
}

#[test]
fn feynman_kac_compiles_iterated_branching_payoffs_without_recursive_rebuilds() {
    let step = step(
        &scalar(Expr::integer(0), Expr::integer(0)),
        SdeScheme::EulerMaruyama,
    );
    // Each Poisson(1) generation composes the previous generating function with exp(z-1).
    for generations in [1024, 2048, 4096] {
        let mut payoff = Expr::pow_rational(
            Expr::symbol("x"),
            num_rational::BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        let mut expected = 0.5_f64;
        for _ in 0..generations {
            payoff = Expr::apply("exp", [payoff + Expr::integer(-1)]);
            expected = (expected - 1.0).exp();
        }
        let kernel = FeynmanKacKernel::new(
            &step,
            &[],
            &Expr::integer(0),
            TerminalPayoff::Expression(payoff),
            None,
        )
        .unwrap();
        let (price, _) = kernel.run(&[0.25], &[], 0.0..1.0, 8, 2, 13).unwrap();
        assert!((price - expected).abs() < 1e-12);
        assert!(matches!(
            kernel.run(&[-1.0], &[], 0.0..1.0, 2, 1, 13),
            Err(CodegenError::InvalidPath)
        ));
    }
}

#[test]
fn runner_integrates_rate_and_rejects_erased_domain_restrictions() {
    let model = SdeSystem::new(
        vec![Symbol::new("x")],
        Symbol::new("t"),
        SdeConvention::Ito,
        vec![Expr::integer(1)],
        SymbolicExprMatrix::zeros(1, 0).unwrap(),
    )
    .unwrap();
    let step =
        SymbolicStep::new(&model, SdeScheme::EulerMaruyama, Symbol::new("dt"), vec![]).unwrap();
    let x = Expr::symbol("x");
    let terminal = TerminalPayoff::IndicatorPositive(Expr::add([x.clone(), Expr::integer(-1)]));
    let simulated = FeynmanKacKernel::new(&step, &[], &x, terminal, None).unwrap();
    let (price, weight) = simulated.run(&[1.0], &[], 2.0..3.0, 4, 10, 0).unwrap();
    assert!((price - (-1.5_f64).exp()).abs() < 1e-14);
    assert_eq!(weight, None);
    let singular = Expr::mul([x.clone(), power(x, -1)]);
    let guarded = FeynmanKacKernel::new(
        &step,
        &[],
        &singular,
        TerminalPayoff::Expression(Expr::integer(0)),
        None,
    )
    .unwrap();
    assert!(matches!(
        guarded.run(&[0.0], &[], 0.0..1.0, 2, 1, 0),
        Err(CodegenError::InvalidPath)
    ));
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

fn step(model: &SdeSystem, scheme: SdeScheme) -> SymbolicStep {
    SymbolicStep::new(model, scheme, Symbol::new("dt"), vec![Symbol::new("dw")]).unwrap()
}

fn power(value: Expr, exponent: i64) -> Expr {
    Expr::pow(value, exponent).unwrap()
}

fn q(n: i64, d: i64) -> Expr {
    Expr::rational(n, d).unwrap()
}

fn minus(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn sub(expr: &Expr, arguments: &[(&str, i64)]) -> Expr {
    substitute(
        expr,
        &arguments
            .iter()
            .map(|(name, value)| (Expr::symbol(name), Expr::integer(*value)))
            .collect(),
    )
    .unwrap()
}
