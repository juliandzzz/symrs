use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs::{
    BinaryPrecision, DomainCondition, Expr, ExprView, HighPrecisionReal, NumericEvaluationError,
    REAL_POSITIVE_DOMAIN_PREDICATE, SecondOrderForcing, SecondOrderOde, SecondOrderOdeError,
    SecondOrderOdeKind, SecondOrderOdeSolution, Symbol, differentiate, evaluate_real,
    solve_second_order_ode, solve_second_order_ode_ivp,
};

use SecondOrderForcing::{EulerPower, Exponential, Harmonic, Polynomial};
use SecondOrderOdeKind::{CauchyEuler, ConstantCoefficients};

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

fn equation(
    kind: SecondOrderOdeKind,
    [a, b, c]: [i64; 3],
    forcing: Vec<SecondOrderForcing>,
) -> SecondOrderOde {
    SecondOrderOde::new(Symbol::new("x"), kind, q(a), q(b), q(c), forcing).unwrap()
}

fn exp(rate: i64, x: &Expr) -> Expr {
    Expr::apply("exp", [Expr::mul([Expr::integer(rate), x.clone()])])
}

fn evaluate(expression: &Expr, bindings: &[(&str, i64)]) -> Result<f64, NumericEvaluationError> {
    let precision = BinaryPrecision::new(100).unwrap();
    let bindings = bindings
        .iter()
        .map(|(name, value)| {
            (
                Symbol::new(name),
                HighPrecisionReal::from_integer(&BigInt::from(*value), precision).unwrap(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    evaluate_real(expression, &bindings, precision).map(|result| result.to_f64().unwrap())
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-12,
        "actual {actual}, expected {expected}"
    );
}

fn assert_certified(solution: &SecondOrderOdeSolution, kind: SecondOrderOdeKind, ivp: bool) {
    let zero = Expr::integer(0);
    let expected = match kind {
        ConstantCoefficients => zero.clone(),
        CauchyEuler => zero.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [Expr::symbol("x")],
        )),
    };
    assert_eq!(solution.verification_residual(), &expected);
    assert_eq!(
        solution.expression().domain_conditions(),
        expected.domain_conditions()
    );
    let zeros = [Expr::integer(0), Expr::integer(0)];
    assert_eq!(solution.initial_residuals(), ivp.then_some(&zeros));
}

fn weighted_sum(factor: Expr, value: Expr) -> Expr {
    match value.view() {
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(|term| Expr::mul([factor.clone(), term.clone()])),
        )
        .with_conditions(value.domain_conditions().iter().cloned()),
        _ => Expr::mul([factor, value]),
    }
}

fn differential_residual(
    kind: SecondOrderOdeKind,
    [a, b, c]: [i64; 3],
    solution: &SecondOrderOdeSolution,
    rhs: Expr,
) -> Expr {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let y = solution.expression();
    let dy = differentiate(y, &variable).unwrap();
    let ddy = differentiate(&dy, &variable).unwrap();
    let leading = Expr::integer(a);
    let linear = Expr::integer(b);
    let (leading, linear) = match kind {
        ConstantCoefficients => (leading, linear),
        CauchyEuler => (
            Expr::mul([leading, Expr::pow(x.clone(), 2).unwrap()]),
            Expr::mul([linear, x]),
        ),
    };
    Expr::add([
        weighted_sum(leading, ddy),
        weighted_sum(linear, dy),
        weighted_sum(Expr::integer(c), y.clone()),
        weighted_sum(Expr::integer(-1), rhs),
    ])
}

fn assert_ivp(solution: &SecondOrderOdeSolution, point: i64, value: f64, slope: f64) {
    let y = solution.expression();
    let dy = differentiate(y, &Symbol::new("x")).unwrap();
    assert_close(evaluate(y, &[("x", point)]).unwrap(), value);
    assert_close(evaluate(&dy, &[("x", point)]).unwrap(), slope);
}

#[test]
fn general_distinct_irrational_roots_span_two_real_initial_jets() {
    let coefficients = [1, 0, -2];
    let ode = equation(ConstantCoefficients, coefficients, vec![]);
    let solution = solve_second_order_ode(&ode, [&Symbol::new("p"), &Symbol::new("v")]).unwrap();
    assert_certified(&solution, ConstantCoefficients, false);
    let dy = differentiate(solution.expression(), &Symbol::new("x")).unwrap();
    let residual = differential_residual(
        ConstantCoefficients,
        coefficients,
        &solution,
        Expr::integer(0),
    );
    for (p, v) in [(2, 0), (0, 3)] {
        assert_close(
            evaluate(solution.expression(), &[("x", 0), ("p", p), ("v", v)]).unwrap(),
            p as f64,
        );
        assert_close(
            evaluate(&dy, &[("x", 0), ("p", p), ("v", v)]).unwrap(),
            v as f64,
        );
        for point in [-1, 1] {
            assert_close(
                evaluate(&residual, &[("x", point), ("p", p), ("v", v)]).unwrap(),
                0.0,
            );
        }
    }
}

#[test]
fn polynomial_forcing_with_double_zero_root_has_exact_residual_and_ivp() {
    let coefficients = [1, 0, 0];
    let ode = equation(
        ConstantCoefficients,
        coefficients,
        vec![Polynomial(vec![q(2), q(6), q(12)])],
    );
    let solution = solve_second_order_ode_ivp(&ode, &q(0), &q(0), &q(0)).unwrap();
    assert_certified(&solution, ConstantCoefficients, true);
    let x = Expr::symbol("x");
    let x2 = Expr::pow(x.clone(), 2).unwrap();
    assert_eq!(
        solution.expression(),
        &Expr::add([
            x2.clone(),
            Expr::pow(x.clone(), 3).unwrap(),
            Expr::pow(x.clone(), 4).unwrap()
        ])
    );
    let rhs = Expr::add([
        Expr::integer(2),
        Expr::mul([Expr::integer(6), x]),
        Expr::mul([Expr::integer(12), x2]),
    ]);
    assert_eq!(
        differential_residual(ConstantCoefficients, coefficients, &solution, rhs),
        Expr::integer(0)
    );
    assert_ivp(&solution, 0, 0.0, 0.0);
}

#[test]
fn simple_zero_root_uses_both_derivative_orders_in_the_polynomial_recurrence() {
    let coefficients = [-2, 3, 0];
    let ode = equation(
        ConstantCoefficients,
        coefficients,
        vec![Polynomial(vec![q(10), q(-18), q(9)])],
    );
    let solution = solve_second_order_ode_ivp(&ode, &q(0), &q(0), &q(2)).unwrap();
    assert_certified(&solution, ConstantCoefficients, true);
    let x = Expr::symbol("x");
    let cubic = Expr::pow(x.clone(), 3).unwrap();
    let square = Expr::pow(x.clone(), 2).unwrap();
    let expected = Expr::add([
        cubic,
        Expr::mul([Expr::integer(-1), square.clone()]),
        Expr::mul([Expr::integer(2), x.clone()]),
    ]);
    assert_eq!(solution.expression(), &expected);
    let rhs = Expr::add([
        Expr::integer(10),
        Expr::mul([Expr::integer(-18), x]),
        Expr::mul([Expr::integer(9), square]),
    ]);
    assert_eq!(
        differential_residual(ConstantCoefficients, coefficients, &solution, rhs),
        Expr::integer(0)
    );
}

#[test]
fn ivp_accepts_fractional_coefficients_and_initial_data_exactly() {
    let ode = SecondOrderOde::new(
        Symbol::new("x"),
        ConstantCoefficients,
        BigRational::new(1.into(), 7.into()),
        q(0),
        q(0),
        vec![],
    )
    .unwrap();
    let point = BigRational::new(1.into(), 2.into());
    let value = BigRational::new(1.into(), 3.into());
    let derivative = BigRational::new(5.into(), 2.into());
    let solution = solve_second_order_ode_ivp(&ode, &point, &value, &derivative).unwrap();
    assert_certified(&solution, ConstantCoefficients, true);
    assert_eq!(
        solution.expression(),
        &Expr::add([
            Expr::rational(1, 3).unwrap(),
            Expr::mul([
                Expr::rational(5, 2).unwrap(),
                Expr::add([Expr::symbol("x"), Expr::rational(-1, 2).unwrap()]),
            ]),
        ])
    );
    assert_eq!(
        differentiate(solution.expression(), &Symbol::new("x")).unwrap(),
        Expr::rational(5, 2).unwrap()
    );
}

#[test]
fn resonant_exponential_forcing_handles_both_root_multiplicities() {
    let rhs = exp(1, &Expr::symbol("x"));
    for coefficients in [[1, -3, 2], [1, -2, 1]] {
        let ode = equation(
            ConstantCoefficients,
            coefficients,
            vec![Exponential {
                rate: q(1),
                amplitude: q(1),
            }],
        );
        let solution = solve_second_order_ode_ivp(&ode, &q(1), &q(-2), &q(3)).unwrap();
        assert_certified(&solution, ConstantCoefficients, true);
        assert_ivp(&solution, 1, -2.0, 3.0);
        let residual =
            differential_residual(ConstantCoefficients, coefficients, &solution, rhs.clone());
        for point in [-1, 0, 2] {
            assert_close(evaluate(&residual, &[("x", point)]).unwrap(), 0.0);
        }
    }
}

#[test]
fn resonant_harmonic_has_real_sine_and_cosine_terms() {
    let coefficients = [1, 0, 4];
    let ode = equation(
        ConstantCoefficients,
        coefficients,
        vec![Harmonic {
            frequency: q(2),
            cosine: q(3),
            sine: q(5),
        }],
    );
    let solution = solve_second_order_ode_ivp(&ode, &q(-1), &q(2), &q(-3)).unwrap();
    assert_certified(&solution, ConstantCoefficients, true);
    assert_ivp(&solution, -1, 2.0, -3.0);
    let angle = Expr::mul([Expr::integer(2), Expr::symbol("x")]);
    let rhs = Expr::add([
        Expr::mul([Expr::integer(3), Expr::apply("cos", [angle.clone()])]),
        Expr::mul([Expr::integer(5), Expr::apply("sin", [angle])]),
    ]);
    let residual = differential_residual(ConstantCoefficients, coefficients, &solution, rhs);
    for point in [-2, 0, 1] {
        assert_close(evaluate(&residual, &[("x", point)]).unwrap(), 0.0);
    }
}

#[test]
fn mixed_forcing_handles_polynomial_back_substitution_and_harmonic_phase() {
    let coefficients = [2, 3, 5];
    let ode = equation(
        ConstantCoefficients,
        coefficients,
        vec![
            Polynomial(vec![q(5), q(2), q(3)]),
            Exponential {
                rate: q(-1),
                amplitude: q(4),
            },
            Harmonic {
                frequency: q(-2),
                cosine: q(6),
                sine: q(-7),
            },
            Harmonic {
                frequency: q(0),
                cosine: q(3),
                sine: q(1),
            },
        ],
    );
    let solution = solve_second_order_ode_ivp(&ode, &q(1), &q(-2), &q(3)).unwrap();
    assert_certified(&solution, ConstantCoefficients, true);
    assert_ivp(&solution, 1, -2.0, 3.0);
    let x = Expr::symbol("x");
    let angle = Expr::mul([Expr::integer(2), x.clone()]);
    let rhs = Expr::add([
        Expr::integer(8),
        Expr::mul([Expr::integer(2), x.clone()]),
        Expr::mul([Expr::integer(3), Expr::pow(x.clone(), 2).unwrap()]),
        Expr::mul([Expr::integer(4), exp(-1, &x)]),
        Expr::mul([Expr::integer(6), Expr::apply("cos", [angle.clone()])]),
        Expr::mul([Expr::integer(7), Expr::apply("sin", [angle])]),
    ]);
    let residual = differential_residual(ConstantCoefficients, coefficients, &solution, rhs);
    for point in [-2, 0, 2] {
        assert_close(evaluate(&residual, &[("x", point)]).unwrap(), 0.0);
    }
}

#[test]
fn euler_uses_indicial_roots_for_resonant_powers_and_fractional_forcing() {
    let x = Expr::symbol("x");
    for coefficients in [[1, 1, -1], [1, -1, 1]] {
        let half = BigRational::new((-1).into(), 2.into());
        let ode = equation(
            CauchyEuler,
            coefficients,
            vec![
                EulerPower {
                    exponent: q(1),
                    amplitude: q(1),
                },
                EulerPower {
                    exponent: half.clone(),
                    amplitude: q(-2),
                },
            ],
        );
        let solution = solve_second_order_ode_ivp(&ode, &q(2), &q(5), &q(-3)).unwrap();
        assert_certified(&solution, CauchyEuler, true);
        assert_ivp(&solution, 2, 5.0, -3.0);
        let rhs = Expr::add([
            x.clone(),
            Expr::mul([
                Expr::integer(-2),
                Expr::apply("sqrt", [x.clone()]),
                Expr::pow(x.clone(), -1).unwrap(),
            ]),
        ]);
        let residual = differential_residual(CauchyEuler, coefficients, &solution, rhs);
        for point in [1, 3, 4] {
            assert_close(evaluate(&residual, &[("x", point)]).unwrap(), 0.0);
        }
    }
}

#[test]
fn euler_complex_roots_keep_domain_even_when_ivp_solution_is_zero() {
    let coefficients = [1, 3, 3];
    let ode = equation(CauchyEuler, coefficients, vec![]);
    let solution = solve_second_order_ode_ivp(&ode, &q(3), &q(-2), &q(1)).unwrap();
    assert_certified(&solution, CauchyEuler, true);
    assert_ivp(&solution, 3, -2.0, 1.0);
    let residual = differential_residual(CauchyEuler, coefficients, &solution, Expr::integer(0));
    for point in [1, 2, 4] {
        assert_close(evaluate(&residual, &[("x", point)]).unwrap(), 0.0);
    }
    let zero = solve_second_order_ode_ivp(&ode, &q(1), &q(0), &q(0)).unwrap();
    assert_certified(&zero, CauchyEuler, true);
    assert_eq!(zero.expression(), zero.verification_residual());
    for point in [-1, 0] {
        assert!(matches!(
            evaluate(zero.expression(), &[("x", point)]),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
        assert_eq!(
            solve_second_order_ode_ivp(&ode, &q(point), &q(0), &q(0)),
            Err(SecondOrderOdeError::InitialPointOutsideDomain)
        );
    }
}

#[test]
fn rejects_invalid_inputs_and_normalizes_raw_valid_rationals() {
    let x = Symbol::new("x");
    let build =
        |a, forcing| SecondOrderOde::new(x.clone(), ConstantCoefficients, a, q(0), q(0), forcing);
    assert_eq!(
        build(q(0), vec![]),
        Err(SecondOrderOdeError::ZeroLeadingCoefficient)
    );
    let invalid = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        build(invalid.clone(), vec![]),
        Err(SecondOrderOdeError::InvalidRational)
    );
    assert_eq!(
        build(q(1), vec![Polynomial(vec![invalid.clone()])]),
        Err(SecondOrderOdeError::InvalidRational)
    );
    assert_eq!(
        build(
            q(1),
            vec![EulerPower {
                exponent: q(0),
                amplitude: q(1)
            }]
        ),
        Err(SecondOrderOdeError::UnsupportedForcing)
    );
    assert_eq!(
        build(q(1), vec![Polynomial(vec![q(1); 129])]),
        Err(SecondOrderOdeError::ResourceLimit)
    );
    assert_eq!(
        build(q(1), vec![Polynomial(vec![]); 129]),
        Err(SecondOrderOdeError::ResourceLimit)
    );
    let huge = BigRational::new(1.into(), BigInt::from(1) << 256);
    assert_eq!(build(huge, vec![]), Err(SecondOrderOdeError::ResourceLimit));
    let raw = BigRational::new_raw((-4).into(), (-4).into());
    let ode = build(raw, vec![]).unwrap();
    assert_eq!(
        solve_second_order_ode(&ode, [&x, &Symbol::new("v")]),
        Err(SecondOrderOdeError::CollidingSymbols)
    );
    assert_eq!(
        solve_second_order_ode(&ode, [&Symbol::new("p"), &Symbol::new("p")]),
        Err(SecondOrderOdeError::CollidingSymbols)
    );
    assert_eq!(
        solve_second_order_ode_ivp(&ode, &q(0), &q(0), &invalid),
        Err(SecondOrderOdeError::InvalidRational)
    );
    let solution = solve_second_order_ode_ivp(&ode, &q(0), &q(2), &q(-3)).unwrap();
    assert_eq!(
        solution.expression(),
        &Expr::add([
            Expr::integer(2),
            Expr::mul([Expr::integer(-3), Expr::symbol("x")])
        ])
    );
}
