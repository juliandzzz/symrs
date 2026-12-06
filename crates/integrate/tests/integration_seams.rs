//! Real-domain regressions for reciprocal spellings and exact definite integration.

use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::math::{
    Assumptions, DefiniteIntegralBound, differentiate, numeric::eval::evaluate_real_binary64,
};
use symrs::{BinaryPrecision, HighPrecisionReal};
use symrs_core::{Expr, ExprView, Symbol};
use symrs_integrate::{IntegrateOptions, IntegrateOutcome, definite_integrate, integrate};

#[test]
fn reciprocal_quadratic_radical_uses_a_real_primitive_on_both_components() {
    let variable = Symbol::new("x");
    let x = Expr::symbol(variable.name());
    let root = sqrt(Expr::add([Expr::integer(-1), power(x, 2)]));
    let integrand = power(root, -1);
    let primitive = primitive_by_rule(&integrand, &variable, "quadratic-power");
    assert_has_head(&primitive, "log_abs");
    for point in [Expr::integer(-2), Expr::integer(2)] {
        assert_derivative_at(&primitive, &integrand, &variable, point);
    }
}

#[test]
fn reciprocal_affine_radical_uses_real_logarithm_or_arctangent() {
    let variable = Symbol::new("x");
    let x = Expr::symbol(variable.name());
    let root = sqrt(Expr::add([Expr::integer(1), x.clone()]));
    for (linear, head) in [
        (x.clone(), "log_abs"),
        (Expr::add([Expr::integer(2), x]), "ArcTan"),
    ] {
        let integrand = power(Expr::mul([linear, root.clone()]), -1);
        let primitive = primitive_by_rule(
            &integrand,
            &variable,
            "rubi-1-curated-affine-pair-reciprocal-radical",
        );
        assert_has_head(&primitive, head);
        for point in [Expr::rational(-1, 2).unwrap(), Expr::integer(2)] {
            assert_derivative_at(&primitive, &integrand, &variable, point);
        }
    }
}

#[test]
fn nested_integer_reciprocal_reaches_real_hyperbolic_rule() {
    let variable = Symbol::new("x");
    let phase = Expr::mul([Expr::integer(4), Expr::symbol(variable.name())]);
    let cosh = call("cosh", &phase);
    let integrand = Expr::mul([call("sinh", &phase), power(power(cosh.clone(), 2), -1)]);
    let primitive = primitive_by_rule(&integrand, &variable, "sinh-cosh-product-powers-affine");
    let expected = Expr::mul([Expr::rational(-1, 4).unwrap(), power(cosh, -1)]);
    assert_eq!(primitive, expected.without_conditions());
}

#[test]
fn definite_integration_certifies_exact_derivatives_beyond_full_simplification() {
    let variable = Symbol::new("x");
    let x = Expr::symbol(variable.name());
    let phase = Expr::mul([Expr::integer(4), x.clone()]);
    let twice = Expr::mul([Expr::integer(2), x.clone()]);
    let cosh = call("cosh", &phase);
    type ClosedForm = fn(f64) -> f64;
    let cases: [(_, _, _, ClosedForm); 7] = [
        (call("tan", &x), 0, 2, |t| -t.cos().abs().ln()),
        (call("sec", &x), 0, 2, |t| (1.0 / t.cos() + t.tan()).ln()),
        (power(call("sinh", &x), -1), 4, 8, |t| {
            (t / 2.0).tanh().abs().ln()
        }),
        (power(call("cosh", &x), -1), 0, 4, |t| t.sinh().atan()),
        (
            Expr::mul([call("sin", &phase), power(call("cos", &phase), 4)]),
            0,
            1,
            |t| -(4.0 * t).cos().powi(5) / 20.0,
        ),
        (
            Expr::mul([call("sinh", &phase), power(power(cosh, 2), -1)]),
            0,
            1,
            |t| -1.0 / (4.0 * (4.0 * t).cosh()),
        ),
        (
            Expr::mul([call("exp", &x), call("sin", &twice)]),
            0,
            4,
            |t| t.exp() * ((2.0 * t).sin() - 2.0 * (2.0 * t).cos()) / 5.0,
        ),
    ];
    let mut failures = Vec::new();
    for (integrand, lo, hi, primitive) in cases {
        let lower = Expr::rational(lo, 4).unwrap();
        let upper = Expr::rational(hi, 4).unwrap();
        let result = definite_integrate(
            &integrand,
            &variable,
            DefiniteIntegralBound::Finite(&lower),
            DefiniteIntegralBound::Finite(&upper),
            &Assumptions::new(),
        );
        match result {
            Ok(value) => assert_close(
                evaluate(&value),
                primitive(f64::from(hi) / 4.0) - primitive(f64::from(lo) / 4.0),
            ),
            Err(error) => failures.push(format!("{integrand} on [{lower}, {upper}]: {error:?}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn exact_derivative_does_not_certify_integrals_across_poles() {
    let variable = Symbol::new("x");
    let x = Expr::symbol(variable.name());
    let cases = [
        (call("tan", &x), 1, 2),
        (power(call("sinh", &x), -1), -1, 1),
    ];
    for (integrand, lo, hi) in cases {
        let err = definite_integrate(
            &integrand,
            &variable,
            DefiniteIntegralBound::Finite(&Expr::integer(lo)),
            DefiniteIntegralBound::Finite(&Expr::integer(hi)),
            &Assumptions::new(),
        );
        assert!(err.is_err(), "{integrand} crosses a pole: {err:?}");
    }
}

fn primitive_by_rule(integrand: &Expr, variable: &Symbol, rule: &str) -> Expr {
    let result = integrate(
        integrand,
        variable,
        &IntegrateOptions::default().with_trace(true),
    )
    .unwrap();
    let IntegrateOutcome::Solved(primitive) = result.outcome() else {
        panic!("{integrand}: {result:?}");
    };
    assert_eq!(
        result.trace().unwrap().steps().next().unwrap().rule_id(),
        rule
    );
    primitive.clone()
}

#[test]
fn definite_integrals_certify_exterior_radicals_asin_and_irrational_rational_endpoints() {
    let variable = Symbol::new("x");
    let x = Expr::symbol(variable.name());
    let assumptions = Assumptions::new();

    // Exterior quadratic radical on both positive and negative components.
    let quad_rad = power(
        sqrt(Expr::add([Expr::integer(-1), power(x.clone(), 2)])),
        -1,
    );
    let lo_pos = Expr::integer(2);
    let hi_pos = Expr::integer(3);
    let pos_val = definite_integrate(
        &quad_rad,
        &variable,
        DefiniteIntegralBound::Finite(&lo_pos),
        DefiniteIntegralBound::Finite(&hi_pos),
        &assumptions,
    )
    .unwrap();
    let lo_neg = Expr::integer(-3);
    let hi_neg = Expr::integer(-2);
    let neg_val = definite_integrate(
        &quad_rad,
        &variable,
        DefiniteIntegralBound::Finite(&lo_neg),
        DefiniteIntegralBound::Finite(&hi_neg),
        &assumptions,
    )
    .unwrap();
    let expected_quad = 3.0_f64.acosh() - 2.0_f64.acosh();
    assert_close(evaluate(&pos_val), expected_quad);
    assert_close(evaluate(&neg_val), expected_quad);

    // Interior affine radical on [-3/4, -1/4].
    let affine_rad = power(
        Expr::mul([x.clone(), sqrt(Expr::add([Expr::integer(1), x.clone()]))]),
        -1,
    );
    let lo_aff = Expr::rational(-3, 4).unwrap();
    let hi_aff = Expr::rational(-1, 4).unwrap();
    let aff_val = definite_integrate(
        &affine_rad,
        &variable,
        DefiniteIntegralBound::Finite(&lo_aff),
        DefiniteIntegralBound::Finite(&hi_aff),
        &assumptions,
    )
    .unwrap();
    let s_hi = 0.75_f64.sqrt();
    let s_lo = 0.25_f64.sqrt();
    let expected_aff = ((1.0 - s_hi) / (1.0 + s_hi)).ln() - ((1.0 - s_lo) / (1.0 + s_lo)).ln();
    assert_close(evaluate(&aff_val), expected_aff);

    // asin(x) certified on [0, 1/2], rejected outside [-1, 1].
    let asin_x = call("ArcSin", &x);
    let zero = Expr::integer(0);
    let half = Expr::rational(1, 2).unwrap();
    let two = Expr::integer(2);
    let asin_val = definite_integrate(
        &asin_x,
        &variable,
        DefiniteIntegralBound::Finite(&zero),
        DefiniteIntegralBound::Finite(&half),
        &assumptions,
    )
    .unwrap();
    assert_close(
        evaluate(&asin_val),
        0.5_f64 * 0.5_f64.asin() + 0.75_f64.sqrt() - 1.0,
    );
    assert!(
        definite_integrate(
            &asin_x,
            &variable,
            DefiniteIntegralBound::Finite(&zero),
            DefiniteIntegralBound::Finite(&two),
            &assumptions,
        )
        .is_err()
    );

    // Rational integrand with non-square quadratic denominator (x + 4)/(x^2 + 2) on [-1, 1].
    let rat = Expr::mul([
        Expr::add([x.clone(), Expr::integer(4)]),
        power(Expr::add([power(x.clone(), 2), Expr::integer(2)]), -1),
    ]);
    let neg_one = Expr::integer(-1);
    let pos_one = Expr::integer(1);
    let rat_val = definite_integrate(
        &rat,
        &variable,
        DefiniteIntegralBound::Finite(&neg_one),
        DefiniteIntegralBound::Finite(&pos_one),
        &assumptions,
    )
    .unwrap();
    assert_close(
        evaluate(&rat_val),
        8.0 / 2.0_f64.sqrt() * (1.0 / 2.0_f64.sqrt()).atan(),
    );

    // High-power trig substitution sin(6x)*cos(6x)^6 resolves in one step.
    let six_x = Expr::mul([Expr::integer(6), x]);
    let trig = Expr::mul([call("sin", &six_x), power(call("cos", &six_x), 6)]);
    let sixth = Expr::rational(1, 6).unwrap();
    let trig_val = definite_integrate(
        &trig,
        &variable,
        DefiniteIntegralBound::Finite(&zero),
        DefiniteIntegralBound::Finite(&sixth),
        &assumptions,
    )
    .unwrap();
    assert_close(evaluate(&trig_val), (1.0 - 1.0_f64.cos().powi(7)) / 42.0);
}

fn assert_has_head(expression: &Expr, head: &str) {
    assert!(
        expression.subexprs().any(|node| matches!(node.view(),
            ExprView::Function { function, .. } if function.name() == head)),
        "{expression} has no {head} head",
    );
}

fn assert_derivative_at(primitive: &Expr, integrand: &Expr, variable: &Symbol, point: Expr) {
    let precision = BinaryPrecision::new(64).unwrap();
    let point = HighPrecisionReal::from_rational(point.as_rational().unwrap(), precision).unwrap();
    let bindings = BTreeMap::from([(variable.clone(), point)]);
    let derivative = differentiate(primitive, variable).unwrap();
    assert_close(
        evaluate_real_binary64(&derivative, &bindings).unwrap(),
        evaluate_real_binary64(integrand, &bindings).unwrap(),
    );
}

fn evaluate(expression: &Expr) -> f64 {
    evaluate_real_binary64(expression, &BTreeMap::new()).unwrap()
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1.0e-12,
        "{actual} != {expected}"
    );
}

fn call(head: &str, x: &Expr) -> Expr {
    Expr::apply(head, [x.clone()])
}

fn power(base: Expr, exponent: i64) -> Expr {
    Expr::pow(base, exponent).unwrap()
}

fn sqrt(base: Expr) -> Expr {
    Expr::pow_rational(base, BigRational::new(1.into(), 2.into())).unwrap()
}
