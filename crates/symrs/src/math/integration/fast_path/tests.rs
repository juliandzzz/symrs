use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::{CancellationToken, with_cancellation};

use crate::math::{HighPrecisionReal, REAL_POSITIVE_DOMAIN_PREDICATE};
use crate::math::{
    cert::{integrate_fast, integrate_formal},
    differentiate,
    numeric::eval::{binary64_work_precision, evaluate_real_binary64},
    simplify::{BridgeOptions, ExprFieldBridge},
};
use crate::numerics::compiled::CompiledExpression;
use crate::{DomainCondition, Expr, Polynomial, Symbol, cos, exp, ln, parse_expr, sin, substitute};

fn checked(source: &Expr) -> Expr {
    let variable = Symbol::new("x");
    let primitive = integrate_fast(source, &variable).unwrap_or_else(|| panic!("miss: {source}"));
    assert!(primitive.verify(), "replay: {source}");
    let derivative = differentiate(primitive.expression(), &variable).unwrap();
    assert_eq!(
        derivative.without_conditions(),
        source.without_conditions(),
        "D({})",
        primitive.expression()
    );
    for guard in source.domain_conditions() {
        assert!(
            primitive.validity_conditions().contains(guard),
            "{source}: {guard:?}"
        );
    }
    primitive.into_expression()
}

#[test]
fn constants_linearity_and_elementary_affine_composition() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let linear = Expr::mul([3.into(), x.clone()]);
    let affine = Expr::add([linear.clone(), (-5).into()]);
    let sum = Expr::add([7.into(), exp(&affine), sin(&linear), cos(&x)]);
    for expr in [
        0.into(),
        y.clone(),
        x.clone(),
        linear.clone(),
        affine.clone(),
        Expr::mul([y, sum]),
        Expr::pow(affine.clone(), 15).unwrap(),
        Expr::pow(affine.clone(), -4).unwrap(),
        Expr::apply("sinh", [affine.clone()]),
        Expr::apply("cosh", [affine]),
    ] {
        checked(&expr);
    }
    assert_eq!(
        checked(&sin(&linear)),
        Expr::mul([Expr::rational(-1, 3).unwrap(), cos(linear)])
    );
}

#[test]
fn only_unmatched_parameter_divisors_require_nonzero_guards() {
    let x = Expr::symbol("x");
    let a = Expr::symbol("a");
    let ax = Expr::mul([a.clone(), x.clone()]);
    let input = sin(Expr::add([ax, Expr::symbol("b")]));
    let primitive = checked(&input);
    assert_eq!(
        primitive.domain_conditions(),
        &[DomainCondition::NonZero(a.clone())]
    );
    let matched = Expr::mul([a.clone(), input]);
    assert!(checked(&matched).domain_conditions().is_empty());
    let phase = Expr::mul([a.clone(), Expr::pow(x.clone(), 2).unwrap()]);
    let chain = Expr::mul([a, x, exp(phase)]);
    assert!(checked(&chain).domain_conditions().is_empty());
}

#[test]
fn explicit_derivatives_match_without_dividing_by_the_inner_derivative() {
    let x = Expr::symbol("x");
    let square = Expr::pow(x.clone(), 2).unwrap();
    let gaussian = Expr::mul([x.clone(), exp(&square)]);
    let solution = checked(&gaussian);
    assert_eq!(
        solution,
        Expr::mul([Expr::rational(1, 2).unwrap(), exp(&square)])
    );
    assert!(solution.domain_conditions().is_empty());
    let g = Expr::add([Expr::pow(x.clone(), 3).unwrap(), x.clone()]);
    let dg = Expr::add([Expr::mul([3.into(), square]), 1.into()]);
    checked(&Expr::mul([dg.clone(), cos(&g)]));
    checked(&Expr::mul([dg, Expr::pow(g, -1).unwrap()]));
    checked(&Expr::mul([sin(&x), exp(cos(&x))]));
}

#[test]
fn source_and_derivative_domains_survive_cancellation_and_composition() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let opaque = DomainCondition::predicate("custom", [x.clone()]);
    checked(&sin(&x).with_domain_condition(opaque.clone()));
    checked(&Expr::from_i64(1).with_domain_condition(opaque));
    let reciprocal = Expr::pow(x.clone(), -1).unwrap();
    assert_eq!(checked(&reciprocal), Expr::log_abs(x.clone()));
    let nested = Expr::mul([reciprocal, sin(ln(&x))]);
    for (expr, argument) in [(nested, x.clone()), (ln(&x), x), (ln(&y), y)] {
        let positive = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument]);
        assert!(checked(&expr).domain_conditions().contains(&positive));
    }
}

#[test]
fn fractional_powers_restrict_real_derivatives_to_the_interior() {
    let x = Expr::symbol("x");
    let nonzero = DomainCondition::NonZero(x.clone());
    for (n, d, required) in [(1, 2, true), (-1, 3, true), (1, 3, false)] {
        let input = Expr::pow_rational(x.clone(), BigRational::new(n.into(), d.into())).unwrap();
        assert_eq!(
            checked(&input).domain_conditions().contains(&nonzero),
            required
        );
    }
}

#[test]
fn logarithmic_primitives_preserve_trigonometric_poles() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    for (head, denominator, sign) in [
        ("tan", "cos", -1),
        ("cot", "sin", 1),
        ("tanh", "cosh", 1),
        ("coth", "sinh", 1),
    ] {
        let source = Expr::apply(head, [x.clone()]);
        let result = integrate_fast(&source, &variable).unwrap();
        let argument = Expr::apply(denominator, [x.clone()]);
        let expected = Expr::mul([sign.into(), Expr::log_abs(argument.clone())]);
        assert_eq!(result.expression(), &expected);
        assert!(
            result
                .validity_conditions()
                .contains(&DomainCondition::NonZero(argument))
        );
        assert!(result.verify());
    }
}

#[test]
fn polynomial_products_use_exact_sparse_coefficients() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let left = Expr::add([Expr::symbol("a"), x.clone()]);
    let right = Expr::add([Expr::pow(x, 2).unwrap(), 1.into()]);
    for degree in [2, 8, 32] {
        let source = Expr::mul([left.clone(), Expr::pow(right.clone(), degree).unwrap()]);
        let result = integrate_fast(&source, &variable).unwrap();
        assert!(result.verify());
        let derivative = differentiate(result.expression(), &variable).unwrap();
        assert_eq!(
            Polynomial::from_expr(&source).unwrap(),
            Polynomial::from_expr(&derivative).unwrap()
        );
    }
}

#[test]
fn very_sparse_powers_stay_compact_and_wide_sums_replay() {
    let x = Expr::symbol("x");
    for bits in [32, 64, 256] {
        let degree = BigInt::from(1) << bits;
        let power = Expr::pow(x.clone(), degree).unwrap();
        assert!(checked(&power).node_count() <= 4);
    }
    for size in [16, 128, 1024] {
        let source = Expr::add((1..=size).map(|degree| Expr::pow(x.clone(), degree).unwrap()));
        checked(&source);
    }
}

#[test]
fn rejects_near_misses_unknown_heads_and_partial_sums() {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let miss = exp(Expr::pow(x.clone(), 2).unwrap());
    for source in [
        miss.clone(),
        Expr::add([sin(&x), miss]),
        Expr::mul([x.clone(), exp(Expr::pow(x.clone(), 3).unwrap())]),
        Expr::mul([x.clone(), exp(&x)]),
        Expr::apply("unknown", [x.clone()]),
        Expr::apply("sin", [x.clone(), x.clone()]),
    ] {
        assert!(integrate_fast(&source, &variable).is_none(), "{source}");
    }
    let token = CancellationToken::new();
    token.cancel();
    assert!(with_cancellation(&token, || integrate_fast(&x, &variable)).is_none());
}

// The certificate replays the reduction. Independently differentiate and
// rationalize the residual by t = tan(u/2) or t = tanh(u/2).
fn checked_wave(formula: &str, phase: &str) -> Expr {
    let x = Symbol::new("x");
    let source = parse_expr(formula).unwrap();
    let primitive = integrate_formal(&source, &x).unwrap_or_else(|e| panic!("{formula}: {e:?}"));
    assert!(primitive.verify(), "replay: {formula}");
    assert_eq!(
        integrate_fast(&source, &x).as_ref(),
        Some(&primitive),
        "local proof: {formula}"
    );
    for guard in source.domain_conditions() {
        assert!(
            primitive.validity_conditions().contains(guard),
            "{formula}: {guard:?}"
        );
    }
    let derivative = differentiate(primitive.expression(), &x).unwrap();
    let residual = derivative.without_conditions() - source.without_conditions();
    let u = parse_expr(phase).unwrap();
    let mut chart = HashMap::new();
    for (suffix, sign) in [("", 1_i64), ("h", -1)] {
        let t = Expr::symbol(format!("half_angle_{suffix}"));
        let quadratic = sign * t.pow_i64(2).unwrap();
        let s = (2 * t).div(&(1 + &quadratic)).unwrap();
        let c = (1 - &quadratic).div(&(1 + &quadratic)).unwrap();
        for (head, value) in [
            ("tan", s.div(&c).unwrap()),
            ("cot", c.div(&s).unwrap()),
            ("sec", c.pow_i64(-1).unwrap()),
            ("csc", s.pow_i64(-1).unwrap()),
            ("sin", s),
            ("cos", c),
        ] {
            chart.insert(Expr::apply(format!("{head}{suffix}"), [u.clone()]), value);
        }
    }
    let projected = substitute(&residual, &chart).unwrap().without_conditions();
    let mut field = ExprFieldBridge::new(BridgeOptions::default());
    assert!(
        field.intern_expr(&projected).unwrap().is_zero(),
        "{formula}: D({}) − f = {residual}",
        primitive.expression()
    );
    primitive.into_expression()
}

#[test]
fn circular_and_hyperbolic_monomials_have_exact_local_proofs() {
    for source in [
        "sin(x+2)",
        "cos(x+2)",
        "tan(x+2)",
        "cot(x+2)",
        "tan(x+2)*sec(x+2)",
        "sin(x+2)^5",
        "cos(x+2)^6",
        "tan(x+2)^5",
        "cot(x+2)^3",
        "sin(x+2)^-2",
        "cos(x+2)^-2",
        "sin(x+2)^3*cos(x+2)^2",
        "tan(x+2)^2*sec(x+2)^2",
        "cot(x+2)*csc(x+2)",
        "sin(x+2)^4*cos(x+2)^2",
        "cos(x+2)^4*sin(x+2)^-4",
        "cos(x+2)^-4",
    ] {
        checked_wave(source, "x+2");
    }
    for (source, phase) in [
        ("sin(2*x+1)", "2*x+1"),
        ("sin(2*x+1)^5", "2*x+1"),
        ("sec(2*x+1)^2", "2*x+1"),
        ("sinh(x)", "x"),
        ("cosh(3*x-1)", "3*x-1"),
        ("tanh(x)", "x"),
        ("cosh(x)^-2", "x"),
        ("cosh(3*x-1)^-2", "3*x-1"),
        ("cosh(-2*x+1)", "-2*x+1"),
        ("tanh(-2*x+1)", "-2*x+1"),
        ("sinh(x)^3*cosh(x)^2", "x"),
        ("cosh(x)^3*sinh(x)^2", "x"),
        ("sinh(x)^2*cosh(x)^4", "x"),
        ("x*sin(x^2)^5", "x^2"),
    ] {
        checked_wave(source, phase);
    }
}

#[test]
fn affine_exponential_modes_enforce_constant_rates_and_nonzero_determinant() {
    for (source, phase) in [
        ("exp(-x+2)*sin(3*x-1)", "3*x-1"),
        ("exp(-x+2)*cos(3*x-1)", "3*x-1"),
        ("exp(2*x-1)*sin(3-x)", "3-x"),
        ("exp(x)*cosh(3*x)", "3*x"),
    ] {
        checked_wave(source, phase);
    }
    let parametric = checked_wave("a*exp(b*x)*sin(c*x)", "c*x");
    assert!(
        parametric
            .domain_conditions()
            .contains(&DomainCondition::NonZero(parse_expr("b^2+c^2").unwrap()))
    );
}

#[test]
fn wave_products_keep_poles_and_reject_mismatched_derivatives() {
    let product = checked_wave("cos(x)*sec(x)", "x");
    assert!(
        product
            .domain_conditions()
            .contains(&DomainCondition::NonZero(cos(Expr::symbol("x"))))
    );
    for source in [
        "exp(x^2)*sin(x)",
        "exp(x)*cos(x^2)",
        "exp(x)*sinh(x)",
        "sin(x^2)^5",
        "sin(x)^3*cos(2*x)^2",
        "sin(x)^3*cosh(x)^2",
    ] {
        assert!(
            integrate_fast(&parse_expr(source).unwrap(), &Symbol::new("x")).is_none(),
            "{source}"
        );
    }
    let fractional =
        Expr::pow_rational(sin(Expr::symbol("x")), BigRational::new(3.into(), 2.into())).unwrap();
    assert!(integrate_fast(&fractional, &Symbol::new("x")).is_none());
}

#[test]
fn tangent_log_absolute_value_evaluates_on_both_real_charts() {
    let primitive = checked_wave("tan(x)", "x");
    let x = Symbol::new("x");
    let derivative = differentiate(&primitive, &x).unwrap();
    let compiled = CompiledExpression::compile(&primitive, vec![x.clone()], true).unwrap();
    for point in [0_f64, 0.5, 2.0] {
        let value = HighPrecisionReal::from_f64(point, binary64_work_precision()).unwrap();
        let bindings = BTreeMap::from([(x.clone(), value)]);
        let area = -point.cos().abs().ln();
        let direct = evaluate_real_binary64(&primitive, &bindings).unwrap();
        let slope = evaluate_real_binary64(&derivative, &bindings).unwrap();
        assert!((compiled.evaluate_point(&[point]).unwrap() - area).abs() < 1e-12);
        assert!((direct - area).abs() < 1e-12);
        assert!((slope - point.tan()).abs() < 1e-12);
    }
}
