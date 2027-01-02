use std::collections::BTreeMap;

use symrs::math::{
    BinaryPrecision, DifferentiationError, ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE,
    HighPrecisionReal, ParseMode, ParseOptions, REAL_ERF_DOMAIN_PREDICATE,
    REAL_GAMMA_DOMAIN_PREDICATE, REAL_LOG_INTEGRAL_DOMAIN_PREDICATE,
    REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_POLYGAMMA_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
    eval_exp_integral_e_f64, eval_product_log_f64, evaluate_real, parse_expr_with, real_power,
    rubi_function, to_mathematica,
};
use symrs::{AlgebraicRewrite, DomainCondition, Expr, Symbol, differentiate};

#[test]
fn reciprocal_inverse_aliases_use_canonical_heads_and_guarded_chain_rules() {
    let u = parse("2 x");
    let cases = [
        ("arccot", "ArcCot", "-2 / (1 + (2 x)^2)", None),
        (
            "arcsec",
            "ArcSec",
            "2 / ((2 x)^2)^(1/2) * ((2 x)^2 - 1)^(-1/2)",
            Some(predicate(
                REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [u.clone()],
            )),
        ),
        (
            "arccsc",
            "ArcCsc",
            "-2 / ((2 x)^2)^(1/2) * ((2 x)^2 - 1)^(-1/2)",
            Some(predicate(
                REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [u.clone()],
            )),
        ),
        (
            "arccoth",
            "ArcCoth",
            "2 / (1 - (2 x)^2)",
            Some(predicate(
                REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [u.clone()],
            )),
        ),
        (
            "arcsech",
            "ArcSech",
            "-2 / (2 x) * (1 - (2 x)^2)^(-1/2)",
            Some(predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [u.clone()])),
        ),
        (
            "arccsch",
            "ArcCsch",
            "-2 / ((2 x)^2)^(1/2) * (1 + (2 x)^2)^(-1/2)",
            Some(DomainCondition::NonZero(parse("x"))),
        ),
    ];
    for (alias, canonical, formula, guard) in cases {
        let parsed = parse(&format!("{canonical}[2 x]"));
        assert_eq!(parse(&format!("{alias}[2 x]")), parsed);
        assert_eq!(to_mathematica(&parsed), format!("{canonical}[2*x]"));
        assert_eq!(
            rubi_function(alias, vec![u.clone()]).unwrap(),
            rubi_function(canonical, vec![u.clone()]).unwrap(),
        );
        let derivative = differentiate(&parsed, &Symbol::new("x")).unwrap();
        assert_eq!(
            differentiate(&Expr::apply(alias, [u.clone()]), &Symbol::new("x")).unwrap(),
            derivative
        );
        assert_formula(&derivative, &parse(formula));
        if let Some(guard) = guard {
            assert_guard(&derivative, guard);
        }
    }
    let d_arcsech = derivative("ArcSech[2 x]");
    assert_guard(
        &d_arcsech,
        predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [parse("1 - (2 x)^2")]),
    );
}

#[test]
fn lambert_w_differentiates_on_the_open_real_branches() {
    let u = parse("2 x");
    let principal = assert_rule(
        "ProductLog[2 x]",
        "2 Exp[-ProductLog[2 x]] / (1 + ProductLog[2 x])",
    );
    assert_eq!(derivative("ProductLog[0, 2 x]"), principal);
    assert!(
        !principal
            .domain_conditions()
            .contains(&DomainCondition::NonZero(parse("x")))
    );
    let lower = assert_rule(
        "ProductLog[-1, 2 x]",
        "2 ProductLog[-1, 2 x] / (2 x) / (1 + ProductLog[-1, 2 x])",
    );
    for (d, denominator) in [
        (&principal, "1 + ProductLog[2 x]"),
        (&lower, "1 + ProductLog[-1, 2 x]"),
    ] {
        assert_guard(d, predicate(REAL_PRODUCT_LOG_DOMAIN_PREDICATE, [u.clone()]));
        assert_guard(
            d,
            predicate(REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE, [u.clone()]),
        );
        let expected = parse(denominator).without_conditions();
        assert!(d.domain_conditions().iter().any(|guard| {
            matches!(guard, DomainCondition::NonZero(value) if value.without_conditions() == expected)
        }), "missing nonzero guard for {expected} in {d}");
    }
    assert_guard(&lower, DomainCondition::NonZero(parse("x")));
    assert_guard(
        &lower,
        predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [parse("-2 x")]),
    );
    assert_unsupported("ProductLog[x, 2 x]");
    assert_unsupported("ProductLog[1, 2 x]");
}

#[test]
fn generalized_exponential_integral_lowers_a_fixed_order() {
    let d = assert_rule("ExpIntegralE[n, 2 x]", "-2 ExpIntegralE[n-1, 2 x]");
    assert_guard(
        &d,
        predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [parse("2 x")]),
    );
    assert_rule("ExpIntegralE[1, 2 x]", "-2 ExpIntegralE[0, 2 x]");
    assert_rule(
        "ExpIntegralE[Opaque[n], 2 x]",
        "-2 ExpIntegralE[Opaque[n]-1, 2 x]",
    );
    assert_unsupported("ExpIntegralE[x, 2 x]");
}

#[test]
fn upper_incomplete_gamma_and_log_gamma_use_real_positive_branch_guards() {
    let u = parse("2 x");
    let gamma = derivative("Gamma[a, 2 x]");
    assert_formula(
        &gamma,
        &Expr::mul([parse("-2 Exp[-2 x]"), real_power(u.clone(), parse("a-1"))]),
    );
    assert_guard(
        &gamma,
        predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [u.clone()]),
    );
    assert_rule("Gamma[3/2, 2 x]", "-2 (2 x)^(1/2) Exp[-2 x]");
    assert_rule("Gamma[1, 2 x]", "-2 Exp[-2 x]");
    assert_unsupported("Gamma[x, 2 x]");

    let log_gamma = assert_rule("LogGamma[2 x]", "2 PolyGamma[0, 2 x]");
    assert_guard(
        &log_gamma,
        predicate(
            REAL_POLYGAMMA_DOMAIN_PREDICATE,
            [Expr::integer(0), u.clone()],
        ),
    );
    let complete_gamma = assert_rule("Gamma[2 x]", "2 gamma[2 x] digamma[2 x]");
    assert_guard(&complete_gamma, predicate(REAL_GAMMA_DOMAIN_PREDICATE, [u]));
}

#[test]
fn hurwitz_zeta_shifts_fixed_order_and_checks_source_and_shifted_poles() {
    let d = assert_rule("Zeta[s, 2 x]", "-2 s Zeta[s+1, 2 x]");
    assert_guard(
        &d,
        predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [parse("2 x")]),
    );
    assert_guard(&d, DomainCondition::NonZero(parse("s-1")));
    assert_guard(&d, DomainCondition::NonZero(parse("s")));
    let at_zero_order = assert_rule("Zeta[0, 2 x]", "-2");
    assert_guard(
        &at_zero_order,
        predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [parse("2 x")]),
    );
    assert_unsupported("Zeta[x, 2 x]");
}

#[test]
fn appell_and_gauss_hypergeometric_shift_only_the_active_arguments() {
    let cases = [
        (
            "AppellF1[a,b,d,c,2 x,y]",
            "2 a b / c AppellF1[a+1,b+1,d,c+1,2 x,y]",
        ),
        (
            "AppellF1[a,b,d,c,y,2 x]",
            "2 a d / c AppellF1[a+1,b,d+1,c+1,y,2 x]",
        ),
        (
            "AppellF1[a,b,d,c,2 x,3 x]",
            "2 a b / c AppellF1[a+1,b+1,d,c+1,2 x,3 x] + 3 a d / c AppellF1[a+1,b,d+1,c+1,2 x,3 x]",
        ),
        (
            "Hypergeometric2F1[Opaque[a],b,c,2 x]",
            "2 Opaque[a] b / c Hypergeometric2F1[Opaque[a]+1,b+1,c+1,2 x]",
        ),
    ];
    for (input, formula) in cases {
        let d = assert_rule(input, formula);
        assert_guard(&d, DomainCondition::NonZero(parse("c")));
        assert_guard(
            &d,
            predicate(REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, [parse("2 x")]),
        );
    }
    assert_unsupported("AppellF1[a,x,d,c,2 x,y]");
    assert_unsupported("Hypergeometric2F1[a,b,x,2 x]");
}

#[test]
fn mathematica_elliptic_amplitude_derivatives_use_parameter_m() {
    let phi = parse("2 x");
    let m = parse("m");
    assert_eq!(
        rubi_function("EllipticF", vec![phi.clone(), m.clone()]).unwrap(),
        parse("EllipticF[2 x,m]"),
    );
    let f = assert_rule("EllipticF[2 x,m]", "2 (1 - m Sin[2 x]^2)^(-1/2)");
    let e = assert_rule("EllipticE[2 x,m]", "2 (1 - m Sin[2 x]^2)^(1/2)");
    let pi = assert_rule(
        "EllipticPi[n,2 x,m]",
        "2 (1 - m Sin[2 x]^2)^(-1/2) / (1 - n Sin[2 x]^2)",
    );
    assert_guard(
        &pi,
        predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [parse("1-n")]),
    );
    assert_guard(&pi, DomainCondition::NonZero(parse("n Sin[2 x]^2 - 1")));
    for d in [f, e, pi] {
        assert_guard(
            &d,
            predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [parse("1-m")]),
        );
    }
    assert_rule("EllipticF[2 x,-2]", "2 (1 + 2 Sin[2 x]^2)^(-1/2)");
    assert_unsupported("EllipticF[2 x,1]");
    assert_unsupported("EllipticF[2 x,x]");
}

#[test]
fn native_elliptic_modulus_derivatives_and_round_trip_remain_unchanged() {
    let (phi, k) = (parse("2 x"), parse("k"));
    let legacy = Expr::apply("EllipticF", [phi.clone(), k.clone()]);
    let d_legacy = differentiate(&legacy, &Symbol::new("x")).unwrap();
    assert_formula(&d_legacy, &parse("2 (1 - k^2 Sin[2 x]^2)^(-1/2)"));
    assert_guard(
        &d_legacy,
        predicate(ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE, [phi, k]),
    );
    assert_eq!(parse(&to_mathematica(&legacy)), legacy);
    assert_ne!(parse("EllipticF[2 x,k]"), legacy);
}

#[test]
fn polylogarithm_and_transcendental_integrals_apply_exact_chain_rules() {
    let u = parse("2 x");
    let d = assert_rule("PolyLog[n, 2 x]", "2 PolyLog[n-1, 2 x] / (2 x)");
    assert_guard(&d, DomainCondition::NonZero(parse("x")));
    assert_guard(
        &d,
        predicate(REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, [u.clone()]),
    );
    assert_unsupported("PolyLog[x, 2 x]");

    for (head, formula) in [
        ("SinIntegral", "2 Sin[2 x] / (2 x)"),
        ("CosIntegral", "2 Cos[2 x] / (2 x)"),
        ("SinhIntegral", "2 Sinh[2 x] / (2 x)"),
        ("CoshIntegral", "2 Cosh[2 x] / (2 x)"),
        ("ExpIntegralEi", "2 Exp[2 x] / (2 x)"),
    ] {
        let d = assert_rule(&format!("{head}[2 x]"), formula);
        assert_guard(&d, DomainCondition::NonZero(parse("x")));
        if matches!(head, "CosIntegral" | "CoshIntegral") {
            assert_guard(&d, predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [u.clone()]));
        }
    }
    let li = assert_rule("LogIntegral[2 x]", "2 / Log[2 x]");
    assert_guard(&li, predicate(REAL_LOG_INTEGRAL_DOMAIN_PREDICATE, [u]));
}

#[test]
fn fresnel_and_error_function_derivatives_use_exact_pi() {
    assert_rule("FresnelS[2 x]", "2 Sin[Pi (2 x)^2 / 2]");
    assert_rule("FresnelC[2 x]", "2 Cos[Pi (2 x)^2 / 2]");
    let erf = assert_rule("Erf[2 x]", "4 Exp[-(2 x)^2] / Pi^(1/2)");
    assert_guard(&erf, predicate(REAL_ERF_DOMAIN_PREDICATE, [parse("2 x")]));
    assert_rule("Erfi[2 x]", "4 Exp[(2 x)^2] / Pi^(1/2)");
}

#[test]
fn mathematica_rubi_heads_round_trip_without_renaming_canonical_applications() {
    for input in [
        "ProductLog[x]",
        "ProductLog[-1,x]",
        "ExpIntegralE[n,x]",
        "AppellF1[a,b,d,c,x,y]",
        "Gamma[x]",
        "Gamma[a,x]",
        "LogGamma[x]",
        "PolyGamma[0,x]",
        "Zeta[s,x]",
        "Zeta[x]",
        "Hypergeometric2F1[a,b,c,x]",
        "PolyLog[n,x]",
        "EllipticF[x,m]",
        "EllipticE[x,m]",
        "EllipticPi[n,x,m]",
        "SinIntegral[x]",
        "CosIntegral[x]",
        "SinhIntegral[x]",
        "CoshIntegral[x]",
        "ExpIntegralEi[x]",
        "LogIntegral[x]",
        "FresnelS[x]",
        "FresnelC[x]",
        "Erf[x]",
        "Erfi[x]",
    ] {
        let expression = parse(input);
        let printed = to_mathematica(&expression);
        assert_eq!(printed.replace(' ', ""), input);
        assert_eq!(parse(&printed), expression);
    }
    let guarded = derivative("Zeta[s, 2 x]");
    assert_eq!(parse(&to_mathematica(&guarded)), guarded);
}

#[test]
fn real_lambert_w_matches_reference_values_and_the_zero_derivative_limit() {
    for (input, x, expected) in [
        ("ProductLog[-1/4]", -0.25, -0.357_402_956_181_388_9),
        ("ProductLog[0]", 0.0, 0.0),
        ("ProductLog[0,1]", 1.0, 0.567_143_290_409_784),
        ("ProductLog[10]", 10.0, 1.745_528_002_740_699_4),
    ] {
        assert_close(eval_product_log_f64(x).unwrap(), expected);
        assert_close(eval(&parse(input), &BTreeMap::new()), expected);
    }
    let bindings = BTreeMap::from([(Symbol::new("x"), HighPrecisionReal::zero(precision()))]);
    assert_close(eval(&derivative("ProductLog[2 x]"), &bindings), 2.0);
    assert!(eval_product_log_f64(-0.4).is_err());
}

#[test]
fn real_exponential_integrals_match_e1_references_and_neighboring_orders() {
    for (input, x, expected) in [
        ("ExpIntegralE[1,1/10]", 0.1, 1.822_923_958_419_390_6),
        ("ExpIntegralE[1,1]", 1.0, 0.219_383_934_395_520_27),
        ("ExpIntegralE[1,10]", 10.0, 4.156_968_929_685_325e-6),
    ] {
        assert_close(eval_exp_integral_e_f64(1, x).unwrap(), expected);
        assert_close(eval(&parse(input), &BTreeMap::new()), expected);
    }
    let exp_minus_one = (-1.0_f64).exp();
    assert_close(eval_exp_integral_e_f64(0, 1.0).unwrap(), exp_minus_one);
    assert_close(
        eval_exp_integral_e_f64(2, 1.0).unwrap(),
        exp_minus_one - 0.219_383_934_395_520_27,
    );
    assert!(eval_exp_integral_e_f64(1, 0.0).is_err());
}

fn parse(input: &str) -> Expr {
    parse_expr_with(
        input,
        ParseOptions::new().with_mode(ParseMode::MathematicaRealRationalPowers),
    )
    .unwrap_or_else(|error| panic!("{input}: {error}"))
}

fn derivative(input: &str) -> Expr {
    differentiate(&parse(input), &Symbol::new("x"))
        .unwrap_or_else(|error| panic!("{input}: {error}"))
}

fn assert_rule(input: &str, formula: &str) -> Expr {
    let d = derivative(input);
    assert_formula(&d, &parse(formula));
    d
}

fn assert_formula(actual: &Expr, expected: &Expr) {
    let unguarded = |expression| {
        AlgebraicRewrite
            .simplify(expression, &[], 0)
            .unwrap()
            .expression
    };
    assert_eq!(
        unguarded(actual),
        unguarded(expected),
        "{actual} vs {expected}"
    );
}

fn assert_unsupported(input: &str) {
    assert!(
        matches!(
            differentiate(&parse(input), &Symbol::new("x")),
            Err(DifferentiationError::UnsupportedFunction { .. })
        ),
        "{input}"
    );
}

fn predicate<const N: usize>(name: &str, arguments: [Expr; N]) -> DomainCondition {
    DomainCondition::predicate(name, arguments)
}

fn assert_guard(expression: &Expr, guard: DomainCondition) {
    assert!(
        expression.domain_conditions().contains(&guard),
        "{guard:?} missing in {expression}"
    );
}

fn precision() -> BinaryPrecision {
    BinaryPrecision::new(53).unwrap()
}

fn eval(expression: &Expr, bindings: &BTreeMap<Symbol, HighPrecisionReal>) -> f64 {
    evaluate_real(expression, bindings, precision())
        .unwrap_or_else(|error| panic!("{expression}: {error}"))
        .to_f64()
        .unwrap()
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-12,
        "{actual:.17e} vs {expected:.17e}"
    );
}
