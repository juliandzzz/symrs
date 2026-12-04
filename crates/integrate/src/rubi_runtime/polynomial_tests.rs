use num_rational::BigRational;
use symrs_core::DomainCondition;

use super::*;

#[test]
fn expansion_collects_arbitrary_constants_and_sparse_degrees() {
    let x = Expr::symbol("x");
    let variable = x.as_symbol().unwrap();
    let c = Expr::apply("cos", [Expr::symbol("a")]);
    let shifted = Expr::add([x.clone(), c.clone()]);
    let square = Expr::pow(shifted, 2).unwrap();
    assert_eq!(
        coeff(&square, variable, 1),
        Expr::mul([Expr::integer(2), c])
    );
    let spare = Expr::pow(x.clone(), 1_000_000).unwrap();
    assert_eq!(expon(&spare, variable), Some(1_000_000));
    assert_eq!(expon_min(&spare, variable), Some(1_000_000));
    assert_eq!(coeff(&spare, variable, 1), Expr::integer(0));
    assert!(poly_q(&Expr::integer(0), variable, None));
    assert!(!poly_q(&Expr::integer(0), variable, Some(0)));
}

#[test]
fn exact_rational_cancellation_does_not_make_builtin_polynomial_q_true() {
    let x = Symbol::new("x");
    let c = Expr::apply("sin", [Expr::symbol("a")]);
    let difference = Expr::add([Expr::symbol("x"), Expr::mul([Expr::integer(-1), c.clone()])]);
    let p = Expr::add([
        Expr::pow(Expr::symbol("x"), 2).unwrap(),
        Expr::mul([Expr::integer(-1), Expr::pow(c.clone(), 2).unwrap()]),
    ]);
    let ratio = Expr::mul([p, Expr::pow(difference.clone(), -1).unwrap()]);
    assert!(rational_function_q(&ratio, &x));
    assert!(!polynomial_q(&ratio, &x));
    assert!(poly_q(&ratio, &x, Some(1)));
    assert!(!poly_q(&ratio, &x, Some(2)));
    assert_eq!(
        coeff(&ratio, &x, 0),
        c.with_domain_condition(DomainCondition::NonZero(difference))
    );
}

#[test]
fn match_predicates_do_not_algebraically_expand_source() {
    let x = Symbol::new("x");
    let x2 = Expr::pow(Expr::symbol("x"), 2).unwrap();
    let shifted = Expr::add([Expr::integer(1), Expr::symbol("x")]);
    let factored_linear = Expr::mul([Expr::symbol("a"), shifted.clone()]);
    assert!(linear_q(&factored_linear, &x));
    assert!(!linear_match_q(&factored_linear, &x));
    assert!(linear_match_q(
        &expanded_polynomial(&factored_linear, &x).unwrap(),
        &x
    ));
    let square = Expr::pow(shifted, 2).unwrap();
    assert!(quadratic_q(&square, &x));
    assert!(!quadratic_match_q(&square, &x));
    assert!(!quadratic_q(&x2, &x));
    assert!(quadratic_match_q(&x2, &x));
    assert!(binomial_q(&x2, &x));
    assert!(binomial_match_q(&x2, &x));
    let binomial = Expr::add([Expr::integer(1), x2.clone()]);
    assert!(!trinomial_q(&Expr::pow(binomial, 2).unwrap(), &x));
    let trinomial = Expr::add([
        Expr::integer(1),
        x2,
        Expr::pow(Expr::symbol("x"), 4).unwrap(),
    ]);
    assert!(trinomial_q(&trinomial, &x));
    assert!(trinomial_match_q(&trinomial, &x));
    let quadratic = expanded_polynomial(&square, &x).unwrap();
    assert!(!trinomial_q(&quadratic, &x));
    assert!(trinomial_match_q(&quadratic, &x));
}

#[test]
fn form_selection_supports_power_steps_and_independent_symbols() {
    let x = Symbol::new("x");
    let x_expr = Expr::symbol("x");
    let x2 = Expr::pow(x_expr.clone(), 2).unwrap();
    let x3 = Expr::pow(x_expr.clone(), 3).unwrap();
    let x4 = Expr::pow(x_expr.clone(), 4).unwrap();
    let expression = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(3), x4])]);
    assert!(poly_in_form_q(&expression, &x2, &x, Some(2)));
    assert_eq!(exponents_in_form(&expression, &x2, &x), Some(vec![0, 2]));
    let mixed = Expr::add([x3, expression]);
    assert!(!poly_in_form_q(&mixed, &x2, &x, None));
    assert_eq!(expon_in_form(&mixed, &x2, &x, false), Some(2));
    assert_eq!(coeff_in_form(&mixed, &x2, &x, 2), Expr::integer(3));
    let a = Expr::symbol("a");
    assert!(poly_in_form_q(&a, &a, &x, Some(1)));
    assert_eq!(coeff_in_form(&a, &a, &x, 1), Expr::integer(1));
}

#[test]
fn symbolic_exponents_classify_or_reduce_relative_to_the_form() {
    let x = Symbol::new("x");
    let n = Expr::symbol("n");
    let powered = Expr::apply("Power", [Expr::symbol("x"), n.clone()]);
    let doubled_exponent = Expr::mul([Expr::integer(2), n.clone()]);
    let doubled = Expr::apply("Power", [Expr::symbol("x"), doubled_exponent]);
    assert_eq!(binomial_degree(&powered, &x), Some(n));
    assert!(binomial_match_q(&powered, &x));
    assert!(!rational_function_q(&powered, &x));
    let expression = Expr::add([powered.clone(), doubled]);
    assert!(trinomial_q(&expression, &x));
    assert!(trinomial_match_q(&expression, &x));
    assert!(poly_in_form_q(&expression, &powered, &x, Some(2)));
    assert_eq!(
        exponents_in_form(&expression, &powered, &x),
        Some(vec![1, 2])
    );
}

#[test]
fn euclidean_division_uses_exact_symbolic_coefficients() {
    let x = Symbol::new("x");
    let p = Expr::add([Expr::pow(Expr::symbol("x"), 2).unwrap(), Expr::integer(1)]);
    let c = Expr::apply("cos", [Expr::symbol("a")]);
    let q = Expr::add([Expr::symbol("x"), c.clone()]);
    let expected_quotient =
        Expr::add([Expr::symbol("x"), Expr::mul([Expr::integer(-1), c.clone()])]);
    let expected_remainder = Expr::add([Expr::integer(1), Expr::pow(c, 2).unwrap()]);
    assert_eq!(polynomial_quotient(&p, &q, &x), Some(expected_quotient));
    assert_eq!(polynomial_remainder(&p, &q, &x), Some(expected_remainder));
    assert_eq!(polynomial_quotient(&p, &Expr::integer(0), &x), None);
}

#[test]
fn fraction_components_keep_sums_and_separate_negative_powers() {
    let x = Expr::symbol("x");
    let reciprocal = Expr::pow(x.clone(), -1).unwrap();
    let scaled = Expr::mul([Expr::rational(-2, 3).unwrap(), reciprocal.clone()]);
    assert_eq!(numerator(&scaled), Expr::integer(-2));
    assert_eq!(
        denominator(&scaled),
        Expr::mul([Expr::integer(3), x.clone()])
    );
    assert_eq!(
        denominator(&Expr::add([scaled, Expr::integer(1)])),
        Expr::integer(1)
    );
    let half = BigRational::new(1.into(), 2.into());
    let reciprocal_root = Expr::pow_rational(x.clone(), -half.clone()).unwrap();
    assert_eq!(smart_numerator(&reciprocal_root), Expr::integer(1));
    assert_eq!(
        smart_denominator(&reciprocal_root),
        Expr::pow_rational(x, half).unwrap()
    );
}

#[test]
fn piecewise_linearity_recognizes_only_the_rubi_compositions() {
    let x = Symbol::new("x");
    let affine = Expr::add([Expr::integer(3), Expr::symbol("x")]);
    let log_exp = Expr::apply(
        "log",
        [Expr::mul([
            Expr::integer(2),
            Expr::apply("exp", [affine.clone()]),
        ])],
    );
    assert!(piecewise_linear_q(&log_exp, &x));
    assert!(piecewise_linear_q(
        &Expr::arctan(Expr::apply("cot", [affine.clone()])),
        &x
    ));
    assert!(!piecewise_linear_q(
        &Expr::arctan(Expr::apply("sin", [affine])),
        &x
    ));
}
