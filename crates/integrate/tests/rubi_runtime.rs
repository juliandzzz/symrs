use symrs_core::{Expr, ExprView, Symbol};
use symrs_integrate::rubi_runtime::{
    RubiBuiltin::{self, *},
    RubiPred::{self, *},
    eval_builtin, eval_predicate,
    predicates::eq_q,
};

#[test]
fn dependence_checks_lists_and_explicit_variables() {
    let x = var("x");
    let y = var("y");
    let z = var("z");
    let sin_y = call("sin", &y);
    let operands = list([n(1), sin_y.clone()]);
    guard(FreeQ, [operands.clone()], true);
    guard(FreeQ, [operands.clone(), list([x.clone(), z])], true);
    guard(FreeQ, [operands.clone(), list([x.clone(), y])], false);
    guard(FreeQ, [operands, sin_y], false);
    guard(FreeQ, [call("f", &x)], false);
}

#[test]
fn equality_is_algebraic_and_never_rounded() {
    let x = var("x");
    let factored = Expr::mul([add(&x, 1), add(&x, -1)]);
    let expanded = add(&pow(&x, 2), -1);
    guard(EqQ, [factored.clone(), expanded.clone()], true);
    guard(NeQ, [factored, expanded], false);
    guard(
        EqQ,
        [square_root(&n(8)), Expr::mul([n(2), square_root(&n(2))])],
        true,
    );
    let quotient = Expr::mul([add(&pow(&x, 2), -1), pow(&add(&x, -1), -1)]);
    guard(EqQ, [quotient, add(&x, 1)], true);
    let large = n(9_007_199_254_740_992);
    let larger = n(9_007_199_254_740_993);
    guard(EqQ, [large.clone(), larger.clone()], false);
    guard(NeQ, [large, larger], true);
}

#[test]
fn number_types_distinguish_integers_fractions_and_radicals() {
    let a = q(-7, 2);
    let b = q(2, 3);
    guard(IntegerQ, [q(9, 3)], true);
    guard(IntegerQ, [a.clone()], false);
    guard(IntegersQ, [n(-1), n(0), n(3)], true);
    guard(IntegersQ, [n(-1), a.clone()], false);
    guard(RationalQ, [n(5), a.clone(), b.clone()], true);
    guard(RationalQ, [square_root(&n(2))], false);
    guard(FractionQ, [a.clone(), b.clone()], true);
    guard(FractionQ, [a.clone(), n(2)], false);
    guard(HalfIntegerQ, [a, q(3, 2)], true);
    guard(HalfIntegerQ, [b], false);
}

#[test]
fn integer_comparisons_require_an_integer_left_operand() {
    guard(IGtQ, [n(2), q(3, 2)], true);
    guard(ILtQ, [n(-2), q(-3, 2)], true);
    guard(IGeQ, [n(2), n(2)], true);
    guard(ILeQ, [n(-2), n(-2)], true);
    guard(IGtQ, [q(3, 2), n(0)], false);
    guard(ILtQ, [q(-3, 2), n(0)], false);
    guard(IGeQ, [q(3, 2), q(3, 2)], false);
    guard(ILeQ, [q(3, 2), q(3, 2)], false);
}

#[test]
fn real_comparisons_prove_radical_signs_and_reject_unknowns() {
    let r = square_root(&n(2));
    let delta = add(&r, -1);
    guard(GtQ, [n(2), r.clone(), n(1)], true);
    guard(LtQ, [n(1), r.clone(), n(2)], true);
    guard(GeQ, [n(2), r.clone(), r.clone()], true);
    guard(LeQ, [r.clone(), r, n(2)], true);
    guard(PosQ, [delta.clone()], true);
    guard(NegQ, [Expr::mul([n(-1), delta])], true);
    guard(NonPosQ, [n(0)], true);
    guard(NonNegQ, [n(0)], true);
    let sum = Expr::add([square_root(&n(2)), square_root(&n(3))]);
    guard(PosQ, [add(&sum, -3)], true);
    guard(NegQ, [add(&sum, -4)], true);
    let unknown = var("a");
    guard(GtQ, [unknown.clone(), n(0)], false);
    guard(LeQ, [unknown.clone(), n(0)], false);
    guard(PosQ, [unknown.clone()], false);
    guard(NonNegQ, [unknown], false);
}

#[test]
fn syntax_predicates_respect_canonical_heads() {
    let x = var("x");
    let y = var("y");
    let sum = Expr::add([x.clone(), y.clone()]);
    let product = Expr::mul([x.clone(), y]);
    guard(SumQ, [sum.clone()], true);
    guard(SumQ, [product.clone()], false);
    guard(NonsumQ, [sum], false);
    guard(NonsumQ, [x.clone()], true);
    guard(ProductQ, [product], true);
    guard(PowerQ, [square_root(&x)], true);
    guard(PowerQ, [x], false);
    guard(FalseQ, [var("False")], true);
    guard(FalseQ, [n(0)], false);
    guard(NotQ, [var("False")], true);
    guard(NotQ, [var("True")], false);
}

#[test]
fn simplicity_uses_cancellation_root_form_and_variable_dependence() {
    let x = var("x");
    let y = var("y");
    let sum = Expr::add([x.clone(), y.clone()]);
    guard(
        SumSimplerQ,
        [sum.clone(), Expr::mul([n(-1), y.clone()])],
        true,
    );
    guard(SumSimplerQ, [sum.clone(), n(0)], false);
    guard(SimplerQ, [x.clone(), sum], true);
    guard(SimplerQ, [x.clone(), x.clone()], false);
    guard(SimplerSqrtQ, [n(4), n(2)], true);
    guard(SimplerSqrtQ, [n(2), n(4)], false);
    guard(NiceSqrtQ, [n(2)], true);
    guard(NiceSqrtQ, [n(-2)], false);
    guard(PerfectSquareQ, [q(81, 16)], true);
    guard(PerfectSquareQ, [n(2)], false);
    guard(InverseFunctionFreeQ, [call("sin", &x)], true);
    guard(InverseFunctionFreeQ, [call("ArcTan", &y)], true);
    guard(
        InverseFunctionFreeQ,
        [Expr::add([x.clone(), call("ArcTan", &x)])],
        false,
    );
}

#[test]
fn integral_and_fractional_parts_keep_both_sign_and_symbolic_remainder() {
    let x = var("x");
    let u = Expr::add([q(-7, 3), Expr::mul([n(3), x.clone()])]);
    exact(IntPart, [u.clone()], n(-2));
    exact(IntPart, [u.clone(), n(2)], n(-4));
    exact(
        FracPart,
        [u, n(2)],
        Expr::add([q(-2, 3), Expr::mul([n(6), x])]),
    );
    exact(FracPart, [q(-7, 3)], q(-1, 3));
}

#[test]
fn polynomials_accept_symbolic_coefficients_and_explicit_forms() {
    let x = var("x");
    let y = var("y");
    let a = call("sin", &var("a"));
    let p = Expr::add([pow(&x, 4), Expr::mul([a.clone(), pow(&x, 2)])]);
    guard(PolyQ, [p.clone(), n(4)], true);
    guard(PolyQ, [p.clone(), n(3)], false);
    guard(PolyQ, [p.clone(), pow(&x, 2), n(2)], true);
    guard(
        PolyQ,
        [Expr::add([p.clone(), pow(&x, 3)]), pow(&x, 2)],
        false,
    );
    guard(PolynomialQ, [square_root(&x)], false);
    guard(
        PolynomialQ,
        [Expr::mul([x.clone(), pow(&y, 3)]), y.clone()],
        true,
    );
    exact(Expon, [p.clone()], n(4));
    exact(Expon, [p.clone(), pow(&x, 2)], n(2));
    exact(ExponMin, [p.clone()], n(2));
    exact(Expon, [p.clone(), x.clone(), var("Min")], n(2));
    assert_eq!(evaluate(ExponList, [p.clone()]), list([n(2), n(4)]));
    assert_eq!(
        evaluate(Expon, [p.clone(), pow(&x, 2), var("List")]),
        list([n(1), n(2)])
    );
    exact(Coeff, [p.clone(), n(2)], a.clone());
    exact(Coeff, [p.clone(), pow(&x, 2)], a);
    exact(Coeff, [p, x, n(3)], n(0));
}

#[test]
fn polynomial_classifiers_distinguish_form_from_expansion() {
    let x = var("x");
    let line = add(&Expr::mul([var("a"), x.clone()]), 2);
    let quadratic = Expr::mul([add(&x, -1), add(&x, 1)]);
    let binomial = add(&pow(&x, 3), 2);
    let trinomial = Expr::add([pow(&x, 4), pow(&x, 2), n(1)]);
    guard(LinearQ, [line.clone()], true);
    guard(LinearMatchQ, [line], true);
    guard(LinearQ, [quadratic.clone()], false);
    guard(QuadraticQ, [quadratic.clone()], true);
    guard(QuadraticMatchQ, [quadratic], false);
    guard(QuadraticMatchQ, [add(&pow(&x, 2), -1)], true);
    guard(BinomialQ, [binomial.clone()], true);
    guard(BinomialMatchQ, [binomial.clone()], true);
    exact(BinomialDegree, [binomial], n(3));
    guard(BinomialQ, [trinomial.clone()], false);
    guard(TrinomialQ, [trinomial.clone()], true);
    guard(TrinomialMatchQ, [trinomial], true);
    guard(
        TrinomialQ,
        [Expr::add([pow(&x, 3), x.clone(), n(1)])],
        false,
    );
}

#[test]
fn rational_and_piecewise_linear_classifiers_check_variable_dependence() {
    let x = var("x");
    guard(
        RationalFunctionQ,
        [Expr::mul([add(&x, 1), pow(&add(&pow(&x, 2), 1), -2)])],
        true,
    );
    guard(RationalFunctionQ, [call("sin", &x)], false);
    guard(RationalFunctionQ, [square_root(&x)], false);
    guard(PiecewiseLinearQ, [add(&x, 2)], true);
    guard(PiecewiseLinearQ, [add(&x, 2), add(&x, 3), x.clone()], true);
    guard(
        PiecewiseLinearQ,
        [call("ArcTan", &call("tan", &add(&x, 1)))],
        true,
    );
    guard(PiecewiseLinearQ, [pow(&x, 2)], false);
}

#[test]
fn division_recovers_exact_symbolic_quotient_and_remainder() {
    let x = var("x");
    let a = var("a");
    let divisor = add(&Expr::mul([a.clone(), x.clone()]), 1);
    let quotient = Expr::add([a, x.clone()]);
    let dividend = add(&Expr::mul([divisor.clone(), quotient.clone()]), 7);
    exact(
        PolynomialQuotient,
        [dividend.clone(), divisor.clone(), x],
        quotient,
    );
    exact(PolynomialRemainder, [dividend, divisor], n(7));
    assert!(eval_builtin(PolynomialQuotient, &[var("x"), n(0)], &Symbol::new("x")).is_none());
}

#[test]
fn numerator_and_denominator_preserve_exact_fractional_powers() {
    let x = var("x");
    let u = Expr::mul([q(3, 4), add(&x, 2), pow(&x, -2)]);
    exact(Numerator, [u.clone()], Expr::mul([n(3), add(&x, 2)]));
    exact(Denominator, [u], Expr::mul([n(4), pow(&x, 2)]));
    let r = Expr::pow_rational(x.clone(), q(-1, 2).as_rational().unwrap().clone()).unwrap();
    exact(SmartNumerator, [r.clone()], n(1));
    exact(SmartDenominator, [r], square_root(&x));
}

#[test]
fn factors_and_content_are_extracted_without_expanding_the_core() {
    let x = var("x");
    let constant = Expr::mul([n(3), var("a")]);
    let core = Expr::mul([x.clone(), add(&x, 1)]);
    let u = Expr::mul([constant.clone(), core.clone()]);
    exact(FreeFactors, [u.clone()], constant);
    exact(NonfreeFactors, [u], core);
    let p = Expr::add([Expr::mul([n(6), x.clone()]), Expr::mul([n(9), pow(&x, 2)])]);
    let primitive = Expr::add([Expr::mul([n(2), x.clone()]), Expr::mul([n(3), pow(&x, 2)])]);
    exact(RemoveContent, [p.clone()], primitive.clone());
    assert_eq!(
        evaluate(FactorNumericGcd, [p]),
        Expr::mul([n(3), primitive])
    );
}

#[test]
fn real_roots_are_exact_without_assuming_the_sign_of_a_symbol() {
    let x = var("x");
    exact(Rt, [q(81, 16), n(2)], q(9, 4));
    exact(Rt, [n(-8), n(3)], n(-2));
    exact(Rt, [n(0), n(2)], n(0));
    exact(
        Rt,
        [Expr::mul([n(4), x.clone()]), n(2)],
        Expr::mul([n(2), square_root(&x)]),
    );
    let positive = call("exp", &x);
    exact(Rt, [pow(&positive, 2), n(2)], positive);
    let root = evaluate(Rt, [pow(&x, 2), n(2)]);
    assert!(!eq_q(&root, &x));
    assert!(eval_builtin(Rt, &[n(-1), n(2)], &Symbol::new("x")).is_none());
}

#[test]
fn expansion_exposes_polynomial_terms_and_partial_fractions() {
    let x = var("x");
    let expanded = Expr::add([
        n(1),
        Expr::mul([n(3), x.clone()]),
        Expr::mul([n(3), pow(&x, 2)]),
        pow(&x, 3),
    ]);
    assert_eq!(evaluate(ExpandToSum, [pow(&add(&x, 1), 3)]), expanded);
    let fraction = pow(&Expr::mul([x.clone(), add(&x, 1)]), -1);
    let terms = Expr::add([pow(&x, -1), Expr::mul([n(-1), pow(&add(&x, 1), -1)])]);
    let partial = evaluate(ExpandIntegrand, [fraction.clone()]);
    assert!(matches!(partial.view(), ExprView::Add(parts) if parts.len() == 2));
    assert!(eq_q(&partial, &terms), "{partial} != {terms}");
    let scaled = evaluate(ExpandIntegrand, [n(2), fraction, x]);
    assert!(matches!(scaled.view(), ExprView::Add(parts) if parts.len() == 2));
    assert!(eq_q(&scaled, &Expr::mul([n(2), terms])));

    let x = var("x");
    let powers = Expr::mul([rational_pow(&x, 1, 2), add(&x, 1), rational_pow(&x, 1, 3)]);
    let expanded = evaluate(ExpandIntegrand, [powers]);
    assert!(matches!(expanded.view(), ExprView::Add(parts) if parts.len() == 2));
    assert!(eq_q(
        &expanded,
        &Expr::add([rational_pow(&x, 5, 6), rational_pow(&x, 11, 6)])
    ));
}

#[test]
fn simplification_cancels_factors_and_preserves_a_primitive_locally() {
    let x = var("x");
    let fraction = Expr::mul([add(&pow(&x, 2), -1), pow(&add(&x, -1), -1)]);
    for builtin in [Simp, SimplifyIntegrand] {
        let value = evaluate(builtin, [fraction.clone()]);
        assert_eq!(value, add(&x, 1));
    }
    let primitive = call("log", &Expr::mul([n(2), x.clone()]));
    let result = evaluate(SimplifyAntiderivative, [primitive.clone()]);
    assert!(eq_q(
        &evaluate(DiffExpr, [result]),
        &evaluate(DiffExpr, [primitive])
    ));
}

#[test]
fn substitution_keeps_independent_terms_and_respects_source_order() {
    let x = var("x");
    let y = var("y");
    let u = add(&call("sin", &x), 7);
    exact(
        Subst,
        [u.clone(), x.clone(), y.clone()],
        add(&call("sin", &y), 7),
    );
    exact(
        Subst,
        [u, Expr::apply("Rule", [x.clone(), y.clone()])],
        add(&call("sin", &y), 7),
    );
    let old = add(&x, 1);
    let v = add(&pow(&old, 3), 5);
    exact(
        SubstFor,
        [old.clone(), v.clone(), y.clone()],
        add(&pow(&y, 3), 5),
    );
    exact(
        SubstFor,
        [n(2), old, v, y.clone()],
        Expr::mul([n(2), add(&pow(&y, 3), 5)]),
    );
}

#[test]
fn differentiation_and_derivative_division_handle_nonlinear_arguments() {
    let x = var("x");
    let x2 = pow(&x, 2);
    let u = call("sin", &x2);
    let derivative = Expr::mul([n(2), x.clone(), call("cos", &x2)]);
    exact(DiffExpr, [u.clone()], derivative.clone());
    exact(
        DerivativeDivides,
        [u.clone(), Expr::mul([var("a"), derivative])],
        var("a"),
    );
    exact(
        DerivativeDivides,
        [Expr::mul([n(2), x.clone()]), n(3)],
        q(3, 2),
    );
    exact(DerivativeDivides, [u.clone(), n(0)], n(0));
    let variable = Symbol::new("x");
    assert!(eval_builtin(DerivativeDivides, &[u, x.clone()], &variable).is_none());
    assert!(eval_builtin(DerivativeDivides, &[n(1), x], &variable).is_none());
}

#[test]
fn trig_activation_and_reduction_have_distinct_structural_effects() {
    let x = var("x");
    let sine = call("sin", &x);
    let cosine = call("cos", &x);
    let inert = evaluate(DeactivateTrig, [sine.clone()]);
    assert_eq!(inert, call("rubi::sin", &x));
    assert_eq!(evaluate(ActivateTrig, [inert.clone()]), sine);
    let expanded = evaluate(ExpandTrig, [pow(&add(&inert, 1), 2)]);
    assert!(matches!(expanded.view(), ExprView::Add(terms) if terms.len() == 3));
    let expected = Expr::add([n(1), Expr::mul([n(2), sine.clone()]), pow(&sine, 2)]);
    assert!(eq_q(&expanded, &expected), "{expanded} != {expected}");
    let reduced = evaluate(ExpandTrigReduce, [Expr::mul([sine, cosine])]);
    assert_eq!(
        reduced,
        Expr::mul([q(1, 2), call("sin", &Expr::mul([n(2), x]))])
    );
}

#[test]
fn trig_recognizers_require_consistent_arguments_and_the_requested_head() {
    let x = var("x");
    let angle = add(&Expr::mul([n(2), x.clone()]), 1);
    let sine = call("sin", &angle);
    let secant = call("sec", &angle);
    let tangent = call("tan", &angle);
    let u = add(&pow(&sine, 2), 3);
    guard(
        FunctionOfQ,
        [sine.clone(), u.clone(), x.clone(), var("True")],
        true,
    );
    guard(
        FunctionOfQ,
        [sine.clone(), Expr::add([sine.clone(), x])],
        false,
    );
    exact(FunctionOfTrig, [u.clone()], angle);
    guard(KnownSineIntegrandQ, [u], true);
    guard(KnownSineIntegrandQ, [secant.clone()], false);
    guard(KnownSecantIntegrandQ, [pow(&secant, -3)], true);
    guard(KnownSecantIntegrandQ, [sine], false);
    guard(
        KnownTrigIntegrandQ,
        [list([var("tan")]), pow(&tangent, 4)],
        true,
    );
    guard(KnownTrigIntegrandQ, [list([var("sin")]), tangent], false);
}

#[test]
fn malformed_arguments_do_not_accidentally_enable_rules() {
    let x = var("x");
    let variable = Symbol::new("x");
    guard(NeQ, [n(1)], false);
    guard(RationalQ, [], false);
    guard(IntegersQ, [], false);
    guard(LinearQ, [x.clone(), n(1)], false);
    guard(KnownTrigIntegrandQ, [n(1), x.clone()], false);
    assert!(eval_builtin(Expon, &[x.clone(), x.clone(), var("Wrong")], &variable).is_none());
    assert!(eval_builtin(ExpandToSum, &[x.clone(), n(7)], &variable).is_none());
    assert!(eval_builtin(Rt, &[x.clone(), q(3, 2)], &variable).is_none());
    assert!(eval_builtin(Rt, &[x, n(0)], &variable).is_none());
}

fn guard<const N: usize>(pred: RubiPred, args: [Expr; N], expected: bool) {
    assert_eq!(
        eval_predicate(pred, &args, &Symbol::new("x")),
        expected,
        "{pred:?} {args:?}"
    );
}

fn exact<const N: usize>(builtin: RubiBuiltin, args: [Expr; N], expected: Expr) {
    let actual = evaluate(builtin, args);
    assert!(
        eq_q(&actual, &expected),
        "{builtin:?}: {actual} != {expected}"
    );
}

fn evaluate<const N: usize>(builtin: RubiBuiltin, args: [Expr; N]) -> Expr {
    eval_builtin(builtin, &args, &Symbol::new("x"))
        .unwrap_or_else(|| panic!("{builtin:?} rejected {args:?}"))
}

fn n(value: i64) -> Expr {
    Expr::integer(value)
}

fn q(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn var(name: &str) -> Expr {
    Expr::symbol(name)
}

fn add(expr: &Expr, value: i64) -> Expr {
    Expr::add([expr.clone(), n(value)])
}

fn pow(expr: &Expr, exponent: i64) -> Expr {
    Expr::pow(expr.clone(), exponent).unwrap()
}

fn square_root(expr: &Expr) -> Expr {
    rational_pow(expr, 1, 2)
}

fn rational_pow(expr: &Expr, numerator: i64, denominator: i64) -> Expr {
    let exponent = q(numerator, denominator);
    Expr::pow_rational(expr.clone(), exponent.as_rational().unwrap().clone()).unwrap()
}

fn call(head: &str, arg: &Expr) -> Expr {
    Expr::apply(head, [arg.clone()])
}

fn list<const N: usize>(args: [Expr; N]) -> Expr {
    Expr::apply("List", args)
}
