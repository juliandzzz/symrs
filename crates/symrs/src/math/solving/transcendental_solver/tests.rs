use std::collections::BTreeMap;

use num_traits::ToPrimitive;
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView, Symbol};

use crate::math::eval_product_log_f64;

use super::{
    SetDomain, SymbolicSet, TranscendentalSolveError, solve_transcendental,
    solve_transcendental_with_assumptions,
};

#[test]
fn lambert_real_branches_and_branch_point() {
    let x = Expr::symbol("x");
    let exponential_product = Expr::mul([x.clone(), call("exp", x.clone())]);
    let two = equation(exponential_product.clone(), rational(-1, 4));
    assert_roots(&two, 2, |x| x * x.exp() + 0.25);
    let impossible = equation(exponential_product.clone(), rational(-2, 5));
    assert_eq!(solve(&impossible), SymbolicSet::Empty);
    let branch_point = Expr::mul([Expr::integer(-1), call("exp", Expr::integer(-1))]);
    assert_eq!(
        solve(&equation(exponential_product, branch_point)),
        SymbolicSet::finite([Expr::integer(-1)])
    );

    let mixed = equation(
        Expr::add([
            call("exp", x.clone()),
            Expr::mul([Expr::integer(-3), x.clone()]),
        ]),
        Expr::integer(0),
    );
    assert_roots(&mixed, 2, |x| x.exp() - 3.0 * x);
    let shifted = equation(
        Expr::add([
            call("ln", Expr::add([x.clone(), Expr::integer(2)])),
            Expr::mul([Expr::integer(-1), x.clone()]),
        ]),
        Expr::integer(2),
    );
    assert_roots(&shifted, 0, |_| unreachable!());
    let shifted = equation(
        Expr::add([
            call("ln", Expr::add([x.clone(), Expr::integer(2)])),
            Expr::mul([Expr::integer(-1), x.clone()]),
        ]),
        Expr::integer(0),
    );
    assert_roots(&shifted, 2, |x| (x + 2.0).ln() - x);
    let logarithm_product = equation(
        Expr::mul([x.clone(), call("log", x.clone())]),
        rational(-1, 4),
    );
    assert_roots(&logarithm_product, 2, |x| x * x.ln() + 0.25);
    let power = Expr::apply("Power", [x.clone(), x]);
    assert_roots(&equation(power.clone(), rational(3, 4)), 2, |x| {
        x.powf(x) - 0.75
    });
    assert_eq!(solve(&equation(power, rational(1, 2))), SymbolicSet::Empty);
}

#[test]
fn exponential_and_logarithm_substitutions_keep_only_real_domain() {
    let x = Expr::symbol("x");
    let exponential = Expr::add([
        call("exp", Expr::mul([Expr::integer(2), x.clone()])),
        Expr::mul([Expr::integer(-5), call("exp", x.clone())]),
        Expr::integer(6),
    ]);
    assert_roots(&exponential, 2, |x| (2.0 * x).exp() - 5.0 * x.exp() + 6.0);
    let no_real = Expr::add([power(call("exp", x.clone()), 2), Expr::integer(2)]);
    assert_eq!(solve(&no_real), SymbolicSet::Empty);
    let no_positive = Expr::add([power(call("exp", x.clone()), 2), call("exp", x.clone())]);
    assert_eq!(solve(&no_positive), SymbolicSet::Empty);
    let logarithm = power(call("log", Expr::add([Expr::integer(2), x.clone()])), 2);
    assert_roots(&equation(logarithm, Expr::integer(4)), 2, |x| {
        (x + 2.0).ln().powi(2) - 4.0
    });
    let log_sum = Expr::add([
        call("ln", x.clone()),
        call("ln", Expr::add([x.clone(), Expr::integer(1)])),
    ]);
    assert_roots(&log_sum, 1, |x| x.ln() + (x + 1.0).ln());
    assert_roots(&equation(log_sum, Expr::integer(1)), 1, |x| {
        x.ln() + (x + 1.0).ln() - 1.0
    });
    let exponential_equality = equation(
        Expr::apply(
            "Power",
            [Expr::integer(2), Expr::add([x.clone(), Expr::integer(1)])],
        ),
        Expr::apply("Power", [Expr::integer(3), x]),
    );
    assert_roots(&exponential_equality, 1, |x| {
        2.0_f64.powf(x + 1.0) - 3.0_f64.powf(x)
    });
}

#[test]
fn positive_base_powers_support_quartic_exponents() {
    let x = Expr::symbol("x");
    let exponent = Expr::mul([Expr::integer(4), power(x.clone(), 2)]);
    let equation = equation(
        Expr::apply("Power", [Expr::integer(2), power(x, 4)]),
        Expr::apply("Power", [Expr::integer(2), exponent]),
    );
    assert_roots(&equation, 3, |x| {
        2.0_f64.powf(x.powi(4)) - 2.0_f64.powf(4.0 * x.powi(2))
    });
}

#[test]
fn integer_images_cover_linear_phase_and_polynomial_families() {
    let x = Expr::symbol("x");
    let line = Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(1)]);
    let sine = equation(call("sin", line.clone()), rational(1, 2));
    assert_images(&sine, 2, |x| (2.0 * x + 1.0).sin() - 0.5);
    let cosine = equation(call("cos", line.clone()), Expr::integer(-1));
    assert_images(&cosine, 1, |x| (2.0 * x + 1.0).cos() + 1.0);
    let tangent = equation(call("tan", line), Expr::integer(2));
    assert_images(&tangent, 1, |x| (2.0 * x + 1.0).tan() - 2.0);
    let phase = equation(
        Expr::add([call("sin", x.clone()), call("cos", x.clone())]),
        Expr::integer(1),
    );
    assert_images(&phase, 2, |x| x.sin() + x.cos() - 1.0);
    let trig_polynomial = equation(power(call("sin", x.clone()), 2), rational(1, 4));
    assert_images(&trig_polynomial, 4, |x| x.sin().powi(2) - 0.25);
    assert_eq!(
        solve(&equation(call("cos", x), Expr::integer(2))),
        SymbolicSet::Empty
    );
}

#[test]
fn hyperbolic_ranges_and_inversion() {
    let x = Expr::symbol("x");
    assert_roots(
        &equation(call("sinh", x.clone()), Expr::integer(-2)),
        1,
        |x| x.sinh() + 2.0,
    );
    assert_roots(
        &equation(call("cosh", x.clone()), Expr::integer(2)),
        2,
        |x| x.cosh() - 2.0,
    );
    assert_roots(&equation(call("tanh", x.clone()), rational(1, 2)), 1, |x| {
        x.tanh() - 0.5
    });
    assert_eq!(
        solve(&equation(call("cosh", x.clone()), Expr::integer(0))),
        SymbolicSet::Empty
    );
    assert_eq!(
        solve(&equation(call("tanh", x), Expr::integer(1))),
        SymbolicSet::Empty
    );
}

#[test]
fn domain_guards_survive_equation_cancellation() {
    let x = Expr::symbol("x");
    let zero = Expr::integer(0);
    let positive_domain = solve(&equation(call("ln", x.clone()), call("ln", x.clone())));
    assert_eq!(positive_domain.contains(&zero), Some(false));
    assert_eq!(positive_domain.contains(&Expr::integer(1)), Some(true));
    let tangent = call("tan", x.clone());
    let tangent_domain = solve(&equation(tangent.clone(), tangent));
    assert_eq!(tangent_domain.contains(&zero), Some(true));
    let pole = Expr::mul([rational(1, 2), Expr::exact_constant(ExactConstant::Pi)]);
    assert_eq!(tangent_domain.contains(&pole), Some(false));
    let forbidden = x
        .clone()
        .with_domain_condition(DomainCondition::NonZero(x.clone()));
    assert_eq!(solve(&forbidden), SymbolicSet::Empty);
    assert_eq!(
        solve(&equation(
            Expr::add([call("ln", x.clone()), x.clone()]),
            call("ln", x)
        )),
        SymbolicSet::Empty
    );
    assert_eq!(
        solve_transcendental(&Expr::apply("unknown", [zero]), &Symbol::new("x")),
        Err(TranscendentalSolveError::UnsupportedEquation)
    );
}

#[test]
fn set_operations_decide_exact_rational_and_integer_membership() {
    let x = Expr::symbol("x");
    let n = Symbol::new("n");
    let image = SymbolicSet::ImageSet {
        param: n,
        expr: Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(2), Expr::symbol("n")]),
        ]),
        domain: SetDomain::Integers,
    };
    assert_eq!(image.contains(&Expr::integer(3)), Some(true));
    assert_eq!(image.contains(&Expr::integer(2)), Some(false));
    assert_eq!(image.contains(&x), None);
    let interval = SymbolicSet::Interval {
        lower: Some(Expr::integer(1)),
        upper: Some(Expr::integer(3)),
        left_open: false,
        right_open: true,
    };
    let points = SymbolicSet::finite([Expr::integer(0), Expr::integer(2), Expr::integer(3)]);
    assert_eq!(
        interval.clone().intersection(points.clone()),
        SymbolicSet::finite([Expr::integer(2)])
    );
    assert_eq!(
        interval
            .clone()
            .union(points.clone())
            .contains(&Expr::integer(3)),
        Some(true)
    );
    assert_eq!(
        interval.complement(points).contains(&Expr::integer(2)),
        Some(false)
    );
    assert_eq!(
        solve(&call("sin", x)).contains(&Expr::exact_constant(ExactConstant::Pi)),
        Some(true)
    );
}

fn solve(expr: &Expr) -> SymbolicSet {
    solve_transcendental(expr, &Symbol::new("x")).unwrap_or_else(|error| panic!("{expr}: {error}"))
}

fn assert_roots(equation: &Expr, expected_count: usize, residual: impl Fn(f64) -> f64) {
    let solution = solve(equation);
    if expected_count == 0 {
        assert_eq!(solution, SymbolicSet::Empty);
        return;
    }
    let SymbolicSet::Finite(roots) = solution else {
        panic!("expected finite set: {solution:?}");
    };
    assert_eq!(roots.len(), expected_count, "{equation}");
    for root in roots {
        let value = eval(&root, &BTreeMap::new());
        assert!(
            residual(value).abs() < 1e-10,
            "{equation}: {root} evaluated to {value}"
        );
    }
}

fn assert_images(equation: &Expr, expected_count: usize, residual: impl Fn(f64) -> f64) {
    let solution = solve(equation);
    let images = if let SymbolicSet::Union(images) = solution {
        images
    } else {
        vec![solution]
    };
    assert_eq!(images.len(), expected_count, "{equation}");
    for image in images {
        let SymbolicSet::ImageSet {
            param,
            expr,
            domain: SetDomain::Integers,
        } = image
        else {
            panic!("expected integer image: {image:?}");
        };
        for n in -2..=2 {
            let value = eval(&expr, &BTreeMap::from([(param.clone(), f64::from(n))]));
            assert!(
                residual(value).abs() < 1e-10,
                "{equation}: {expr} evaluated to {value}"
            );
        }
    }
}

fn call(name: &str, arg: Expr) -> Expr {
    Expr::apply(name, [arg])
}
fn equation(left: Expr, right: Expr) -> Expr {
    Expr::apply("Eq", [left, right])
}
fn power(base: Expr, exponent: u32) -> Expr {
    Expr::pow(base, exponent).unwrap()
}
fn rational(numerator: i32, denominator: i32) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn eval(expr: &Expr, values: &BTreeMap<Symbol, f64>) -> f64 {
    let evaluate = |expr| eval(expr, values);
    match expr.view() {
        ExprView::Rational(r) => r.to_f64().unwrap(),
        ExprView::Symbol(s) => values[s],
        ExprView::Add(terms) => terms.iter().map(evaluate).sum(),
        ExprView::Mul(factors) => factors.iter().map(evaluate).product(),
        ExprView::Pow { base, exponent } => evaluate(base).powi(exponent.to_i32().unwrap()),
        ExprView::RationalPow { base, exponent } => evaluate(base).powf(exponent.to_f64().unwrap()),
        ExprView::Function { function, args } => match (function.name(), args) {
            ("Pi", []) => std::f64::consts::PI,
            ("exp", [x]) => evaluate(x).exp(),
            ("log", [x]) => evaluate(x).ln(),
            ("ArcSin", [x]) => evaluate(x).asin(),
            ("ArcCos", [x]) => evaluate(x).acos(),
            ("ArcTan", [x]) => evaluate(x).atan(),
            ("atan2", [y, x]) => evaluate(y).atan2(evaluate(x)),
            ("ArcSinh", [x]) => evaluate(x).asinh(),
            ("ArcCosh", [x]) => evaluate(x).acosh(),
            ("principal_power", [base, exponent]) => evaluate(base).powf(evaluate(exponent)),
            ("ProductLog", [x]) => eval_product_log_f64(evaluate(x)).unwrap(),
            ("ProductLog", [_branch, x]) => {
                let target = evaluate(x);
                let (mut lo, mut hi) = (-1024.0_f64, -1.0_f64);
                for _ in 0..96 {
                    let mid = f64::midpoint(lo, hi);
                    if mid * mid.exp() > target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                f64::midpoint(lo, hi)
            }
            _ => panic!("unrecognized result: {expr}"),
        },
    }
}

#[test]
fn solves_parametric_and_concrete_radical_equations_with_domain_filtering() {
    let x = Expr::symbol("x");
    let d = Expr::symbol("D");
    let lam = Expr::symbol("lam");
    let alpha = Expr::symbol("alpha");
    let s = Expr::symbol("s");
    let x_sym = Symbol::new("x");

    // Parametric: (lam/alpha) * x / sqrt(1 - x^2 / D^2) = s
    let inner = Expr::add([
        Expr::integer(1),
        Expr::mul([
            Expr::integer(-1),
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::pow(d.clone(), -2).unwrap(),
        ]),
    ]);
    let lhs = Expr::mul([
        lam.clone(),
        Expr::pow(alpha.clone(), -1).unwrap(),
        x.clone(),
        Expr::pow_rational(inner, num_rational::BigRational::new((-1).into(), 2.into())).unwrap(),
    ]);
    let eq = Expr::apply("Eq", [lhs, s.clone()]);
    let SymbolicSet::Finite(roots) = solve_transcendental(&eq, &x_sym).unwrap() else {
        panic!("expected finite parametric roots");
    };
    assert_eq!(roots.len(), 2);

    // With positive parameter assumptions, only the positive root survives.
    let mut positive_params = crate::math::Assumptions::new();
    for sym in [&d, &lam, &alpha, &s] {
        positive_params
            .assume(crate::math::Predicate::positive(sym.clone()), true)
            .unwrap();
    }
    let SymbolicSet::Finite(pos_roots) =
        solve_transcendental_with_assumptions(&eq, &x_sym, &positive_params).unwrap()
    else {
        panic!("expected single positive root under positive assumptions");
    };
    assert_eq!(pos_roots.len(), 1, "pos_roots = {pos_roots:?}");

    // Concrete radical equations: valid vs extraneous roots.
    let sqrt_x_plus_1 = Expr::pow_rational(
        Expr::add([x.clone(), Expr::integer(1)]),
        num_rational::BigRational::new(1.into(), 2.into()),
    )
    .unwrap();
    assert_eq!(
        solve_transcendental(
            &Expr::add([sqrt_x_plus_1.clone(), Expr::integer(-2)]),
            &x_sym
        )
        .unwrap(),
        SymbolicSet::finite([Expr::integer(3)]),
    );
    assert_eq!(
        solve_transcendental(&Expr::add([sqrt_x_plus_1, Expr::integer(1)]), &x_sym).unwrap(),
        SymbolicSet::Empty,
    );

    // Two square roots: sqrt(x) + sqrt(x + 3) = 3 -> x = 1; = 1 -> empty.
    let half = num_rational::BigRational::new(1.into(), 2.into());
    let sum_roots = Expr::add([
        Expr::pow_rational(x.clone(), half.clone()).unwrap(),
        Expr::pow_rational(Expr::add([x, Expr::integer(3)]), half).unwrap(),
    ]);
    assert_eq!(
        solve_transcendental(&Expr::add([sum_roots.clone(), Expr::integer(-3)]), &x_sym).unwrap(),
        SymbolicSet::finite([Expr::integer(1)]),
    );
    assert_eq!(
        solve_transcendental(&Expr::add([sum_roots, Expr::integer(-1)]), &x_sym).unwrap(),
        SymbolicSet::Empty,
    );
}

#[test]
fn solves_nested_reciprocal_sqrt_form_directly() {
    let x = Expr::symbol("x");
    let d = Expr::symbol("D");
    let lam = Expr::symbol("lam");
    let alpha = Expr::symbol("alpha");
    let s = Expr::symbol("s");
    let inner = Expr::add([
        Expr::integer(1),
        Expr::mul([
            Expr::integer(-1),
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::pow(Expr::pow(d, 2).unwrap(), -1).unwrap(),
        ]),
    ]);
    let sqrt_inner =
        Expr::pow_rational(inner, num_rational::BigRational::new(1.into(), 2.into())).unwrap();
    let lhs = Expr::mul([
        lam,
        Expr::pow(alpha, -1).unwrap(),
        x,
        Expr::pow(sqrt_inner, -1).unwrap(),
    ]);
    let residual = Expr::add([lhs, Expr::mul([Expr::integer(-1), s])]);
    let res = solve_transcendental(&residual, &Symbol::new("x"));
    assert!(res.is_ok(), "failed on nested reciprocal sqrt: {res:?}");
}
