use num_traits::{ToPrimitive, Zero};
use symrs::math::GaussianRational;
use symrs::math::higher_order_ode::{solve_nth_order_constant_ode, solve_ode_power_series};
use symrs::math::recurrence_solver::{
    RecurrenceSolveError, rsolve_first_order_rational, rsolve_linear_constant,
};
use symrs::math::transcendental_solver::{SetDomain, SymbolicSet, solve_transcendental};
use symrs::math::univariate::UniPolynomial;
use symrs::{Expr, ExprView, RationalFunction, Symbol, differentiate};

#[test]
fn lambert_real_branches_substitute_into_original_equations() {
    let x = Expr::symbol("x");
    let exp = call("exp", x.clone());
    let log = call("ln", x.clone());
    let cases = [
        (sub(Expr::add([exp.clone(), mul(2, &x)]), int(1)), 1),
        (sub(Expr::add([exp.clone(), mul(-2, &x)]), int(2)), 2),
        (sub(Expr::mul([x.clone(), exp]), fraction(-1, 5)), 2),
        (sub(Expr::apply("Power", [x.clone(), x.clone()]), int(4)), 1),
        (
            sub(Expr::apply("Power", [x.clone(), x.clone()]), fraction(4, 5)),
            2,
        ),
        (sub(Expr::mul([x.clone(), log]), fraction(-1, 5)), 2),
        (
            sub(
                Expr::add([
                    mul(2, &call("ln", Expr::add([mul(3, &x), int(1)]))),
                    x.clone(),
                ]),
                int(1),
            ),
            1,
        ),
    ];
    for (equation, count) in cases {
        let solutions = finite_roots(&equation, &x, count);
        assert!(solutions.iter().all(|solution| {
            solution.without_conditions().subexprs().any(|node| {
                matches!(node.view(), ExprView::Function { function, .. } if function.name() == "ProductLog")
            })
        }));
    }
}

#[test]
fn exponential_and_logarithmic_substitutions_preserve_real_domains() {
    let x = Expr::symbol("x");
    let exp = call("exp", x.clone());
    let log = call("ln", Expr::add([mul(2, &x), int(3)]));
    let cases = [
        (
            sub(
                Expr::apply("Power", [int(2), Expr::add([x.clone(), int(1)])]),
                Expr::apply("Power", [int(4), x.clone()]),
            ),
            1,
        ),
        (Expr::add([pow(&exp, 2), mul(-5, &exp), int(6)]), 2),
        (sub(pow(&log, 2), int(1)), 2),
        (
            sub(
                Expr::add([
                    call("ln", x.clone()),
                    call("ln", Expr::add([x.clone(), int(1)])),
                ]),
                int(1),
            ),
            1,
        ),
    ];
    for (equation, count) in cases {
        finite_roots(&equation, &x, count);
    }
}

#[test]
fn trigonometric_families_repeat_and_satisfy_each_equation() {
    let x = Expr::symbol("x");
    let argument = Expr::add([mul(2, &x), int(1)]);
    let sin_x = call("sin", x.clone());
    let cos_x = call("cos", x.clone());
    let cases = [
        (sub(call("sin", argument.clone()), fraction(1, 2)), 2),
        (sub(call("cos", argument.clone()), fraction(-1, 3)), 2),
        (sub(call("tan", argument), int(2)), 1),
        (sub(Expr::add([mul(3, &sin_x), mul(4, &cos_x)]), int(2)), 2),
        (sub(pow(&sin_x, 2), fraction(1, 4)), 4),
    ];
    let var = x.as_symbol().unwrap();
    for (equation, families) in cases {
        let solution = solve_transcendental(&equation, var).unwrap();
        let sets = match &solution {
            SymbolicSet::Union(sets) => sets.as_slice(),
            _ => std::slice::from_ref(&solution),
        };
        assert_eq!(sets.len(), families, "{equation} -> {solution:?}");
        for family in sets {
            let SymbolicSet::ImageSet {
                param,
                expr,
                domain: SetDomain::Integers,
            } = family
            else {
                panic!("expected an integer image, got {family:?}")
            };
            for k in -3..=3 {
                let root = evaluate(expr, &[(param.clone(), f64::from(k))]);
                close(evaluate(&equation, &[(var.clone(), root)]), 0.0, 1e-10);
            }
            assert_ne!(
                evaluate(expr, &[(param.clone(), 0.0)]),
                evaluate(expr, &[(param.clone(), 1.0)])
            );
        }
    }
    assert_eq!(
        solve_transcendental(&sub(sin_x, int(2)), var).unwrap(),
        SymbolicSet::Empty
    );
}

#[test]
fn hyperbolic_solutions_are_real_and_nonperiodic() {
    let x = Expr::symbol("x");
    for (head, value, count) in [
        ("sinh", int(-3), 1),
        ("cosh", int(2), 2),
        ("tanh", fraction(2, 3), 1),
    ] {
        finite_roots(
            &sub(call(head, Expr::add([mul(2, &x), int(-1)])), value),
            &x,
            count,
        );
    }
    assert_eq!(
        solve_transcendental(
            &sub(call("cosh", x.clone()), fraction(1, 2)),
            x.as_symbol().unwrap()
        )
        .unwrap(),
        SymbolicSet::Empty
    );
}

#[test]
fn symbolic_sets_handle_interval_boundaries_and_finite_intersection() {
    let interval = SymbolicSet::Interval {
        lower: Some(int(0)),
        upper: Some(int(3)),
        left_open: true,
        right_open: false,
    };
    assert_eq!(interval.contains(&int(0)), Some(false));
    assert_eq!(interval.contains(&int(3)), Some(true));
    let finite = SymbolicSet::Finite(vec![int(0), int(2), int(4)]);
    let intersection = interval.clone().intersection(finite.clone());
    let difference = interval.clone().complement(finite.clone());
    assert_eq!(difference.contains(&int(2)), Some(false));
    assert_eq!(difference.contains(&int(3)), Some(true));
    let union = interval.union(finite);
    assert_eq!(intersection.contains(&int(2)), Some(true));
    assert_eq!(intersection.contains(&int(4)), Some(false));
    assert_eq!(union.contains(&int(0)), Some(true));
    assert_eq!(union.contains(&int(4)), Some(true));
    assert_eq!(union.contains(&int(5)), Some(false));
}

#[test]
fn high_order_ode_residual_cancels_for_repeated_roots_and_resonant_forcing() {
    let x = Expr::symbol("x");
    let var = x.as_symbol().unwrap();
    let coefficients = [4, -8, 5, -2, 1].map(int);
    let forcing = Expr::add([call("exp", x.clone()), call("sin", mul(2, &x)), pow(&x, 2)]);
    let solution =
        solve_nth_order_constant_ode(&coefficients, &forcing, &Symbol::new("y"), var).unwrap();
    assert_eq!(solution.homogeneous_basis().len(), 4);
    assert_eq!(solution.integration_constants().len(), 4);
    for basis in solution.homogeneous_basis() {
        verify_ode_samples(&ode_residual(&coefficients, basis, &int(0), var), var, &[]);
    }
    verify_ode_samples(
        &ode_residual(&coefficients, solution.particular_solution(), &forcing, var),
        var,
        &[],
    );
    let constants: Vec<_> = solution
        .integration_constants()
        .iter()
        .cloned()
        .zip([2.0, -3.0, 0.25, 1.5])
        .collect();
    verify_ode_samples(
        &ode_residual(&coefficients, solution.expression(), &forcing, var),
        var,
        &constants,
    );
}

#[test]
fn arbitrary_order_ode_substitutes_for_five_repeated_roots() {
    let x = Expr::symbol("x");
    let var = x.as_symbol().unwrap();
    let coefficients = [-32, 80, -80, 40, -10, 1].map(int);
    let forcing = call("exp", mul(2, &x));
    let solution =
        solve_nth_order_constant_ode(&coefficients, &forcing, &Symbol::new("y"), var).unwrap();
    assert_eq!(solution.homogeneous_basis().len(), 5);
    for basis in solution.homogeneous_basis() {
        verify_ode_samples(&ode_residual(&coefficients, basis, &int(0), var), var, &[]);
    }
    verify_ode_samples(
        &ode_residual(&coefficients, solution.particular_solution(), &forcing, var),
        var,
        &[],
    );
}

#[test]
fn ordinary_series_have_exact_airy_legendre_and_hermite_residual_orders() {
    let x = Expr::symbol("x");
    let var = x.as_symbol().unwrap();
    let cases = [
        ([mul(-1, &x), int(0), int(1)], int(1)),
        ([int(6), mul(-2, &x), sub(int(1), pow(&x, 2))], int(0)),
        ([int(8), mul(-2, &x), int(1)], int(0)),
    ];
    for (coefficients, center) in cases {
        let order = 12;
        let solution = solve_ode_power_series(&coefficients, var, &center, order).unwrap();
        assert_eq!(solution.base_exponents(), &[int(0), int(1)]);
        assert_eq!(solution.basis().len(), 2);
        for basis in solution.basis() {
            let residual = ode_residual(&coefficients, basis, &int(0), var);
            let local = Expr::add([x.clone(), center.clone()]);
            let shifted =
                symrs::substitute(&residual, &[(x.clone(), local)].into_iter().collect()).unwrap();
            let rational = RationalFunction::from_expr_algebraic(&shifted).unwrap();
            let polynomial =
                UniPolynomial::from_polynomial(rational.numerator(), var, 100).unwrap();
            assert!(
                (0..order - 2).all(|j| polynomial.coefficient(j).is_zero()),
                "residual {shifted}"
            );
        }
    }
}

#[test]
fn frobenius_series_cover_fractional_and_both_logarithmic_resonances() {
    let x = Expr::symbol("x");
    let var = x.as_symbol().unwrap();
    let x2 = pow(&x, 2);
    for (offset, expected, logarithmic) in [
        (fraction(1, 9), [fraction(-1, 3), fraction(1, 3)], false),
        (int(0), [int(0), int(0)], true),
        (int(1), [int(-1), int(1)], true),
    ] {
        let coefficients = [sub(x2.clone(), offset), x.clone(), x2.clone()];
        let solution = solve_ode_power_series(&coefficients, var, &int(0), 16).unwrap();
        assert_eq!(solution.basis().len(), 2);
        for exponent in &expected {
            assert!(solution.base_exponents().contains(exponent));
        }
        let has_log = solution.basis().iter().any(|basis| {
            basis.without_conditions().subexprs().any(|node| {
                matches!(node.view(), ExprView::Function { function, .. } if matches!(function.name(), "log" | "ln"))
            })
        });
        assert_eq!(has_log, logarithmic);
        for basis in solution.basis() {
            let residual = ode_residual(&coefficients, basis, &int(0), var);
            for point in [0.0625, 0.125, 0.25] {
                close(evaluate(&residual, &[(var.clone(), point)]), 0.0, 1e-10);
            }
        }
    }
}

#[test]
fn fibonacci_and_tribonacci_fit_exact_nonconsecutive_initial_values() {
    let n = Symbol::new("n");
    let fibonacci = rsolve_linear_constant(
        &[-1, -1, 1].map(int),
        &int(0),
        &n,
        &[(0, int(0)), (3, int(2))],
    )
    .unwrap();
    assert!(fibonacci.arbitrary_constants().is_empty());
    assert_eq!(fibonacci.value_at(-1).unwrap(), int(1));
    assert_eq!(fibonacci.value_at(10).unwrap(), int(55));
    verify_recurrence(&[-1, -1, 1], |k| fibonacci.value_at(k).unwrap(), |_| int(0));
    for k in 0..=10 {
        close(
            evaluate(fibonacci.expression(), &[(n.clone(), f64::from(k))]),
            fibonacci
                .value_at(i64::from(k))
                .unwrap()
                .as_rational()
                .unwrap()
                .to_f64()
                .unwrap(),
            1e-10,
        );
    }
    let tribonacci = rsolve_linear_constant(
        &[-1, -1, -1, 1].map(int),
        &int(0),
        &n,
        &[(0, int(0)), (4, int(2)), (5, int(4))],
    )
    .unwrap();
    assert_eq!(tribonacci.value_at(10).unwrap(), int(81));
    verify_recurrence(
        &[-1, -1, -1, 1],
        |k| tribonacci.value_at(k).unwrap(),
        |_| int(0),
    );
}

#[test]
fn recurrence_resonance_repeated_complex_roots_and_zero_roots_are_exact() {
    let n = Expr::symbol("n");
    let var = n.as_symbol().unwrap();
    let doubling = Expr::apply("Power", [int(2), n.clone()]);
    let forcing = Expr::add([Expr::mul([n.clone(), doubling]), pow(&n, 2)]);
    let repeated = rsolve_linear_constant(
        &[4, -4, 1].map(int),
        &forcing,
        var,
        &[(0, int(0)), (1, int(1))],
    )
    .unwrap();
    verify_recurrence(
        &[4, -4, 1],
        |k| repeated.value_at(k).unwrap(),
        |k| int(k * (1_i64 << k) + k * k),
    );
    for k in 0..=10 {
        let value = repeated.value_at(i64::from(k)).unwrap();
        close(
            evaluate(repeated.expression(), &[(var.clone(), f64::from(k))]),
            value.as_rational().unwrap().to_f64().unwrap(),
            1e-8,
        );
    }
    let complex = rsolve_linear_constant(
        &[1, 0, 2, 0, 1].map(int),
        &int(0),
        var,
        &[(0, int(1)), (1, int(0)), (2, int(-3)), (3, int(0))],
    )
    .unwrap();
    assert_eq!(complex.value_at(8).unwrap(), int(9));
    verify_recurrence(
        &[1, 0, 2, 0, 1],
        |k| complex.value_at(k).unwrap(),
        |_| int(0),
    );
    for index in 0..=10 {
        let value = evaluate_gaussian(complex.expression(), var, index);
        assert_eq!(
            value.as_rational(),
            complex.value_at(index).unwrap().as_rational()
        );
    }
    let zero = rsolve_linear_constant(
        &[0, 0, -2, 1].map(int),
        &int(0),
        var,
        &[(0, int(9)), (1, int(3)), (2, int(2))],
    )
    .unwrap();
    assert_eq!(zero.value_at(5).unwrap(), int(16));
    assert!(matches!(
        zero.value_at(-1),
        Err(RecurrenceSolveError::NegativeIndex)
    ));
    verify_recurrence(&[0, 0, -2, 1], |k| zero.value_at(k).unwrap(), |_| int(0));
    for k in 0..=10 {
        close(
            evaluate(zero.expression(), &[(var.clone(), f64::from(k))]),
            zero.value_at(i64::from(k))
                .unwrap()
                .as_rational()
                .unwrap()
                .to_f64()
                .unwrap(),
            1e-10,
        );
    }
}

#[test]
fn consistent_partial_initial_data_keep_free_values_and_reject_conflicts() {
    let n = Symbol::new("n");
    let coeffs = [-1, -1, 1].map(int);
    let partial = rsolve_linear_constant(&coeffs, &int(0), &n, &[(1, int(3))]).unwrap();
    assert_eq!(partial.arbitrary_constants().len(), 1);
    assert_eq!(partial.value_at(1).unwrap(), int(3));
    verify_recurrence(&[-1, -1, 1], |k| partial.value_at(k).unwrap(), |_| int(0));
    assert!(matches!(
        rsolve_linear_constant(&coeffs, &int(0), &n, &[(1, int(3)), (1, int(4))]),
        Err(RecurrenceSolveError::InconsistentInitialConditions)
    ));
}

#[test]
fn continuous_exponential_forcing_is_verified_at_integer_indices() {
    let n = Expr::symbol("n");
    let var = n.as_symbol().unwrap();
    let solution = rsolve_linear_constant(
        &[-2, 1].map(int),
        &call("exp", n.clone()),
        var,
        &[(0, int(2))],
    )
    .unwrap();
    let at = |index: i32| evaluate(solution.expression(), &[(var.clone(), f64::from(index))]);
    close(at(0), 2.0, 1e-12);
    for index in 0..=10 {
        let represented = evaluate(&solution.value_at(i64::from(index)).unwrap(), &[]);
        close(at(index), represented, 1e-9);
        close(
            at(index + 1) - 2.0 * at(index),
            f64::from(index).exp(),
            1e-9,
        );
    }
}

#[test]
fn rational_recurrences_use_gosper_or_exact_products_across_zero_ratios() {
    let n = Expr::symbol("n");
    let var = n.as_symbol().unwrap();
    let rational = rsolve_first_order_rational(&int(1), &int(-2), &n, var, Some(&int(3))).unwrap();
    assert!(rational.uses_gosper());
    assert_eq!(rational.value_at(2).unwrap(), int(13));
    verify_recurrence(&[-2, 1], |k| rational.value_at(k as u64).unwrap(), int);

    let factorial = rsolve_first_order_rational(
        &int(1),
        &sub(int(-1), n.clone()),
        &int(0),
        var,
        Some(&int(1)),
    )
    .unwrap();
    assert_eq!(factorial.value_at(10).unwrap(), int(3_628_800));
    let zero_ratio =
        rsolve_first_order_rational(&int(1), &mul(-1, &n), &int(1), var, Some(&int(8))).unwrap();
    assert_eq!(zero_ratio.value_at(1).unwrap(), int(1));
    let telescope_with_zero_ratio = rsolve_first_order_rational(
        &Expr::add([n.clone(), int(1)]),
        &mul(-1, &n),
        &int(1),
        var,
        Some(&int(8)),
    )
    .unwrap();
    assert!(telescope_with_zero_ratio.uses_gosper());
    let harmonic = rsolve_first_order_rational(
        &int(1),
        &int(-1),
        &pow(&Expr::add([n.clone(), int(1)]), -1),
        var,
        Some(&int(0)),
    )
    .unwrap();
    assert!(!harmonic.uses_gosper());
    for k in 0..=10 {
        let k64 = i64::from(k);
        let at = |s: &symrs::math::recurrence_solver::FirstOrderRecurrenceSolution, j| {
            s.value_at(j).unwrap()
        };
        let i = k as u64;
        assert_eq!(at(&factorial, i + 1), mul(k64 + 1, &at(&factorial, i)));
        assert_eq!(
            at(&zero_ratio, i + 1),
            Expr::add([mul(k64, &at(&zero_ratio, i)), int(1)])
        );
        assert_eq!(
            sub(at(&harmonic, i + 1), at(&harmonic, i)),
            fraction(1, k64 + 1)
        );
        assert_eq!(
            sub(
                mul(k64 + 1, &at(&telescope_with_zero_ratio, i + 1)),
                mul(k64, &at(&telescope_with_zero_ratio, i))
            ),
            int(1),
        );
        for solution in [
            &rational,
            &factorial,
            &zero_ratio,
            &harmonic,
            &telescope_with_zero_ratio,
        ] {
            let actual = at(solution, i);
            close(
                evaluate(solution.expression(), &[(var.clone(), f64::from(k))]),
                actual.as_rational().unwrap().to_f64().unwrap(),
                1e-8,
            );
        }
    }
    let canceled = Expr::mul([n.clone(), pow(&n, -1)]);
    let singular =
        rsolve_first_order_rational(&canceled, &int(-1), &int(0), var, Some(&int(2))).unwrap();
    assert_eq!(singular.value_at(0).unwrap(), int(2));
    assert!(matches!(
        singular.value_at(1),
        Err(RecurrenceSolveError::SingularIndex(0))
    ));
}

fn finite_roots(equation: &Expr, x: &Expr, count: usize) -> Vec<Expr> {
    let var = x.as_symbol().unwrap();
    let result = solve_transcendental(equation, var).unwrap();
    let SymbolicSet::Finite(roots) = result else {
        panic!("{equation} -> {result:?}")
    };
    assert_eq!(roots.len(), count, "{equation} -> {roots:?}");
    for root in &roots {
        let value = evaluate(root, &[]);
        close(evaluate(equation, &[(var.clone(), value)]), 0.0, 1e-10);
    }
    roots
}

fn ode_residual(coeffs: &[Expr], solution: &Expr, forcing: &Expr, var: &Symbol) -> Expr {
    let mut derivative = solution.clone();
    let mut terms = Vec::with_capacity(coeffs.len());
    for (i, coefficient) in coeffs.iter().enumerate() {
        terms.push(Expr::mul([coefficient.clone(), derivative.clone()]));
        if i + 1 < coeffs.len() {
            derivative = differentiate(&derivative, var).unwrap();
        }
    }
    sub(Expr::add(terms), forcing.clone())
}

fn verify_ode_samples(residual: &Expr, var: &Symbol, constants: &[(Symbol, f64)]) {
    for point in [-0.5, 0.0, 0.25, 0.8] {
        let mut bindings = constants.to_vec();
        bindings.push((var.clone(), point));
        close(evaluate(residual, &bindings), 0.0, 1e-8);
    }
}

fn verify_recurrence(
    coefficients: &[i64],
    value: impl Fn(i64) -> Expr,
    forcing: impl Fn(i64) -> Expr,
) {
    for k in 0..=10 {
        let residual = sub(
            Expr::add(
                coefficients
                    .iter()
                    .enumerate()
                    .map(|(shift, &c)| mul(c, &value(k + shift as i64))),
            ),
            forcing(k),
        );
        let rational = RationalFunction::from_expr_algebraic(&residual).unwrap();
        assert!(
            rational.is_zero(),
            "exact residual at index {k}: {residual}"
        );
    }
}

fn int(value: i64) -> Expr {
    Expr::integer(value)
}
fn fraction(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}
fn mul(value: i64, expr: &Expr) -> Expr {
    Expr::mul([int(value), expr.clone()])
}
fn pow(expr: &Expr, exponent: i64) -> Expr {
    Expr::pow(expr.clone(), exponent).unwrap()
}
fn sub(lhs: Expr, rhs: Expr) -> Expr {
    Expr::add([lhs, mul(-1, &rhs)])
}
fn call(head: &str, value: Expr) -> Expr {
    Expr::apply(head, [value])
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:.16e} != {expected:.16e}"
    );
}

fn evaluate(expression: &Expr, bindings: &[(Symbol, f64)]) -> f64 {
    let eval = |value: &Expr| evaluate(value, bindings);
    match expression.view() {
        ExprView::Rational(r) => r.to_f64().unwrap(),
        ExprView::Symbol(symbol) => match symbol.name() {
            "Pi" => std::f64::consts::PI,
            "E" => std::f64::consts::E,
            _ => {
                bindings
                    .iter()
                    .rev()
                    .find(|(key, _)| key == symbol)
                    .unwrap_or_else(|| panic!("unbound symbol {symbol:?}"))
                    .1
            }
        },
        ExprView::Add(terms) => terms.iter().map(eval).sum(),
        ExprView::Mul(factors) => factors.iter().map(eval).product(),
        ExprView::Pow { base, exponent } => eval(base).powi(exponent.to_i32().unwrap()),
        ExprView::RationalPow { base, exponent } => eval(base).powf(exponent.to_f64().unwrap()),
        ExprView::Function { function, args } => match (function.name(), args) {
            ("Pi", []) => std::f64::consts::PI,
            ("E", []) => std::f64::consts::E,
            ("Power" | "real_power" | "principal_power" | "ComplexPower", [base, exponent]) => {
                eval(base).powf(eval(exponent))
            }
            ("exp" | "Exp", [a]) => eval(a).exp(),
            ("log" | "ln" | "Log", [a]) => eval(a).ln(),
            ("log_abs", [a]) => eval(a).abs().ln(),
            ("sin" | "Sin", [a]) => eval(a).sin(),
            ("cos" | "Cos", [a]) => eval(a).cos(),
            ("tan" | "Tan", [a]) => eval(a).tan(),
            ("arcsin" | "asin" | "ArcSin", [a]) => eval(a).asin(),
            ("arccos" | "acos" | "ArcCos", [a]) => eval(a).acos(),
            ("arctan" | "atan" | "ArcTan", [a]) => eval(a).atan(),
            ("arctan2" | "atan2" | "ArcTan2", [a, b]) => eval(a).atan2(eval(b)),
            ("sinh" | "Sinh", [a]) => eval(a).sinh(),
            ("cosh" | "Cosh", [a]) => eval(a).cosh(),
            ("tanh" | "Tanh", [a]) => eval(a).tanh(),
            ("arcsinh" | "asinh" | "ArcSinh", [a]) => eval(a).asinh(),
            ("arccosh" | "acosh" | "ArcCosh", [a]) => eval(a).acosh(),
            ("arctanh" | "atanh" | "ArcTanh", [a]) => eval(a).atanh(),
            ("ProductLog", [a]) => lambert(eval(a), false),
            ("ProductLog", [branch, a]) => lambert(eval(a), eval(branch) == -1.0),
            ("KroneckerDelta", [a, b]) => f64::from(eval(a) == eval(b)),
            ("gamma" | "Gamma", [a]) => symrs::math::eval_gamma_f64(eval(a)).unwrap(),
            (head @ ("Product" | "Sum"), [body, bounds]) => {
                evaluate_binder(head, body, bounds, bindings)
            }
            _ => panic!("test evaluator does not recognize {expression}"),
        },
    }
}

fn evaluate_binder(head: &str, body: &Expr, bounds: &Expr, bindings: &[(Symbol, f64)]) -> f64 {
    let ExprView::Function {
        function,
        args: [index, start, end],
    } = bounds.view()
    else {
        panic!("bad binder bounds: {bounds}")
    };
    assert_eq!(function.name(), "List");
    let lower = evaluate(start, bindings) as i32;
    let upper = evaluate(end, bindings) as i32;
    let index = index.as_symbol().unwrap();
    let values = (lower..=upper).map(|k| {
        let mut scoped = bindings.to_vec();
        scoped.push((index.clone(), f64::from(k)));
        evaluate(body, &scoped)
    });
    if head == "Product" {
        values.product()
    } else {
        values.sum()
    }
}

fn evaluate_gaussian(expression: &Expr, var: &Symbol, index: i64) -> GaussianRational {
    let eval = |value: &Expr| evaluate_gaussian(value, var, index);
    match expression.view() {
        ExprView::Rational(r) => GaussianRational::from_rational(r.clone()).unwrap(),
        ExprView::Symbol(symbol) if symbol == var => GaussianRational::from_integer(index),
        ExprView::Symbol(symbol) if symbol.name() == "I" => GaussianRational::imaginary_unit(),
        ExprView::Add(terms) => terms
            .iter()
            .map(eval)
            .fold(GaussianRational::zero(), |a, b| a + b),
        ExprView::Mul(factors) => factors
            .iter()
            .map(eval)
            .fold(GaussianRational::one(), |a, b| a * b),
        ExprView::Pow { base, exponent } => gaussian_power(eval(base), exponent.to_i64().unwrap()),
        ExprView::Function { function, args } => match (function.name(), args) {
            ("Power", [base, exponent]) => gaussian_power(
                eval(base),
                eval(exponent).as_rational().unwrap().to_i64().unwrap(),
            ),
            ("I", []) => GaussianRational::imaginary_unit(),
            _ => panic!("Gaussian test evaluator does not recognize {expression}"),
        },
        _ => panic!("Gaussian test evaluator does not recognize {expression}"),
    }
}

fn gaussian_power(base: GaussianRational, exponent: i64) -> GaussianRational {
    let value = (0..exponent.unsigned_abs()).fold(GaussianRational::one(), |p, _| p * base.clone());
    if exponent < 0 {
        GaussianRational::one().try_div(&value).unwrap()
    } else {
        value
    }
}

fn lambert(value: f64, lower_branch: bool) -> f64 {
    assert!(value.is_finite() && value >= -1.0 / std::f64::consts::E);
    assert!(!lower_branch || value < 0.0);
    let product = |w: f64| w * w.exp();
    let (mut lower, mut upper) = if lower_branch {
        let mut lower = -2.0;
        while product(lower) < value {
            lower *= 2.0;
        }
        (lower, -1.0)
    } else {
        let mut upper = 1.0;
        while product(upper) < value {
            upper *= 2.0;
        }
        (-1.0, upper)
    };
    for _ in 0..80 {
        let mid = f64::midpoint(lower, upper);
        if (product(mid) < value) != lower_branch {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    f64::midpoint(lower, upper)
}
