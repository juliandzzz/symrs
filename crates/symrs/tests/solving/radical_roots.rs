use num_traits::ToPrimitive;
use symrs::{DomainCondition, ExactConstant, Expr, ExprView, radical_roots};

#[test]
fn linear_ignores_trailing_zeros_and_quadratic_preserves_repetition() {
    assert_eq!(
        roots([2, -3, 0, 0]),
        vec![(Expr::rational(2, 3).unwrap(), 1)]
    );
    assert_eq!(roots([8, -8, 2]), vec![(Expr::integer(2), 2)]);
    assert_eq!(roots([0, 0, 0, 5]), vec![(Expr::integer(0), 3)]);
}

#[test]
fn invalid_polynomial_degrees_have_no_result() {
    assert!(radical_roots(&[]).is_none());
    assert!(radical_roots(&[Expr::integer(0)]).is_none());
    assert!(radical_roots(&[Expr::integer(1)]).is_none());
    assert!(radical_roots(&[0, 0, 0, 0, 0, 1].map(Expr::integer)).is_none());
}

#[test]
fn rational_factorization_preserves_exact_simple_and_multiple_roots() {
    let result = roots([12, -17, -1, 5, 1]); // (x-1)^2 * (x+3) * (x+4)
    assert_eq!(result.len(), 3);
    for (value, multiplicity) in [(-4, 1), (-3, 1), (1, 2)] {
        assert!(
            result.contains(&(Expr::integer(value), multiplicity)),
            "{result:?}"
        );
    }
    let sqrt_two = Expr::pow_rational(
        Expr::integer(2),
        Expr::rational(1, 2).unwrap().as_rational().unwrap().clone(),
    )
    .unwrap();
    let result = roots([4, 0, -4, 0, 1]);
    assert_eq!(
        result,
        vec![
            (sqrt_two.clone(), 2),
            (Expr::mul([Expr::integer(-1), sqrt_two]), 2)
        ]
    );
}

#[test]
fn quadratic_returns_exact_imaginary_conjugates() {
    let imaginary = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    assert_eq!(
        roots([1, 0, 1]),
        vec![
            (imaginary.clone(), 1),
            (Expr::mul([Expr::integer(-1), imaginary]), 1)
        ]
    );
}

#[test]
fn symbolic_square_free_decomposition_recovers_distinct_multiplicities() {
    // (x-a)^3(x-2), over Q(a), without relying on factored input syntax.
    let a = Expr::symbol("a");
    let a2 = Expr::pow(a.clone(), 2).unwrap();
    let a3 = Expr::pow(a.clone(), 3).unwrap();
    let coefficients = [
        Expr::mul([Expr::integer(2), a3.clone()]),
        Expr::add([
            Expr::mul([Expr::integer(-6), a2.clone()]),
            Expr::mul([Expr::integer(-1), a3]),
        ]),
        Expr::add([
            Expr::mul([Expr::integer(6), a.clone()]),
            Expr::mul([Expr::integer(3), a2]),
        ]),
        Expr::add([Expr::integer(-2), Expr::mul([Expr::integer(-3), a.clone()])]),
        Expr::integer(1),
    ];
    let result = radical_roots(&coefficients).unwrap();
    assert_eq!(result, vec![(Expr::integer(2), 1), (a, 3)]);
}

#[test]
fn symbolic_branches_retain_input_conditions_without_excluding_the_complex_cut() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let c = Expr::symbol("c");
    let trailing_zero = Expr::integer(0).with_domain_condition(DomainCondition::NonZero(c.clone()));
    let result = radical_roots(&[a, Expr::integer(0), b.clone(), trailing_zero]).unwrap();
    assert_eq!(result.len(), 2);
    for (root, multiplicity) in result {
        assert_eq!(multiplicity, 1);
        assert!(
            root.domain_conditions()
                .contains(&DomainCondition::NonZero(b.clone()))
        );
        assert!(
            root.domain_conditions()
                .contains(&DomainCondition::NonZero(c.clone()))
        );
        assert!(
            !root
                .domain_conditions()
                .iter()
                .any(|guard| matches!(guard, DomainCondition::Predicate { .. }))
        );
        let value = approximate(&root, &|symbol| match symbol {
            "a" => 4.0,
            "b" => 1.0,
            _ => unreachable!(),
        });
        assert!(
            value.0.abs() < 1e-12 && (value.1.abs() - 2.0).abs() < 1e-12,
            "{value:?}"
        );
    }
}

#[test]
fn cardano_pairs_cube_roots_in_all_discriminant_branches() {
    assert_radical_residuals([2, 0, 0, 1], 1); // Pure cubic: real odd root of a negative rational.
    assert_radical_residuals([1, -1, 0, 1], 1); // Positive discriminant in the Cardano radicand.
    assert_radical_residuals([1, -3, 0, 1], 3); // Casus irreducibilis: three real roots.
}

#[test]
fn ferrari_handles_irreducible_resolvent_linear_resolvent_and_biquadratic() {
    assert_radical_residuals([-1, 1, 0, 0, 1], 2);
    let coefficients = [
        Expr::rational(7, 8).unwrap(),
        Expr::integer(1),
        Expr::integer(0),
        Expr::integer(0),
        Expr::integer(1),
    ];
    assert_root_residuals(&coefficients, &[0.875, 1.0, 0.0, 0.0, 1.0], 0); // z=2 is a resolvent root.
    assert_radical_residuals([17, -32, 24, -8, 1], 0); // (x-2)^4+1
}

fn roots<const N: usize>(coefficients: [i64; N]) -> Vec<(Expr, usize)> {
    radical_roots(&coefficients.map(Expr::integer)).unwrap()
}

fn assert_radical_residuals<const N: usize>(coefficients: [i32; N], real_roots: usize) {
    assert_root_residuals(
        &coefficients.map(Expr::integer),
        &coefficients.map(f64::from),
        real_roots,
    );
}

fn assert_root_residuals(coefficients: &[Expr], numeric: &[f64], real_roots: usize) {
    let roots = radical_roots(coefficients).unwrap();
    assert_eq!(roots.len(), numeric.len() - 1);
    let mut values = Vec::new();
    for (root, multiplicity) in roots {
        assert_eq!(multiplicity, 1);
        let root = approximate(&root, &|_| {
            unreachable!("coefficients have no free symbols")
        });
        let residual = numeric
            .iter()
            .rev()
            .fold((0.0, 0.0), |value, &coefficient| {
                add(multiply(value, root), (coefficient, 0.0))
            });
        assert!(
            residual.0.hypot(residual.1) < 1e-10,
            "{root:?}: {residual:?}"
        );
        for &earlier in &values {
            let difference = add(root, multiply(earlier, (-1.0, 0.0)));
            assert!(
                difference.0.hypot(difference.1) > 1e-7,
                "{root:?} == {earlier:?}"
            );
        }
        values.push(root);
    }
    assert_eq!(
        values.iter().filter(|value| value.1.abs() < 1e-10).count(),
        real_roots
    );
}

// The production numeric evaluator accepts neither complex branch heads nor real
// rational powers. Interpret only the expression fragment used by these tests.
fn approximate(expression: &Expr, binding: &impl Fn(&str) -> f64) -> (f64, f64) {
    let evaluate = |expr: &Expr| approximate(expr, binding);
    match expression.view() {
        ExprView::Rational(r) => (r.to_f64().unwrap(), 0.0),
        ExprView::Symbol(symbol) => (binding(symbol.name()), 0.0),
        ExprView::Add(terms) => terms.iter().map(evaluate).fold((0.0, 0.0), add),
        ExprView::Mul(factors) => factors.iter().map(evaluate).fold((1.0, 0.0), multiply),
        ExprView::Pow { base, exponent } => {
            let exponent = exponent.to_i32().unwrap();
            let base = evaluate(base);
            let power = (0..exponent.unsigned_abs()).fold((1.0, 0.0), |acc, _| multiply(acc, base));
            if exponent < 0 {
                let norm = power.0 * power.0 + power.1 * power.1;
                (power.0 / norm, -power.1 / norm)
            } else {
                power
            }
        }
        ExprView::RationalPow { base, exponent } => {
            let base = evaluate(base);
            assert!(base.1.abs() < 1e-12);
            match (exponent.numer().to_i32(), exponent.denom().to_i32()) {
                (Some(1), Some(2)) => (base.0.sqrt(), 0.0),
                (Some(1), Some(3)) => (base.0.cbrt(), 0.0),
                _ => panic!("unexpected real radical: {expression}"),
            }
        }
        ExprView::Function { function, args: [] } if function.name() == "I" => (0.0, 1.0),
        ExprView::Function {
            function,
            args: [base, exponent],
        } if function.name() == "principal_power" => {
            let (re, im) = evaluate(base);
            let exponent = exponent.as_rational().unwrap().to_f64().unwrap();
            let magnitude = re.hypot(im).powf(exponent);
            let angle = im.atan2(re) * exponent;
            (magnitude * angle.cos(), magnitude * angle.sin())
        }
        _ => panic!("unexpected radical expression: {expression}"),
    }
}

fn add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 + b.0, a.1 + b.1)
}

fn multiply(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
