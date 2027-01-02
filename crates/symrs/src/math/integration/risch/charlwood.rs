//! Charlwood’s ten problems and forty appendix integrals, transcribed in table
//! order from arXiv:2609.25616.

use super::*;
use crate::{ExprView, GroebnerBasis, Polynomial};
use crate::{diff, numerics::compiled::CompiledExpression, parse_expr};
use std::time::{Duration, Instant};

#[test]
fn charlwood_integrals_have_verified_derivatives() {
    let x = Symbol::new("x");
    let mut time = Duration::ZERO;
    let mut elementary = Vec::new();
    let mut special = Vec::new();
    for (id, formula) in CASES {
        symrs_core::check_cancelled().unwrap();
        let f = parse_expr(formula).unwrap_or_else(|e| panic!("{id}: {e}"));
        let samples = points(id);
        let values = evaluate(id, &f, &x, &samples);
        let start = Instant::now();
        let outcome = integrate_risch(&f, &x).unwrap_or_else(|e| panic!("{id}: {e}"));
        time += start.elapsed();
        let primitive = match outcome {
            RischOutcome::Elementary(value) => {
                assert_ne!(id, "A39", "non-elementary integral");
                elementary.push(id);
                value
            }
            RischOutcome::Special(value) => {
                special.push(id);
                value
            }
            other => panic!("{id} returned no primitive: {other:?}"),
        };
        assert!(
            radical::verifies(&f, &primitive, &x) && exact_derivative(&f, &primitive, &x),
            "{id}: d({primitive})/dx != {f}"
        );
        let slopes = numerical_derivatives(id, &primitive, &x, samples);
        for ((t, expected), actual) in samples.into_iter().zip(values).zip(slopes) {
            assert!(
                (actual - expected).abs() <= 1e-8 * (1.0 + expected.abs()),
                "{id}: d({primitive})/dx at {t}: got {actual}, expected {expected}"
            );
        }
    }
    eprintln!(
        "Charlwood: {}/50 in {time:?}: elementary={elementary:?}, special={special:?}",
        elementary.len() + special.len()
    );
    assert_eq!(elementary.len(), 49);
    assert_eq!(special, ["A39"]);
}

// Reuse the coordinate encoding, but prove the residual vanishes independently
// by ideal membership modulo the radical and trigonometric identities.
fn exact_derivative(f: &Expr, primitive: &Expr, x: &Symbol) -> bool {
    let residual = diff(primitive, x).unwrap() - f;
    let mut field = radical::coordinates::Coordinates::new(&residual, RischLimits::unbounded());
    let fraction = field.encode(&residual).unwrap();
    let mut relations = trig_relations(&mut field);
    for root in &field.roots {
        let power = RationalFunction::variable(root.symbol.clone())
            .pow(root.degree)
            .unwrap();
        relations.push(power.sub(&root.radicand).unwrap().numerator().clone());
    }
    let ideal = GroebnerBasis::compute_grevlex(relations).unwrap();
    // Clearing a denominator which is zero modulo the same equations would
    // turn a singular expression into a spurious polynomial identity.
    let regular = |fraction: &RationalFunction| !ideal.contains(fraction.denominator()).unwrap();
    regular(&fraction)
        && field.roots.iter().all(|root| regular(&root.radicand))
        && ideal.contains(fraction.numerator()).unwrap()
}

fn trig_relations(field: &mut radical::coordinates::Coordinates) -> Vec<Polynomial> {
    let mut identities = std::collections::BTreeSet::new();
    for (_, atom) in &field.atoms {
        let ExprView::Function {
            function,
            args: [angle],
        } = atom.view()
        else {
            continue;
        };
        if !matches!(function.name(), "sin" | "cos" | "tan" | "sec") {
            continue;
        }
        let sin = Expr::apply("sin", [angle.clone()]);
        let cos = Expr::apply("cos", [angle.clone()]);
        identities.insert(&sin * &sin + &cos * &cos - 1);
        match function.name() {
            "tan" => {
                identities.insert(&cos * atom - &sin);
            }
            "sec" => {
                identities.insert(&cos * atom - 1);
            }
            _ => {}
        }
    }
    identities
        .iter()
        .map(|identity| field.encode(identity).unwrap().to_polynomial().unwrap())
        .collect()
}

// All samples lie in the interior of a common real branch of each integrand.
fn points(id: &str) -> [f64; 3] {
    match id {
        "A7" | "A8" | "A10" | "A12" | "A23" | "A25" => [1.25, 1.5, 2.0],
        _ => [0.25, 0.5, 0.75],
    }
}

fn evaluate(id: &str, expression: &Expr, x: &Symbol, points: &[f64]) -> Vec<f64> {
    let values = CompiledExpression::compile(expression, vec![x.clone()], true)
        .and_then(|f| f.evaluate_rows(points, points.len()))
        .unwrap_or_else(|e| panic!("{id}: {expression} at {points:?}: {e}"));
    assert!(values.iter().all(|v| v.is_finite()), "{id}: {values:?}");
    values
}

// Fourth-order centered differences of the actual primitive catch branch errors
// without trusting any symbolic differentiation or simplification rules.
fn numerical_derivatives<const N: usize>(
    id: &str,
    primitive: &Expr,
    x: &Symbol,
    points: [f64; N],
) -> [f64; N] {
    let h = 1.0 / 4096.0;
    let stencils = points.map(|t| [t - 2.0 * h, t - h, t + h, t + 2.0 * h]);
    let values = primitive_values(id, primitive, x, stencils.as_flattened());
    let (rows, _) = values.as_chunks::<4>();
    std::array::from_fn(|i| {
        let [a, b, c, d] = rows[i];
        (8.0 * (c - b) - (d - a)) / (12.0 * h)
    })
}

#[test]
fn derivative_oracle_distinguishes_a_missing_term_from_a_constant() {
    let x = Symbol::new("x");
    let f = parse_expr("x*arcsin(x)*sqrt(1-x^2)^-1").unwrap();
    let incomplete = parse_expr("-arcsin(x)*sqrt(1-x^2)").unwrap();
    let complete = &incomplete + Expr::from(&x) + 7;
    assert!(radical::verifies(&f, &complete, &x));
    assert!(!radical::verifies(&f, &incomplete, &x));
    assert!(exact_derivative(&f, &complete, &x));
    assert!(!exact_derivative(&f, &incomplete, &x));
    let expected = 0.5_f64.asin() / 3.0_f64.sqrt();
    let [actual] = numerical_derivatives("P2", &complete, &x, [0.5]);
    assert!((actual - expected).abs() < 1e-8);
}

#[test]
fn trig_relations_certify_tangent_but_reject_zero_over_zero() {
    let x = Symbol::new("x");
    let tangent = parse_expr("tan(x)").unwrap();
    let slope = parse_expr("1+tan(x)^2").unwrap();
    assert!(exact_derivative(&slope, &tangent, &x));
    let singular = parse_expr("(sin(x)^2+cos(x)^2-1)*(cos(x)*sec(x)-1)^-1").unwrap();
    assert!(!exact_derivative(&singular, &Expr::from(0), &x));
}

fn primitive_values(id: &str, primitive: &Expr, x: &Symbol, points: &[f64]) -> Vec<f64> {
    let mut bindings = std::collections::HashMap::new();
    let mut variables = vec![x.clone()];
    let mut columns = Vec::new();
    for node in primitive.subexprs() {
        let ExprView::Function { function, args } = node.view() else {
            continue;
        };
        if !matches!(function.name(), "CarlsonRF" | "CarlsonRD" | "CarlsonRJ")
            || bindings.contains_key(node)
        {
            continue;
        }
        let parameters: Vec<_> = args
            .iter()
            .map(|arg| evaluate(id, arg, x, points))
            .collect();
        let values = (0..points.len())
            .map(|i| {
                let row = parameters.iter().map(|arg| arg[i]).collect::<Vec<_>>();
                carlson(function.name(), &row)
            })
            .collect::<Vec<_>>();
        let symbol = Symbol::new(format!("charlwood::integral{}", bindings.len()));
        bindings.insert(node.clone(), Expr::from(&symbol));
        variables.push(symbol);
        columns.push(values);
    }
    if bindings.is_empty() {
        return evaluate(id, primitive, x, points);
    }
    let expression = crate::substitute(primitive, &bindings).unwrap();
    let mut inputs = vec![points];
    inputs.extend(columns.iter().map(Vec::as_slice));
    CompiledExpression::compile(&expression, variables, true)
        .and_then(|f| f.evaluate_columns(&inputs))
        .unwrap_or_else(|e| panic!("{id}: Carlson evaluation failed: {e}"))
}

// Substitute t = tan²(u) in the defining integrals on the positive chart.
// RD is RJ with its pole equal to the third argument.
fn carlson(name: &str, args: &[f64]) -> f64 {
    use crate::math::approximation::quadrature::numerical::adaptive_gauss_kronrod;
    assert!(
        args.iter().all(|&a| a > 0.0 && a.is_finite()),
        "{name}: {args:?}"
    );
    let (a, b, c, pole) = match (name, args) {
        ("CarlsonRF", &[a, b, c]) => (a, b, c, None),
        ("CarlsonRD", &[a, b, c]) => (a, b, c, Some(c)),
        ("CarlsonRJ", &[a, b, c, p]) => (a, b, c, Some(p)),
        _ => panic!("invalid {name} arguments {args:?}"),
    };
    let integrand = |u: f64| {
        symrs_core::check_cancelled().unwrap();
        let (s, cos) = u.sin_cos();
        let factor = |x: f64| s * s + x * cos * cos;
        let rf = s / (factor(a) * factor(b) * factor(c)).sqrt();
        pole.map_or(rf, |p| rf * 3.0 * cos * cos / factor(p))
    };
    adaptive_gauss_kronrod(
        integrand,
        0.0,
        std::f64::consts::FRAC_PI_2,
        4e-14,
        4e-14,
        usize::MAX,
    )
    .unwrap()
    .value
}

#[test]
fn carlson_quadrature_recovers_equal_argument_values() {
    for a in [1.0_f64, 4.0] {
        assert!((carlson("CarlsonRF", &[a; 3]) - 1.0 / a.sqrt()).abs() < 1e-13);
        assert!((carlson("CarlsonRD", &[a; 3]) - 1.0 / (a * a.sqrt())).abs() < 1e-13);
        assert!((carlson("CarlsonRJ", &[a; 4]) - 1.0 / (a * a.sqrt())).abs() < 1e-13);
    }
}

const CASES: [(&str, &str); 50] = [
    ("P1", "arcsin(x)*log(x)"),
    ("P2", "x*arcsin(x)*sqrt(1-x^2)^-1"),
    ("P3", "arcsin(sqrt(x+1)-sqrt(x))"),
    ("P4", "log(1+x*sqrt(1+x^2))"),
    ("P5", "cos(x)^2*sqrt(cos(x)^4+cos(x)^2+1)^-1"),
    ("P6", "tan(x)*sqrt(1+tan(x)^4)"),
    ("P7", "tan(x)*sqrt(sec(x)^3+1)^-1"),
    ("P8", "sqrt(tan(x)^2+2*tan(x)+2)"),
    ("P9", "sin(x)*arctan(sqrt(sec(x)-1))"),
    ("P10", "x^3*exp(arcsin(x))*sqrt(1-x^2)^-1"),
    ("A1", "x*log(1+x^2)*log(x+sqrt(1+x^2))*sqrt(1+x^2)^-1"),
    ("A2", "arctan(x+sqrt(1-x^2))"),
    ("A3", "x*arctan(x+sqrt(1-x^2))*sqrt(1-x^2)^-1"),
    ("A4", "arcsin(x)*(1+sqrt(1-x^2))^-1"),
    ("A5", "log(x+sqrt(1+x^2))*rational_power(1-x^2,3/2)^-1"),
    ("A6", "arcsin(x)*rational_power(1+x^2,3/2)^-1"),
    ("A7", "log(x+sqrt(x^2-1))*rational_power(1+x^2,3/2)^-1"),
    ("A8", "log(x)*(x^2*sqrt(x^2-1))^-1"),
    ("A9", "sqrt(1+x^3)*x^-1"),
    ("A10", "x*log(x+sqrt(x^2-1))*sqrt(x^2-1)^-1"),
    ("A11", "x^3*arcsin(x)*sqrt(1-x^4)^-1"),
    ("A12", "x^3*arcsec(x)*sqrt(x^4-1)^-1"),
    ("A13", "x*arctan(x)*log(x+sqrt(1+x^2))*sqrt(1+x^2)^-1"),
    ("A14", "x*log(1+sqrt(1-x^2))*sqrt(1-x^2)^-1"),
    ("A15", "x*log(x+sqrt(1+x^2))*sqrt(1+x^2)^-1"),
    ("A16", "x*log(x+sqrt(1-x^2))*sqrt(1-x^2)^-1"),
    ("A17", "log(x)*(x^2*sqrt(1-x^2))^-1"),
    ("A18", "x*arctan(x)*sqrt(1+x^2)^-1"),
    ("A19", "arctan(x)*(x^2*sqrt(1-x^2))^-1"),
    ("A20", "x*arctan(x)*sqrt(1-x^2)^-1"),
    ("A21", "arctan(x)*(x^2*sqrt(1+x^2))^-1"),
    ("A22", "arcsin(x)*(x^2*sqrt(1-x^2))^-1"),
    ("A23", "x*log(x)*sqrt(x^2-1)^-1"),
    ("A24", "log(x)*(x^2*sqrt(1+x^2))^-1"),
    ("A25", "x*arcsec(x)*sqrt(x^2-1)^-1"),
    ("A26", "x*log(x)*sqrt(1+x^2)^-1"),
    ("A27", "sqrt(sin(x))*(1+sin(x)^2)^-1"),
    ("A28", "(1+x^2)*((1-x^2)*sqrt(1+x^4))^-1"),
    ("A29", "(1-x^2)*((1+x^2)*sqrt(1+x^4))^-1"),
    ("A30", "log(sin(x))*(1+sin(x))^-1"),
    ("A31", "log(sin(x))*sqrt(1+sin(x))"),
    ("A32", "sec(x)*sqrt(sec(x)^4-1)^-1"),
    ("A33", "tan(x)*sqrt(1+tan(x)^4)^-1"),
    ("A34", "sin(x)*sqrt(1-sin(x)^6)^-1"),
    ("A35", "sqrt(sqrt(sec(x)+1)-sqrt(sec(x)-1))"),
    ("A36", "x*log(x^2+1)*arctan(x)^2"),
    ("A37", "arctan(x*sqrt(1+x^2))"),
    ("A38", "arctan(sqrt(x+1)-sqrt(x))"),
    ("A39", "arcsin(x*sqrt(1-x^2))"),
    ("A40", "arctan(x*sqrt(1-x^2))"),
];
