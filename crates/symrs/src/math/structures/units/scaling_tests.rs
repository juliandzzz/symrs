//! Compare transformed differential operators and coefficients, not just ranks.

use super::super::{BaseDimension, infer_dimension};
use super::*;
use std::collections::HashMap;
use symrs_core::{DomainCondition, substitute};

const L: Dimension = Dimension::base(BaseDimension::Length);
const T: Dimension = Dimension::base(BaseDimension::Time);
const ONE: Dimension = Dimension::dimensionless();

fn symbol(s: &str) -> Expr {
    Expr::symbol(s)
}
fn power(s: &str, p: i32) -> Expr {
    Expr::pow(symbol(s), p).unwrap()
}
fn derivative(f: Expr, x: &str, n: i32) -> Expr {
    Expr::apply("Derivative", [f, symbol(x), Expr::integer(n)])
}
fn field(name: &str, args: &[&str]) -> Expr {
    Expr::apply(name, args.iter().map(|s| symbol(s)))
}
fn scale(name: &str, scaled: &str, unit: &str) -> CharacteristicScale {
    CharacteristicScale::new(name, scaled, symbol(unit))
}

fn assert_dimensionless(expr: &Expr, env: &DimensionEnv, scales: &[CharacteristicScale]) {
    let mut typed = env.clone();
    for s in scales {
        typed.insert(&s.scaled, ONE);
    }
    assert_eq!(infer_dimension(expr, &typed).unwrap().resolved(), Ok(ONE));
}

fn evaluate_scales(expr: &Expr, values: &[(&str, i32)]) -> Expr {
    let map: HashMap<_, _> = values
        .iter()
        .map(|&(s, n)| (symbol(s), Expr::integer(n)))
        .collect();
    substitute(expr, &map).unwrap().without_conditions()
}

#[test]
fn damped_oscillator_retains_exact_inertial_damping_and_spring_coefficients() {
    let mut env = DimensionEnv::new();
    for (name, dim) in [
        ("x", L),
        ("t", T),
        ("X", L),
        ("tau", T),
        ("m", Dimension::base(BaseDimension::Mass)),
        ("b", Dimension::new([0, 1, -1, 0, 0, 0, 0])),
        ("k", Dimension::new([0, 1, -2, 0, 0, 0, 0])),
    ] {
        env.insert(name, dim);
    }
    let x = field("x", &["t"]);
    let ode = Expr::add([
        Expr::mul([symbol("m"), derivative(x.clone(), "t", 2)]),
        Expr::mul([symbol("b"), derivative(x.clone(), "t", 1)]),
        Expr::mul([symbol("k"), x]),
    ]);
    let scales = [scale("x", "y", "X"), scale("t", "s", "tau")];
    let normal = Expr::mul([symbol("m"), symbol("X"), power("tau", -2)]);
    let result = nondimensionalize(&ode, &env, &scales, &normal).unwrap();
    assert_dimensionless(&result, &env, &scales);
    let y = field("y", &["s"]);
    let actual = evaluate_scales(
        &result,
        &[("X", 11), ("tau", 5), ("m", 2), ("b", 3), ("k", 7)],
    );
    assert_eq!(
        actual,
        Expr::add([
            derivative(y.clone(), "s", 2),
            Expr::mul([
                Expr::rational(15, 2).unwrap(),
                derivative(y.clone(), "s", 1)
            ]),
            Expr::mul([Expr::rational(175, 2).unwrap(), y])
        ])
    );
    assert!(matches!(
        nondimensionalize(&ode, &env, &scales, &symbol("X")),
        Err(AnalysisError::Mismatch(_))
    ));
}

#[test]
fn navier_stokes_and_continuity_leave_inverse_reynolds_only_on_diffusion() {
    let speed = Dimension::new([1, 0, -1, 0, 0, 0, 0]);
    let mut env = DimensionEnv::new();
    for (name, dim) in [
        ("u", speed),
        ("v", speed),
        ("p", Dimension::new([-1, 1, -2, 0, 0, 0, 0])),
        ("x", L),
        ("y", L),
        ("t", T),
        ("U", speed),
        ("L", L),
        ("nu", Dimension::new([2, 0, -1, 0, 0, 0, 0])),
        ("rho", Dimension::new([-3, 1, 0, 0, 0, 0, 0])),
    ] {
        env.insert(name, dim);
    }
    let scales = [
        scale("u", "a", "U"),
        scale("v", "b", "U"),
        scale("x", "r", "L"),
        scale("y", "s", "L"),
        CharacteristicScale::new("t", "z", Expr::mul([symbol("L"), power("U", -1)])),
        CharacteristicScale::new("p", "q", Expr::mul([symbol("rho"), power("U", 2)])),
    ];
    let [u, v, p] = ["u", "v", "p"].map(|name| field(name, &["x", "y", "t"]));
    let momentum = Expr::add([
        derivative(u.clone(), "t", 1),
        Expr::mul([u.clone(), derivative(u.clone(), "x", 1)]),
        Expr::mul([v.clone(), derivative(u.clone(), "y", 1)]),
        Expr::mul([power("rho", -1), derivative(p, "x", 1)]),
        Expr::mul([
            Expr::integer(-1),
            symbol("nu"),
            derivative(u.clone(), "x", 2),
        ]),
        Expr::mul([
            Expr::integer(-1),
            symbol("nu"),
            derivative(u.clone(), "y", 2),
        ]),
    ]);
    let continuity = Expr::add([derivative(u, "x", 1), derivative(v, "y", 1)]);
    let rows = [
        (momentum, Expr::mul([power("U", 2), power("L", -1)])),
        (continuity, Expr::mul([symbol("U"), power("L", -1)])),
    ];
    let result = nondimensionalize_system(&rows, &env, &scales).unwrap();
    assert_eq!(result.len(), 2);
    for row in &result {
        assert_dimensionless(row, &env, &scales);
    }
    let [a, b, q] = ["a", "b", "q"].map(|name| field(name, &["r", "s", "z"]));
    let inverse_re = Expr::mul([
        Expr::integer(-1),
        symbol("nu"),
        power("U", -1),
        power("L", -1),
    ]);
    let viscous = Expr::mul([inverse_re, derivative(a.clone(), "r", 2)]).without_conditions();
    assert!(result[0].without_conditions().children().contains(&viscous));
    let values = [("rho", 3), ("U", 2), ("L", 10), ("nu", 1)];
    let coeff = Expr::rational(-1, 20).unwrap();
    assert_eq!(
        evaluate_scales(&result[0], &values),
        Expr::add([
            derivative(a.clone(), "z", 1),
            Expr::mul([a.clone(), derivative(a.clone(), "r", 1)]),
            Expr::mul([b.clone(), derivative(a.clone(), "s", 1)]),
            derivative(q, "r", 1),
            Expr::mul([coeff.clone(), derivative(a.clone(), "r", 2)]),
            Expr::mul([coeff, derivative(a.clone(), "s", 2)])
        ])
    );
    assert_eq!(
        evaluate_scales(&result[1], &values),
        Expr::add([derivative(a, "r", 1), derivative(b, "s", 1)])
    );
}

#[test]
fn reaction_diffusion_and_integral_change_of_variables() {
    let concentration = Dimension::new([-3, 0, 0, 0, 0, 1, 0]);
    let mut env = DimensionEnv::new();
    for (name, dim) in [
        ("c", concentration),
        ("C", concentration),
        ("t", T),
        ("tau", T),
        ("x", L),
        ("L", L),
        ("D", Dimension::new([2, 0, -1, 0, 0, 0, 0])),
        ("k", Dimension::new([3, 0, -1, 0, 0, -1, 0])),
    ] {
        env.insert(name, dim);
    }
    let scales = [
        scale("x", "r", "L"),
        scale("t", "s", "tau"),
        scale("c", "u", "C"),
    ];
    let c = field("c", &["x", "t"]);
    let residual = Expr::add([
        derivative(c.clone(), "t", 1),
        Expr::mul([
            Expr::integer(-1),
            symbol("D"),
            derivative(c.clone(), "x", 2),
        ]),
        Expr::mul([symbol("k"), Expr::pow(c.clone(), 2).unwrap()]),
    ]);
    let result = nondimensionalize(
        &residual,
        &env,
        &scales,
        &Expr::mul([symbol("C"), power("tau", -1)]),
    )
    .unwrap();
    assert_dimensionless(&result, &env, &scales);
    let values = [("tau", 5), ("L", 2), ("C", 7), ("D", 1), ("k", 3)];
    let u = field("u", &["r", "s"]);
    assert_eq!(
        evaluate_scales(&result, &values),
        Expr::add([
            derivative(u.clone(), "s", 1),
            Expr::mul([
                Expr::rational(-5, 4).unwrap(),
                derivative(u.clone(), "r", 2)
            ]),
            Expr::mul([Expr::integer(105), Expr::pow(u.clone(), 2).unwrap()])
        ])
    );
    let integral = Expr::apply("Integral", [c, symbol("x"), Expr::integer(0), symbol("L")]);
    let result = nondimensionalize(
        &integral,
        &env,
        &scales,
        &Expr::mul([symbol("L"), symbol("C")]),
    )
    .unwrap();
    assert_eq!(
        evaluate_scales(&result, &values),
        Expr::apply(
            "Integral",
            [u, symbol("r"), Expr::integer(0), Expr::integer(1)]
        )
    );
}

#[test]
fn guarded_scalar_scaling_rejects_capture_and_variable_dependent_scales() {
    let mut env = DimensionEnv::new();
    env.insert("x", L);
    env.insert("L", L);
    let inverse = power("x", -1);
    let value =
        nondimensionalize(&inverse, &env, &[scale("x", "y", "L")], &power("L", -1)).unwrap();
    assert_eq!(
        value.domain_conditions(),
        &[
            DomainCondition::NonZero(symbol("L")),
            DomainCondition::NonZero(symbol("y"))
        ]
    );
    for rule in [
        scale("x", "L", "L"),
        scale("x", "y", "x"),
        scale("x", "x", "L"),
    ] {
        assert!(matches!(
            nondimensionalize(&inverse, &env, &[rule], &power("L", -1)),
            Err(AnalysisError::InvalidScale(_))
        ));
    }
}
