//! End-to-end substitution into the original residual on distinct sheets.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs::math::transcendental_solver::{SetDomain, SymbolicSet, solveset};
use symrs_algebra::BinaryPrecision;
use symrs_algebra::ball::{ComplexBall, RealBall};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView, Symbol, substitute};

fn solve(equation: &Expr) -> SymbolicSet {
    solveset(equation, &Symbol::new("z"), SetDomain::Complex)
        .unwrap_or_else(|e| panic!("{equation}: {e}"))
}

fn i() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}
fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}
fn z() -> Expr {
    Expr::symbol("z")
}
fn call(name: &str, arg: Expr) -> Expr {
    Expr::apply(name, [arg])
}

#[test]
fn periodic_inverse_images_are_distinct_and_satisfy_the_original_residual() {
    for (name, target, count) in [
        ("exp", -1, 1),
        ("sin", 2, 2),
        ("cos", 2, 2),
        ("tan", 2, 1),
        ("sinh", 2, 2),
        ("cosh", 2, 2),
        ("tanh", 2, 1),
    ] {
        let equation = call(name, z()) - Expr::integer(target);
        verify_images(&equation, count, 1);
    }
    verify_images(&(z() * call("exp", z()) - Expr::integer(1)), 1, 1);
    verify_images(
        &(Expr::apply("Power", [Expr::integer(-2), z()]) - Expr::integer(3)),
        1,
        1,
    );
    verify_images(&(call("log", call("exp", z())) - Expr::integer(2)), 1, 1);
    verify_images(&(call("exp", call("exp", z())) - Expr::integer(2)), 1, 2);
    verify_images(&(call("sin", call("exp", z())) - Expr::integer(2)), 2, 2);
}

fn verify_images(equation: &Expr, count: usize, dimension: usize) {
    let set = solve(equation);
    let images = match &set {
        SymbolicSet::Union(parts) => &parts[..],
        _ => std::slice::from_ref(&set),
    };
    assert_eq!(images.len(), count, "{equation}: {set:?}");
    let mut previous = Vec::new();
    for image in images {
        let (params, expr) = match image {
            SymbolicSet::ImageSet {
                param,
                expr,
                domain: SetDomain::Integers,
            } => (std::slice::from_ref(param), expr),
            SymbolicSet::MultiImageSet { params, expr } => (&params[..], expr),
            _ => panic!("expected integer image: {image:?}"),
        };
        assert_eq!(params.len(), dimension);
        for k in -2..=2 {
            let indices = params
                .iter()
                .enumerate()
                .map(|(j, p)| (Expr::from(p), Expr::integer(if j == 0 { k } else { -k })))
                .collect();
            let point = substitute(expr, &indices).unwrap();
            let residual = substitute(equation, &HashMap::from([(z(), point.clone())])).unwrap();
            let ball = evaluate(&residual);
            assert!(ball.contains_zero(), "k={k}: {residual} = {ball:?}");
            assert!(
                ball.diameter().upper() < BigRational::new(1.into(), 1_000_000_000.into()),
                "k={k}: {residual}"
            );
            let enclosure = evaluate(&point);
            assert!(
                previous.iter().all(|other| enclosure.disjoint(other)),
                "duplicate point {point}"
            );
            previous.push(enclosure);
        }
    }
}

fn evaluate(expr: &Expr) -> ComplexBall {
    let p = BinaryPrecision::new(96).unwrap();
    match expr.view() {
        ExprView::Rational(r) => ComplexBall::from_real(RealBall::from_rational(r, p)),
        ExprView::Symbol(s) => panic!("unbound symbol {s:?}"),
        ExprView::Add(terms) => terms
            .iter()
            .map(evaluate)
            .fold(ComplexBall::zero(p), |a, b| a.add(&b)),
        ExprView::Mul(factors) => factors
            .iter()
            .map(evaluate)
            .fold(ComplexBall::one(p), |a, b| a.mul(&b)),
        ExprView::Pow { base, exponent } => {
            evaluate(base).pow_i32(exponent.to_i32().unwrap()).unwrap()
        }
        ExprView::RationalPow { base, exponent } => {
            assert_eq!(exponent, &BigRational::new(1.into(), 2.into()));
            evaluate(base).sqrt()
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("I", []) => ComplexBall::new(RealBall::zero(p), RealBall::one(p)),
            ("Pi", []) => ComplexBall::pi(p).unwrap(),
            ("exp", [x]) => evaluate(x).exp().unwrap(),
            ("log", [x]) => evaluate(x).ln().unwrap(),
            ("sqrt", [x]) => evaluate(x).sqrt(),
            ("sin", [x]) => evaluate(x).sin().unwrap(),
            ("cos", [x]) => evaluate(x).cos().unwrap(),
            ("sinh", [x]) => evaluate(x).sinh().unwrap(),
            ("cosh", [x]) => evaluate(x).cosh().unwrap(),
            ("tan", [x]) => {
                let x = evaluate(x);
                x.sin().unwrap().div(&x.cos().unwrap()).unwrap()
            }
            ("tanh", [x]) => {
                let x = evaluate(x);
                x.sinh().unwrap().div(&x.cosh().unwrap()).unwrap()
            }
            ("ProductLog", [k, x]) => evaluate(x)
                .lambert_w(k.as_rational().unwrap().to_integer().to_i64().unwrap())
                .unwrap(),
            ("Power", [b, x]) => evaluate(b).ln().unwrap().mul(&evaluate(x)).exp().unwrap(),
            _ => panic!("unexpected function {expr}"),
        },
    }
}

#[test]
fn omitted_values_and_principal_boundaries_are_not_spurious_roots() {
    let zero = Expr::integer(0);
    for equation in [
        call("exp", z()),
        call("tanh", z()) - Expr::integer(1),
        call("tanh", z()) + Expr::integer(1),
        call("tan", z()) - i(),
        call("tan", z()) + i(),
        call("log", z()) + i() * pi(),
        call("log", z()) - Expr::integer(2) * i() * pi(),
        call("sqrt", z()) + i(),
        call("sqrt", z()) + Expr::integer(1),
    ] {
        assert_eq!(solve(&equation), SymbolicSet::Empty, "{equation}");
    }
    assert_eq!(
        solve(&(z() * call("exp", z()))),
        SymbolicSet::finite([zero.clone()])
    );
    assert_eq!(
        solve(&(call("sqrt", z() + Expr::integer(2)) - z())),
        SymbolicSet::finite([Expr::integer(2)])
    );
    let SymbolicSet::Finite(points) = solve(&(call("sqrt", z()) - i())) else {
        panic!("positive imaginary axis is included")
    };
    assert_eq!(points.len(), 1);
    assert!(
        evaluate(&points[0])
            .add(&ComplexBall::one(BinaryPrecision::new(96).unwrap()))
            .is_zero()
    );
    let SymbolicSet::Finite(points) = solve(&(call("log", z()) - i() * pi())) else {
        panic!("upper boundary included")
    };
    assert_eq!(points.len(), 1);
    assert!(
        evaluate(&points[0])
            .add(&ComplexBall::one(BinaryPrecision::new(96).unwrap()))
            .contains_zero()
    );
    let cancelled = Expr::apply("Eq", [call("log", z()), call("log", z())]);
    assert_eq!(solve(&cancelled).contains(&zero), Some(false));
    assert_eq!(solve(&cancelled).contains(&i()), Some(true));
}

#[test]
fn symbolic_guards_and_fresh_indices_survive_nested_inversion() {
    let target = Expr::symbol("_n0");
    let SymbolicSet::ImageSet { param, expr, .. } = solve(&(call("exp", z()) - &target)) else {
        panic!()
    };
    assert_ne!(param.name(), "_n0");
    assert!(
        expr.domain_conditions()
            .contains(&DomainCondition::NonZero(target.clone()))
    );
    let SymbolicSet::Finite(points) = solve(&(call("log", z()) - &target)) else {
        panic!()
    };
    assert!(!points[0].domain_conditions().is_empty());
    let SymbolicSet::ImageSet { expr, .. } = solve(&(z() * call("exp", z()) - &target)) else {
        panic!()
    };
    assert!(!expr.domain_conditions().is_empty());
    let SymbolicSet::MultiImageSet { params, expr } =
        solve(&(call("exp", call("exp", z())) - &target))
    else {
        panic!()
    };
    assert_eq!(params.len(), 2);
    assert_ne!(params[0], params[1]);
    assert!(
        params
            .iter()
            .all(|p| p.name() != "_n0" && expr.contains_symbol(p))
    );
}

#[test]
fn real_and_complex_sets_have_distinct_universes() {
    let rr = SymbolicSet::Domain(SetDomain::Reals);
    let cc = SymbolicSet::Domain(SetDomain::Complex);
    assert_eq!(rr.contains(&i()), Some(false));
    assert_eq!(cc.contains(&i()), Some(true));
    assert_eq!(cc.complement(rr.clone()).contains(&i()), Some(true));
    assert_eq!(
        rr.clone().union(SymbolicSet::finite([i()])).contains(&i()),
        Some(true)
    );
    assert_eq!(
        rr.intersection(SymbolicSet::finite([i()])),
        SymbolicSet::Empty
    );
    for eq in [
        call("exp", z()) + Expr::integer(1),
        call("sin", z()) - Expr::integer(2),
        call("sqrt", z()) + Expr::integer(1),
    ] {
        assert_eq!(
            solveset(&eq, &Symbol::new("z"), SetDomain::Reals).unwrap(),
            SymbolicSet::Empty
        );
    }
}

#[test]
fn squaring_and_combining_logs_retain_exact_branch_guards() {
    let scalar = Symbol::new("z");
    let radical = call("sqrt", z() + Expr::integer(2)) - z();
    let logarithms = call("log", z()) + call("log", Expr::integer(4) * z());
    for domain in [SetDomain::Reals, SetDomain::Complex] {
        assert_eq!(
            solveset(&radical, &scalar, domain).unwrap(),
            SymbolicSet::finite([Expr::integer(2)])
        );
        assert_eq!(
            solveset(&logarithms, &scalar, domain).unwrap(),
            SymbolicSet::finite([Expr::rational(1, 2).unwrap()])
        );
    }
    let principal = call("exp", call("log", z())) - Expr::integer(-2);
    assert_eq!(solve(&principal), SymbolicSet::finite([Expr::integer(-2)]));
    assert_eq!(solve(&call("exp", call("log", z()))), SymbolicSet::Empty);
    assert_eq!(
        solve(&(Expr::apply("Power", [Expr::integer(1), z()]) - Expr::integer(1))),
        SymbolicSet::Domain(SetDomain::Complex)
    );
    assert_eq!(
        solve(&(Expr::apply("Power", [Expr::integer(1), z()]) - Expr::integer(2))),
        SymbolicSet::Empty
    );
}
