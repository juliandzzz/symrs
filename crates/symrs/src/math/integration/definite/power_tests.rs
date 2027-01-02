//! Regression tests for definite and formal real powers.

use super::{
    DefiniteIntegralBound::{Finite, PositiveInfinity},
    integrate_interval,
};
use crate::math::{
    SymbolAssumptionKind,
    cert::{FormalPrimitive, integrate_formal},
    declarations::{declared_symbol, kernel_assumptions},
    differentiate, simplify_full,
};
use crate::{DomainCondition, Expr};
use num_rational::BigRational;

fn positive(name: &str) -> Expr {
    declared_symbol(name, [(SymbolAssumptionKind::Positive, true)]).unwrap()
}

fn power(base: &Expr, n: i64, d: i64) -> Expr {
    Expr::pow_rational(base.clone(), BigRational::new(n.into(), d.into())).unwrap()
}

fn equal(left: &Expr, right: &Expr) {
    assert!(
        simplify_full(
            &(left - right),
            Some(&kernel_assumptions(None, [left, right]).unwrap())
        )
        .without_conditions()
        .is_zero(),
        "{left} != {right}"
    );
}

#[test]
fn positive_symbolic_bounds_of_fractional_powers() {
    let t = positive("t");
    let v = positive("v");
    let var = t.as_symbol().unwrap();
    for denom in [5, 10] {
        let source = Expr::rational(3, denom).unwrap() * power(&t, -3, denom);
        let primitive = integrate_formal(&source, var).unwrap();
        assert!(primitive.verify());
        equal(
            &differentiate(primitive.expression(), var).unwrap(),
            &source,
        );
        let integral = integrate_interval(
            &source,
            var,
            Finite(&Expr::integer(1)),
            Finite(&v.pow_i64(-1).unwrap()),
        )
        .unwrap();
        let expected = Expr::rational(3, denom - 3).unwrap() * (power(&v, 3 - denom, denom) - 1);
        equal(&integral, &expected);
    }
}

#[test]
fn scaled_binomial_moments() {
    let t = positive("t");
    let s = positive("s");
    let c = positive("c");
    let var = t.as_symbol().unwrap();
    let inverse_square = c.pow_i64(2).unwrap().pow_i64(-1).unwrap();
    let w = |z: &Expr| 1 + z.pow_i64(2).unwrap() * &inverse_square;
    let moment = |z: &Expr| {
        z.pow_i64(3).unwrap()
            * (c.pow_i64(2).unwrap() * power(&w(z), 3, 2))
                .pow_i64(-1)
                .unwrap()
    };
    let f = 3 * &t * &inverse_square * power(&w(&t), -5, 2);
    let g = &t * &f;
    for (source, expected) in [(&f, -power(&w(&t), -3, 2)), (&g, moment(&t))] {
        let primitive = integrate_formal(source, var).unwrap();
        assert!(primitive.verify());
        equal(primitive.expression(), &expected);
    }
    equal(
        &integrate_interval(&f, var, Finite(&c), PositiveInfinity).unwrap(),
        &power(&Expr::integer(2), -3, 2),
    );
    equal(
        &integrate_interval(&g, var, Finite(&Expr::integer(0)), Finite(&s)).unwrap(),
        &moment(&s),
    );
    let simple = 3 * &t * power(&(1 + t.pow_i64(2).unwrap()), -5, 2);
    equal(
        &integrate_interval(&simple, var, Finite(&Expr::integer(0)), PositiveInfinity).unwrap(),
        &Expr::integer(1),
    );
}

#[test]
fn inverse_moment_tail_and_lower_bound_derivative() {
    let t = positive("t");
    let var = t.as_symbol().unwrap();
    let x = positive("x");
    let profile =
        |z: &Expr| 3 * z.pow_i64(-1).unwrap() * power(&(1 + z.pow_i64(2).unwrap()), -5, 2);
    let source = profile(&t);
    let primitive = integrate_formal(&source, var).unwrap();
    assert!(primitive.verify());
    for cutoff in [Expr::integer(1), x.clone()] {
        let z = power(&(1 + cutoff.pow_i64(2).unwrap()), -1, 2);
        let expected = 3
            * (Expr::apply("ArcTanh", [z.clone()])
                - &z
                - Expr::rational(1, 3).unwrap() * z.pow_i64(3).unwrap());
        let tail = integrate_interval(&source, var, Finite(&cutoff), PositiveInfinity).unwrap();
        assert!(!tail.contains_symbol(var));
        equal(&tail, &expected);
        if cutoff == x {
            let root = crate::sqrt(1 + x.pow_i64(2).unwrap());
            let logarithmic = 3
                * (crate::ln((root + 1).div(&x).unwrap())
                    - &z
                    - Expr::rational(1, 3).unwrap() * z.pow_i64(3).unwrap());
            equal(&tail, &logarithmic);
            equal(
                &differentiate(&tail, x.as_symbol().unwrap()).unwrap(),
                &-profile(&x),
            );
            assert!(
                FormalPrimitive::certify(&-profile(&x), x.as_symbol().unwrap(), tail)
                    .unwrap()
                    .verify()
            );
        }
    }
    for cutoff in [Expr::integer(0), Expr::integer(-1), Expr::symbol("u")] {
        assert!(integrate_interval(&source, var, Finite(&cutoff), PositiveInfinity).is_err());
    }
}

#[test]
fn smooth_radical_roundtrip_and_mass() {
    let t = declared_symbol("t", [(SymbolAssumptionKind::Real, true)]).unwrap();
    let var = t.as_symbol().unwrap();
    let base = 1 + t.pow_i64(2).unwrap();
    let source = power(&base, -3, 2);
    let primitive = integrate_formal(&source, var).unwrap();
    assert!(primitive.verify());
    let derivative = differentiate(primitive.expression(), var).unwrap();
    equal(&derivative, &source);
    let integral = integrate_interval(
        &derivative,
        var,
        Finite(&Expr::integer(0)),
        Finite(&Expr::integer(2)),
    )
    .unwrap();
    equal(&integral, &(2 * power(&Expr::integer(5), -1, 2)));
    let a = Expr::symbol("amplitude");
    let mass = 3 * &a * power(&base.without_conditions(), 5, 2).pow_i64(-1).unwrap();
    let value =
        integrate_interval(&mass, var, Finite(&Expr::integer(0)), PositiveInfinity).unwrap();
    assert_eq!(value, 2 * a);
    let hole = mass.with_domain_condition(DomainCondition::NonZero(&t - 1));
    assert!(integrate_interval(&hole, var, Finite(&Expr::integer(0)), PositiveInfinity).is_err());
}

#[test]
fn terminating_reductions_work_beyond_quadratics() {
    let t = positive("t");
    let var = t.as_symbol().unwrap();
    for (m, n, p, d) in [(5, 3, -7, 3), (3, 6, -8, 3), (6, 2, -13, 2)] {
        let source = t.pow_i64(m).unwrap() * power(&(2 + 3 * t.pow_i64(n).unwrap()), p, d);
        let primitive = integrate_formal(&source, var).unwrap();
        assert!(primitive.verify());
        assert!(FormalPrimitive::certify(&source, var, primitive.expression() + &t).is_err());
    }
}

#[test]
fn local_binomial_chart_does_not_require_a_real_limit_at_infinity() {
    let t = Expr::symbol("t");
    let var = t.as_symbol().unwrap();
    let source = power(&(1 - t.pow_i64(2).unwrap()), -3, 2);
    let primitive = integrate_formal(&source, var).unwrap();
    assert!(primitive.verify());
    assert!(integrate_interval(&source, var, Finite(&Expr::integer(0)), PositiveInfinity).is_err());
}
