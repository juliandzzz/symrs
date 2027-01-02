//! Public contracts of exact, finite-section transseries.

use super::*;
use crate::{CancellationToken, with_cancellation};
use num_rational::BigRational as Q;

fn expand(source: &Expr, order: usize) -> Transseries {
    Transseries::expand(source, &Symbol::new("x"), order).unwrap()
}

fn exp(u: Expr) -> Expr {
    Expr::apply("exp", [u])
}
fn log(u: Expr) -> Expr {
    Expr::apply("log", [u])
}

#[test]
fn nested_phases_have_a_translation_invariant_total_order() {
    let x = Expr::symbol("x");
    let l = log(x.clone());
    let ll = log(l.clone());
    let tower = exp(exp(x.clone()));
    let scales = [
        exp(-&tower),
        exp(-&x),
        Expr::pow(x.clone(), -1).unwrap(),
        Expr::integer(1),
        log(ll.clone()),
        ll,
        exp(Expr::apply("sqrt", [log(l.clone())])),
        l.clone(),
        exp(Expr::apply("sqrt", [l.clone()])),
        x.clone(),
        exp(Expr::pow(l.clone(), 2).unwrap()),
        exp(&x - &l),
        exp(x.clone()),
        exp(&x + &l),
        exp(&x * &l),
        tower,
    ]
    .map(|source| expand(&source, 1));
    for pair in scales.windows(2) {
        assert_eq!(pair[0].dominance(&pair[1]), Ok(Ordering::Less));
        let left = pair[0].terms().next().unwrap().0;
        let right = pair[1].terms().next().unwrap().0;
        for series in &scales {
            let shift = series.terms().next().unwrap().0;
            assert!(left.product(shift) < right.product(shift));
        }
    }
    let mixed = exp(&x * log(x.clone()) + log(log(log(x.clone()))));
    let result = expand(&mixed, 1);
    assert!(result.remainder_order().is_none());
    assert_eq!(result.to_expr(), exp(&x * log(x.clone())) * log(log(x)));
}

#[test]
fn arithmetic_preserves_exact_sources_and_tail_orders() {
    let x = Expr::symbol("x");
    let v = Symbol::new("x");
    let source = Expr::integer(1) + Expr::pow(x.clone(), -1).unwrap();
    let unit = expand(&source, 6);
    let inverse = unit.reciprocal().unwrap();
    assert_eq!(inverse.terms().len(), 7);
    assert_eq!(
        inverse.remainder_order().unwrap().to_expr(&v),
        Expr::pow(x.clone(), -7).unwrap()
    );
    for (n, (scale, coefficient)) in inverse.terms().enumerate() {
        assert_eq!(
            scale.to_expr(&v),
            Expr::pow(x.clone(), -i64::try_from(n).unwrap()).unwrap()
        );
        assert_eq!(coefficient, &Expr::integer(if n % 2 == 0 { 1 } else { -1 }));
    }
    let one = unit.multiply(&inverse).unwrap();
    assert_eq!(one.to_expr().without_conditions(), Expr::integer(1));
    assert!(one.remainder_order().is_none());
    let zero = inverse
        .add(&expand(&(-Expr::pow(source, -1).unwrap()), 3))
        .unwrap();
    assert_eq!(zero.terms().len(), 0);
    assert!(zero.remainder_order().is_none());
    assert!(!zero.conditions().is_empty());
    let exponential = expand(&exp(x.clone()), 4);
    let logarithm = expand(&log(x.clone()), 4);
    let identity = exponential.compose(&logarithm).unwrap();
    assert_eq!(identity.to_expr().without_conditions(), x);
    let derivative = logarithm
        .compose(&logarithm)
        .unwrap()
        .differentiate()
        .unwrap();
    let expected = Expr::pow(x.clone(), -1).unwrap() * Expr::pow(log(x), -1).unwrap();
    assert_eq!(
        derivative.to_expr().without_conditions(),
        expected.without_conditions()
    );
}

#[test]
fn arbitrarily_deep_log_scale_and_rational_power() {
    let x = Expr::symbol("x");
    let mut expression = x.clone();
    for n in 1..=128 {
        expression = log(expression);
        if matches!(n, 16 | 64 | 128) {
            let root = Expr::pow_rational(expression.clone(), Q::new(3.into(), 7.into())).unwrap();
            let expansion = expand(&root, 1);
            assert_eq!(expansion.to_expr(), root);
            assert_eq!(
                expand(&exp(log(root.clone())), 1).dominance(&expansion),
                Ok(Ordering::Equal)
            );
        }
    }
}

#[test]
fn formal_series_refuse_unknown_order_and_oscillation() {
    let x = Expr::symbol("x");
    let v = Symbol::new("x");
    let tiny = exp(-&x);
    let cancelled = expand(&(exp(tiny) - Expr::integer(1)), 0);
    assert_eq!(
        cancelled.dominance(&expand(&x, 1)),
        Err(TransseriesError::InsufficientOrder)
    );
    let wave = Expr::apply("sin", [x.clone()]);
    assert!(matches!(
        Transseries::expand(&wave, &v, 1),
        Err(TransseriesError::Unsupported)
    ));
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        assert!(matches!(
            Transseries::expand(&x, &v, usize::MAX),
            Err(TransseriesError::Cancelled(_))
        ))
    });
}
