//! Public contracts for conditional series at finite centers.

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::One;

use crate::math::{
    SymbolicSeriesError, algebraic_puiseux_branches, puiseux_series_at, symbolic_laurent_series,
    symbolic_taylor_series,
};
use crate::{DomainCondition, ExactConstant, Expr, Symbol};

fn q(n: i64, d: i64) -> Q {
    Q::new(n.into(), d.into())
}
fn scalar(n: i64, d: i64) -> Expr {
    Expr::from_normalized_rational(q(n, d))
}
fn power(x: Expr, n: i64) -> Expr {
    Expr::pow(x, n).unwrap()
}
fn axes() -> (Symbol, Expr, Expr) {
    let x = Symbol::new("x");
    (x.clone(), Expr::from(&x), Expr::symbol("a"))
}

#[test]
fn taylor_handles_transcendental_and_algebraic_coefficients() {
    let (x, t, a) = axes();
    let pi = Expr::exact_constant(ExactConstant::Pi);
    let root = Expr::pow_rational(Expr::integer(2), q(1, 2)).unwrap();
    let f = Expr::apply("sin", [t.clone()]) + &root * Expr::apply("exp", [t.clone()]) + &pi;
    let result = symbolic_taylor_series(&f, &x, &a, 6).unwrap();
    let sin_a = Expr::apply("sin", [a.clone()]);
    let cos_a = Expr::apply("cos", [a.clone()]);
    let exp_a = Expr::apply("exp", [a.clone()]);
    assert_eq!(result.center(), &a);
    assert_eq!(result.coefficient(0), Some(&pi + &sin_a + &root * &exp_a));
    assert_eq!(result.coefficient(1), Some(&cos_a + &root * &exp_a));
    assert_eq!(
        result.coefficient(3),
        Some(scalar(-1, 6) * &cos_a + scalar(1, 6) * &root * &exp_a)
    );
    assert_eq!(result.coefficient(7), None);
    let at_pi = symbolic_taylor_series(&Expr::apply("sin", [t.clone()]), &x, &pi, 3).unwrap();
    assert_eq!(at_pi.coefficient(0), Some(Expr::integer(0)));
    assert_eq!(at_pi.coefficient(3), Some(scalar(1, 6)));
    let at_root = symbolic_taylor_series(&power(t, 2), &x, &root, 1).unwrap();
    assert_eq!(at_root.coefficient(1), Some(Expr::integer(2) * root));
}

#[test]
fn regular_functions_compose_at_a_compound_center() {
    let (x, t, a) = axes();
    let center = Expr::apply("exp", [a]);
    let h = &t - &center;
    let log = Expr::apply("log", [Expr::integer(1) + &h]);
    let composed = Expr::apply("exp", [Expr::apply("sin", [h.clone()])]);
    let series = symbolic_taylor_series(&composed, &x, &center, 4).unwrap();
    assert_eq!(series.coefficient(2), Some(scalar(1, 2)));
    assert_eq!(series.coefficient(3), Some(Expr::integer(0)));
    assert_eq!(series.coefficient(4), Some(scalar(-1, 8)));
    let series = symbolic_taylor_series(&log, &x, &center, 4).unwrap();
    assert_eq!(series.coefficient(4), Some(scalar(-1, 4)));
    let root = Expr::pow_rational(Expr::integer(2) + h, q(1, 2)).unwrap();
    let series = symbolic_taylor_series(&root, &x, &center, 3).unwrap();
    let sqrt_two = Expr::pow_rational(Expr::integer(2), q(1, 2)).unwrap();
    assert_eq!(series.coefficient(3), Some(scalar(1, 128) * sqrt_two));
}

#[test]
fn laurent_recovers_precision_lost_to_poles_and_cancellation() {
    let (x, t, a) = axes();
    let h = &t - &a;
    let f = Expr::apply("sin", [t.clone()]) * power(h.clone(), -3);
    let series = symbolic_laurent_series(&f, &x, &a, 2).unwrap();
    assert_eq!(
        series.coefficient(-3),
        Some(Expr::apply("sin", [a.clone()]))
    );
    assert_eq!(
        series.coefficient(2),
        Some(scalar(1, 120) * Expr::apply("cos", [a.clone()]))
    );
    assert!(
        series
            .domain_conditions()
            .contains(&DomainCondition::NonZero(&a - &t))
    );
    assert!(matches!(
        symbolic_taylor_series(&f, &x, &a, 2),
        Err(SymbolicSeriesError::Pole)
    ));
    let inverse = power(Expr::apply("exp", [h.clone()]) - Expr::integer(1), -1);
    let series = symbolic_laurent_series(&inverse, &x, &a, 3).unwrap();
    assert_eq!(series.coefficient(-1), Some(Expr::integer(1)));
    assert_eq!(series.coefficient(0), Some(scalar(-1, 2)));
    assert_eq!(series.coefficient(3), Some(scalar(-1, 720)));
    let b = Expr::symbol("b");
    let generic = power(&h + &b, -1);
    let series = symbolic_laurent_series(&generic, &x, &a, 4).unwrap();
    assert!(
        series
            .to_expr()
            .domain_conditions()
            .contains(&DomainCondition::NonZero(b))
    );
}

#[test]
fn local_lagrange_reversion_preserves_symbolic_centers() {
    let (x, t, a) = axes();
    let h = &t - &a;
    let f = &h + power(h.clone(), 2) + Expr::integer(5);
    let series = symbolic_taylor_series(&f, &x, &a, 5).unwrap();
    assert_eq!(
        series.inverse_coefficients().unwrap(),
        vec![
            a.clone(),
            Expr::integer(1),
            Expr::integer(-1),
            Expr::integer(2),
            Expr::integer(-5),
            Expr::integer(14)
        ]
    );
    let b = Expr::symbol("b");
    let linear = symbolic_taylor_series(&(b.clone() * t), &x, &a, 3).unwrap();
    assert_eq!(linear.inverse_coefficients().unwrap()[1], power(b, -1));
}

#[test]
fn puiseux_handles_nested_compositions_fractional_poles_and_sparse_large_denominators() {
    let (x, t, a) = axes();
    let h = &t - &a;
    let sqrt = Expr::pow_rational(h.clone(), q(1, 2)).unwrap();
    let f = Expr::apply("exp", [sqrt]) * Expr::pow_rational(h.clone(), q(-2, 3)).unwrap();
    let series = puiseux_series_at(&f, &x, &a, 2).unwrap();
    assert_eq!(series.coefficient_at(&q(-2, 3)), Some(Expr::integer(1)));
    assert_eq!(series.coefficient_at(&q(11, 6)), Some(scalar(1, 120)));
    assert_eq!(series.coefficient_at(&q(7, 3)), None);
    assert!(
        f.domain_conditions()
            .iter()
            .all(|guard| series.to_expr().domain_conditions().contains(guard))
    );
    let nested = Expr::pow_rational(Expr::apply("sqrt", [h.clone()]) + &h, q(1, 2)).unwrap();
    let series = puiseux_series_at(&nested, &x, &a, 2).unwrap();
    assert_eq!(series.coefficient_at(&q(5, 4)), Some(scalar(-1, 8)));
    let huge = q(1, 4_294_967_311);
    let sparse = Expr::pow_rational(h, huge.clone()).unwrap();
    let series = puiseux_series_at(&sparse, &x, &a, 1).unwrap();
    assert_eq!(series.terms(), &[(huge, Expr::integer(1))]);
}

#[test]
fn high_order_series_have_exact_endpoints_and_prefixes() {
    let (x, t, a) = axes();
    let f = Expr::apply("exp", [t]);
    let exp_a = Expr::apply("exp", [a.clone()]);
    let mut previous = Vec::new();
    for order in [64, 256, 1025] {
        let series = symbolic_taylor_series(&f, &x, &a, order).unwrap();
        let factorial: BigInt = (1..=order).map(BigInt::from).product();
        assert_eq!(series.terms().len(), order + 1);
        assert_eq!(&series.terms()[..previous.len()], &previous);
        assert_eq!(
            series.coefficient(order as i64),
            Some(Expr::from_normalized_rational(Q::new(BigInt::one(), factorial)) * &exp_a)
        );
        previous = series.terms().to_vec();
    }
}

#[test]
fn singular_and_nonanalytic_inputs_are_not_silently_regularized() {
    let (x, t, a) = axes();
    let h = &t - &a;
    let cusp = Expr::apply("sqrt", [power(h.clone(), 2)]);
    assert!(matches!(
        symbolic_taylor_series(&cusp, &x, &a, 2),
        Err(SymbolicSeriesError::Ramified)
    ));
    assert!(matches!(
        puiseux_series_at(&cusp, &x, &t, 2),
        Err(SymbolicSeriesError::DependentCenter)
    ));
    for f in [
        Expr::apply("log", [h.clone()]),
        Expr::apply("exp", [power(h, -1)]),
    ] {
        assert!(matches!(
            symbolic_laurent_series(&f, &x, &a, 2),
            Err(SymbolicSeriesError::SingularFunction(_))
        ));
    }
}

#[test]
fn newton_puiseux_lifts_shifted_singularities_through_absolute_order() {
    let (x, t, a) = axes();
    let y = Symbol::new("y");
    let b = Expr::symbol("b");
    let h = &t - &a;
    let delta = Expr::from(&y) - &b;
    let equation = power(delta, 2) - power(h.clone(), 3) * (Expr::integer(1) + &h);
    let sheets = algebraic_puiseux_branches(&equation, &x, &y, [&a, &b], 4).unwrap();
    assert_eq!(sheets.len(), 2);
    for sheet in &sheets {
        let sign = sheet.coefficient_at(&q(3, 2)).unwrap();
        assert_eq!(power(sign.clone(), 2), Expr::integer(1));
        assert_eq!(sheet.coefficient(0), Some(b.clone()));
        assert_eq!(sheet.coefficient_at(&q(5, 2)), Some(scalar(1, 2) * &sign));
        assert_eq!(sheet.coefficient_at(&q(7, 2)), Some(scalar(-1, 8) * sign));
    }
    assert_ne!(sheets[0], sheets[1]);
}

#[test]
fn repeated_newton_steps_and_distinct_sheets_survive_truncation() {
    let (x, t, _) = axes();
    let y = Symbol::new("y");
    let u = Expr::from(&y);
    let zero = Expr::integer(0);
    let equation = power(power(u.clone(), 2) - power(t.clone(), 3), 2) - power(t, 7) * u;
    let sheets = algebraic_puiseux_branches(&equation, &x, &y, [&zero, &zero], 3).unwrap();
    assert_eq!(sheets.len(), 4);
    for sheet in &sheets {
        let lead = sheet.coefficient_at(&q(3, 2)).unwrap();
        assert_eq!(power(lead, 2), Expr::integer(1));
        assert!(!sheet.coefficient_at(&q(11, 4)).unwrap().is_zero());
    }
    let constant = algebraic_puiseux_branches(&equation, &x, &y, [&zero, &zero], 0).unwrap();
    assert_eq!(constant.len(), 4);
    assert!(constant.iter().all(|s| s.terms().is_empty()));
}

#[test]
fn parameterized_binomial_branches_retain_their_radicals_and_guards() {
    let (x, t, a) = axes();
    let y = Symbol::new("y");
    let zero = Expr::integer(0);
    let c = Expr::symbol("c");
    let equation = power(Expr::from(&y), 2) - &c * (&t - &a);
    let sheets = algebraic_puiseux_branches(&equation, &x, &y, [&a, &zero], 3).unwrap();
    let root = Expr::pow_rational(c, q(1, 2)).unwrap();
    assert_eq!(sheets.len(), 2);
    for (sheet, sign) in sheets.iter().zip([1, -1]) {
        assert_eq!(
            sheet.coefficient_at(&q(1, 2)),
            Some(Expr::integer(sign) * root.without_conditions())
        );
        assert!(
            root.domain_conditions()
                .iter()
                .all(|guard| sheet.domain_conditions().contains(guard))
        );
    }
}

#[test]
fn precision_refines_on_the_actual_support_even_at_order_zero() {
    let (x, t, a) = axes();
    let h = &t - &a;
    for step in [q(1, 4_294_967_311), q(1, 3), q(5_000, 1)] {
        let u = Expr::pow_rational(h.clone(), step.clone()).unwrap();
        let inverse = power(Expr::apply("exp", [u]) - Expr::integer(1), -1);
        let series = puiseux_series_at(&inverse, &x, &a, 0).unwrap();
        assert_eq!(
            series.terms(),
            &[(-step, Expr::integer(1)), (q(0, 1), scalar(-1, 2))]
        );
    }
}

#[test]
fn analytic_inverses_and_exact_identity_denominators_are_distinguished() {
    let (x, t, a) = axes();
    let h = &t - &a;
    let cot = Expr::apply("cot", [h.clone()]);
    let series = symbolic_laurent_series(&cot, &x, &a, 3).unwrap();
    assert_eq!(series.coefficient(-1), Some(Expr::integer(1)));
    assert_eq!(series.coefficient(3), Some(scalar(-1, 45)));
    let identity = power(Expr::apply("sin", [h.clone()]), 2) + power(Expr::apply("cos", [h]), 2)
        - Expr::integer(1);
    let quotient = power(identity, -1);
    assert!(matches!(
        symbolic_laurent_series(&quotient, &x, &a, 4),
        Err(SymbolicSeriesError::ZeroDenominator)
    ));
    let constant = symbolic_taylor_series(&a, &x, &a, 0).unwrap();
    assert!(constant.inverse_coefficients().is_err());
}

#[test]
fn cancellation_precedes_work_or_parameter_validation() {
    use crate::{CancellationToken, Cancelled, with_cancellation};
    let (x, t, a) = axes();
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        let error = Err(SymbolicSeriesError::Cancelled(Cancelled::requested()));
        assert_eq!(symbolic_taylor_series(&t, &x, &a, usize::MAX), error);
        assert_eq!(symbolic_laurent_series(&t, &x, &t, usize::MAX), error);
        assert_eq!(puiseux_series_at(&t, &x, &a, usize::MAX), error);
        assert!(matches!(
            algebraic_puiseux_branches(&t, &x, &x, [&a, &a], usize::MAX),
            Err(crate::math::AlgebraicSeriesError::Cancelled(_))
        ));
    });
}
