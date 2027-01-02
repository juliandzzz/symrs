use super::super::{
    RischError, integrate_liouvillian, integrate_liouvillian_with_limits, integrate_risch,
};
use super::*;
use crate::math::real_power;
use crate::math::simplify::{BridgeOptions, together_expr};
use crate::{DomainCondition, exp};
use std::time::Duration;

#[test]
fn special_extension_preserves_the_elementary_obstruction() {
    let x = Expr::symbol("x");
    let symbol = x.as_symbol().unwrap();
    for (f, head) in [
        (exp(-pow(&x, 2)), "erf"),
        (exp(&x) * pow(&x, -1), "ExpIntegralEi"),
        (pow(&ln(&x), -1), "LogIntegral"),
    ] {
        let RischOutcome::ProvablyNonElementary(certificate) = integrate_risch(&f, symbol).unwrap()
        else {
            panic!("lost elementary decision for {f}")
        };
        assert!(certificate.verify().unwrap());
        check(f, head);
    }
    assert!(matches!(
        integrate_liouvillian(&exp(&x), symbol).unwrap(),
        RischOutcome::Elementary(_)
    ));
}

#[test]
fn non_affine_pullbacks_with_independent_parameter_prefactors() {
    let x = Expr::symbol("x");
    let u = pow(&x, 3) + &x + 2;
    let du = 3 * pow(&x, 2) + 1;
    let c = (Expr::symbol("a") + 1) * Expr::rational(-7, 3).unwrap();
    let one_over_u = pow(&u, -1);
    for (f, head) in [
        (exp(-pow(&u, 2)), "erf"),
        (exp(&u) * &one_over_u, "ExpIntegralEi"),
        (pow(&ln(&u), -1), "LogIntegral"),
        (sin(&u) * &one_over_u, "SinIntegral"),
        (cos(&u) * &one_over_u, "CosIntegral"),
        (
            Expr::pow_rational(
                u.clone(),
                num_rational::BigRational::new(2.into(), 5.into()),
            )
            .unwrap()
                * exp(-&u),
            "Gamma",
        ),
        (ln(1 - &u) * &one_over_u, "PolyLog"),
    ] {
        check(&c * &du * f, head);
    }
}

#[test]
fn exact_laurent_reduction_leaves_only_the_simple_pole() {
    let x = Expr::symbol("x");
    check((pow(&x, 6) + 2 * &x + 1) * exp(-pow(&x, 2)), "erf");
    check(pow(&x, -4) * exp(&x), "ExpIntegralEi");
    check(pow(&ln(&x), -4), "LogIntegral");
    check(pow(&x, -4) * sin(&x), "CosIntegral");
    check(pow(&x, -2) * cos(&x), "SinIntegral");
    check((pow(&x, -1) + &x + 1) * sin(&x), "SinIntegral");
}

#[test]
fn shifted_poles_and_completed_quadratics() {
    let x = Expr::symbol("x");
    let shifted = pow(&(&x - 3), -2) * exp(2 * &x);
    special(shifted, "ExpIntegralEi");
    special((&x + 1) * exp(-2 * pow(&x, 2) + 8 * &x - 3), "erf");
    check(exp(pow(&x, 2)), "Erfi");
    special(exp(pow(&Expr::symbol("b"), 2) * pow(&x, 2)), "Erfi");
    check(ln(&x) * pow(&(&x + 2), -1), "PolyLog");
}

#[test]
fn incomplete_gamma_allows_fixed_nonintegral_and_symbolic_orders() {
    let x = Expr::symbol("x");
    let a = Expr::symbol("a");
    let u = exp(&x);
    check(real_power(u.clone(), a - 1) * exp(-&u) * &u, "Gamma");
    for n in [3, 4, 17] {
        let value = special(exp(-pow(&x, n)), "Gamma");
        let shape = Expr::rational(1, n).unwrap();
        assert!(value.without_conditions().subexprs().any(|node| {
            matches!(node.view(), ExprView::Function { function, args: [s, _] } if function.name()=="Gamma" && *s == shape)
        }));
    }
}

#[test]
fn polynomial_logarithmic_weights_replay_on_the_positive_branch() {
    let x = Expr::symbol("x");
    let source = (&x + 3 * pow(&x, 2)) * pow(&ln(&x), -1);
    let value = special(source.clone(), "LogIntegral");
    assert!(value.domain_conditions().contains(&positive(&x)));
    let derivative = differentiate(&value, &Symbol::new("x"))
        .unwrap()
        .without_conditions();
    let identities = std::collections::HashMap::from([
        (ln(pow(&x, 2)), 2 * ln(&x)),
        (ln(pow(&x, 3)), 3 * ln(&x)),
    ]);
    let normalized = symrs_core::substitute(&derivative, &identities).unwrap();
    assert!(
        together_expr(&(normalized - source), BridgeOptions::default())
            .unwrap()
            .is_zero()
    );
}

#[test]
fn gamma_scaling_keeps_real_powers_on_their_original_bases() {
    let x = Expr::symbol("x");
    let s = Expr::symbol("s");
    special(crate::sqrt(&x) * exp(-&x), "Gamma");
    let value = special(
        real_power(x.clone(), &s - 1) * exp(-2 * pow(&x, 3)),
        "Gamma",
    );
    let shape = s.div(&Expr::from(3)).unwrap();
    assert!(value.without_conditions().subexprs().any(|node| {
        matches!(node.view(), ExprView::Function { function, args: [s, _] } if function.name() == "Gamma" && *s == shape)
    }));
}

#[test]
fn sparse_high_degree_profile_and_long_recurrence_have_no_fixed_cutoff() {
    let x = Expr::symbol("x");
    let a = Expr::symbol("a");
    check(a * pow(&x, 64) * exp(-pow(&x, 2)), "erf");
    special(exp(-pow(&x, 257)), "Gamma");
}

#[test]
fn mixed_sum_preserves_every_source_guard_and_avoids_coordinate_aliases() {
    let x = Expr::symbol("x");
    let c = Expr::symbol("risch::moment0");
    let guard = DomainCondition::predicate("caller::condition", [Expr::symbol("risch::moment1")]);
    let f = (&c * pow(&x, 2) * exp(-pow(&x, 2)) + sin(&x) * pow(&x, -1) + pow(&x, 3))
        .with_domain_condition(guard.clone());
    let primitive = check(f, "erf");
    assert!(primitive.domain_conditions().contains(&guard));
    assert!(primitive.contains_symbol(c.as_symbol().unwrap()));
    assert!(has(&primitive, "SinIntegral"));
}

#[test]
fn rejects_nonconstant_scales_and_uncertified_combinations() {
    let x = Expr::symbol("x");
    for f in [
        exp(-pow(&x, 2)) * ln(&x),
        exp(pow(&Expr::symbol("b"), 2) * pow(&x, 4)),
        cos(pow(&x, 2)) * pow(&(&x + 1), -1),
        real_power(x.clone(), x.clone()) * exp(-&x),
        sin(&x) * pow(&x, -1) + Expr::apply("unknown", [x.clone()]),
        ln(1 - pow(&x, 2)) * pow(&(&x + 1), -1),
    ] {
        let result = integrate_liouvillian(&f, x.as_symbol().unwrap()).unwrap();
        assert!(
            !matches!(result, RischOutcome::Special(_)),
            "{f}: {result:?}"
        );
    }
}

#[test]
fn local_primitives_respect_source_guards_limits_and_cancellation() {
    let x = Expr::symbol("x");
    let symbol = x.as_symbol().unwrap();
    let guard = DomainCondition::NonZero(x.clone());
    let source = sin(&x).with_domain_condition(guard.clone());
    let RischOutcome::Elementary(value) = integrate_liouvillian(&source, symbol).unwrap() else {
        panic!("expected a local sine primitive");
    };
    assert!(value.domain_conditions().contains(&guard));
    let cancelled =
        symrs_core::with_timeout(Duration::ZERO, || integrate_liouvillian(&source, symbol));
    assert!(matches!(cancelled, Err(RischError::Cancelled(_))));
    for (input, limits) in [
        (source, RischLimits::unbounded().with_max_extensions(0)),
        (exp(&x), RischLimits::unbounded().with_max_extensions(0)),
        (pow(&x, 7), RischLimits::unbounded().with_max_degree(6)),
    ] {
        assert!(
            matches!(
                integrate_liouvillian_with_limits(&input, symbol, limits).unwrap(),
                RischOutcome::Unsupported(RischUnsupported::Limit(_))
            ),
            "{input}: {limits:?}"
        );
    }
}

#[test]
fn special_sum_can_include_local_elementary_terms() {
    let x = Expr::symbol("x");
    let value = check(exp(-pow(&x, 2)) + sin(&x), "erf");
    assert!(has(&value, "cos"));
}

#[test]
fn respects_explicit_budgets_and_cancellation() {
    let x = Expr::symbol("x");
    let symbol = x.as_symbol().unwrap();
    let f = sin(&x) * pow(&x, -7);
    for limits in [
        RischLimits::unbounded().with_max_extensions(0),
        RischLimits::unbounded().with_max_degree(6),
        RischLimits::unbounded().with_max_rde_degree(1),
    ] {
        assert!(matches!(
            integrate_liouvillian_with_limits(&f, symbol, limits).unwrap(),
            RischOutcome::Unsupported(RischUnsupported::Limit(_))
        ));
    }
    let cancelled = symrs_core::with_timeout(Duration::ZERO, || integrate_liouvillian(&f, symbol));
    assert!(matches!(cancelled, Err(RischError::Cancelled(_))));
    check(f, "SinIntegral");
}

fn pow(base: &Expr, k: i64) -> Expr {
    base.pow_i64(k).unwrap()
}

fn has(value: &Expr, head: &str) -> bool {
    value.without_conditions().subexprs().any(
        |node| matches!(node.view(), ExprView::Function { function, .. } if function.name()==head),
    )
}

fn special(f: Expr, head: &str) -> Expr {
    let x = Symbol::new("x");
    let result = integrate_liouvillian(&f, &x).unwrap_or_else(|error| panic!("{f}: {error}"));
    let RischOutcome::Special(value) = result else {
        panic!("expected {head} for {f}, got {result:?}")
    };
    assert!(has(&value, head), "missing {head} in {value} for {f}");
    assert!(
        f.domain_conditions()
            .iter()
            .all(|guard| value.domain_conditions().contains(guard))
    );
    value
}

fn check(f: Expr, head: &str) -> Expr {
    let value = special(f.clone(), head);
    let residual = differentiate(&value, &Symbol::new("x")).unwrap() - &f;
    let reduced = together_expr(&residual, BridgeOptions::default()).unwrap();
    assert!(reduced.is_zero(), "D({value}) - ({f}) = {reduced}");
    value
}
