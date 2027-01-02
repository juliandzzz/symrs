use super::*;
use crate::{diff, parse_expr};

fn solve(input: &str, special: bool) -> Expr {
    let x = Symbol::new("x");
    let expression = parse_expr(input).unwrap_or_else(|e| panic!("{input}: {e}"));
    let result = integrate(&expression, &x, RischLimits::unbounded()).unwrap();
    let primitive = match result {
        Some(RischOutcome::Special(value)) if special => value,
        Some(RischOutcome::Elementary(value)) if !special => value,
        other => panic!("{input}: unexpected {other:?}"),
    };
    assert!(
        radical::verifies(&expression, &primitive, &x),
        "{input}: {primitive}"
    );
    primitive
}

#[test]
fn euler_uses_real_branches_and_reduces_repeated_poles() {
    for input in [
        "sqrt(1+x^2)^-1",
        "sqrt(1-x^2)",
        "x^-2*sqrt(x^2+1)^-1",
        "(x+sqrt(x^2+1))^-1",
        "sqrt(2*x+1)*(x+1)^-1",
    ] {
        solve(input, false);
    }
}

#[test]
fn cubic_and_quartic_reduce_to_symmetric_forms() {
    for input in [
        "sqrt(x^3-x)^-1",
        "x*sqrt(x^3-x)^-1",
        "sqrt((x-1)*(x-2)*(x-3)*(x-4))^-1",
        "(1+x^2)*((x+1)*sqrt((x-1)*(x-2)*(x-3)*(x-4)))^-1",
    ] {
        solve(input, true);
    }
}

#[test]
fn unrelated_carlson_velocities_are_rejected() {
    let x = Symbol::new("x");
    let arg = Expr::from(&x);
    let wrong = Expr::apply("CarlsonRF", [arg.clone(), arg + 1, Expr::integer(1)]);
    assert!(diff(&wrong, &x).is_err());
}

#[test]
fn central_real_chart_is_defined_at_the_origin() {
    use std::collections::HashMap;
    let primitive = solve("sqrt((1-x^2)*(1-1/4*x^2))^-1", true);
    let origin = HashMap::from([(Expr::symbol("x"), Expr::integer(0))]);
    let value = symrs_core::substitute(&primitive, &origin).unwrap();
    assert!(value.is_zero(), "{primitive}");
    solve("(1+x^2)*((x+3)*sqrt((1-x^2)*(1-1/4*x^2)))^-1", true);
}

#[test]
fn conjugate_pairs_use_real_arguments() {
    for input in [
        "sqrt(x^4+1)^-1",
        "sqrt(1-x^4)^-1",
        "sqrt(x^4-1)^-1",
        "(1+x^2)*((x+2)*sqrt(x^4-1))^-1",
        "x*sqrt(1+x^3)^-1",
        "x^2*sqrt(1+x^4)^-1",
        "((x+2)*sqrt(1+x^4))^-1",
    ] {
        solve(input, true);
    }
}

#[test]
fn mixed_poles_and_moments_are_reduced_exactly() {
    for input in [
        "(1+x^6)*((x+2)^3*x^2*sqrt(x^3-x))^-1",
        "x^2*sqrt(x*(x-1)*(x+2)*(x+4))^-1",
        "sqrt(1-x^4)",
        "(x+1)^-1+(1+x)*sqrt(x^3-x)",
    ] {
        solve(input, true);
    }
}

#[test]
fn square_free_model_controls_the_genus_without_losing_the_sheet() {
    solve("sqrt((x-2)^2*(1+x^2))^-1", false);
    solve("sqrt((1+x^2)*(1+x)^-1)", true);
    solve("sqrt((x+1)^2)", false);
    solve("sqrt(1-x^2)^-1*sqrt(1-1/4*x^2)^-1", true);
    let x = Symbol::new("x");
    let higher = parse_expr("sqrt(1+x^5)^-1").unwrap();
    assert!(
        integrate(&higher, &x, RischLimits::unbounded())
            .unwrap()
            .is_none()
    );
    let cubic = parse_expr("sqrt(x^3-x)^-1").unwrap();
    assert!(matches!(
        integrate(&cubic, &x, RischLimits::unbounded().with_max_degree(2)),
        Err(super::super::RischError::Unsupported(
            RischUnsupported::Limit(_)
        ))
    ));
}

#[test]
fn exact_terms_on_elliptic_curves_need_no_special_function() {
    solve("(3*x^2-1)*sqrt(x^3-x)^-1", false);
    solve("x*sqrt(1+x^4)^-1", false);
}

#[test]
fn diagonal_symmetric_forms_have_their_defining_normalization() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    for (name, arity, m) in [
        ("CarlsonRC", 2, 1),
        ("CarlsonRF", 3, 1),
        ("CarlsonRD", 3, 3),
        ("CarlsonRJ", 4, 3),
    ] {
        let diagonal = Expr::apply(name, vec![x.clone(); arity]);
        let source =
            Expr::pow_rational(x.clone(), BigRational::new((-m).into(), 2.into())).unwrap();
        let expected = diff(&source, &variable).unwrap();
        assert!(radical::verifies(&expected, &diagonal, &variable), "{name}");
    }
}
