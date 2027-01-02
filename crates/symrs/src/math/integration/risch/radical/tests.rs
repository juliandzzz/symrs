use super::*;
use crate::parse_expr;

fn check(text: &str) {
    let x = Symbol::new("x");
    let f = parse_expr(text).unwrap();
    let result =
        integrate(&f, &x, RischLimits::unbounded()).unwrap_or_else(|e| panic!("{text}: {e}"));
    let primitive = result.unwrap_or_else(|| panic!("no primitive for {text}"));
    assert!(verifies(&f, &primitive, &x), "{text}: {primitive}");
    assert!(!verifies(&f, &(primitive + Expr::from(&x)), &x));
}

#[test]
fn algebraic_part_uses_hermite_poles_and_weight_at_infinity() {
    for input in [
        "sqrt(x^2+3*x+4)",
        "sqrt(4-x^2)^-1",
        "x*sqrt(2*x^2+3)^-1",
        "x^4*sqrt(1+x^5)^-1",
        "rational_power(1+x^2,-3/2)",
        "sqrt(1+x^3)*x^-1",
        "(1+x^2)*((1-x^2)*sqrt(1+x^4))^-1",
        "(1-x^2)*((1+x^2)*sqrt(1+x^4))^-1",
    ] {
        check(input);
    }
}

#[test]
fn affine_real_roots_preserve_degree_and_branch() {
    for input in [
        "rational_power(2*x-3,2/3)",
        "rational_power(3-4*x,-7/3)",
        "x*rational_power(x+1,5/7)",
        "(1+sqrt(x))^-1",
        "(1+rational_power(x,1/3))^-1",
        "rational_power(x,1/3)*log(x)",
    ] {
        check(input);
    }
}

#[test]
fn radical_base_can_be_an_elementary_coordinate() {
    for text in [
        "x^-1*sqrt(log(x))",
        "sqrt(1+exp(x))",
        "cos(x)*sqrt(sin(x))",
        "(1+x^2)^-1*rational_power(arctan(x),2/3)",
    ] {
        check(text);
    }
}

#[test]
fn sparse_branch_polynomials_need_no_degree_guess() {
    for n in [32, 96, 256] {
        check(&format!("x^{n}*sqrt(1+x^{})^-1", n + 1));
    }
}

#[test]
fn polynomial_pell_unit_can_have_high_degree() {
    check("x^2*sqrt(1+x^6)^-1");
    check("(2*x+1)*sqrt(1-(x^2+x)^2)^-1");
}

#[test]
fn circle_charts_retain_the_signed_sheet() {
    for text in [
        "cos(x)^2*sqrt(cos(x)^4+cos(x)^2+1)^-1",
        "sin(x)*sqrt(1-sin(x)^6)^-1",
        "sec(x)*sqrt(sec(x)^4-1)^-1",
        "sqrt(sin(x))*(1+sin(x)^2)^-1",
    ] {
        check(text);
    }
}

#[test]
fn lifted_sheets_at_a_quadratic_prime() {
    for text in [
        "tan(x)*sqrt(1+tan(x)^4)",
        "tan(x)*sqrt(1+tan(x)^4)^-1",
        "tan(x)*sqrt(sec(x)^3+1)^-1",
    ] {
        check(text);
    }
}

#[test]
fn conic_residues_share_a_quadratic_constant_field() {
    check("sqrt(tan(x)^2+2*tan(x)+2)");
}

#[test]
fn circle_charts_keep_primitive_generators() {
    for text in [
        "log(sin(x))*(1+sin(x))^-1",
        "log(sin(x))*sqrt(1+sin(x))",
        "sin(x)*arctan(sqrt(sec(x)-1))",
    ] {
        check(text);
    }
}

#[test]
fn circle_checker_does_not_conflate_cosine_with_a_principal_root() {
    let x = Symbol::new("x");
    let f = parse_expr("sqrt(1-sin(x)^2)").unwrap();
    assert!(!verifies(&f, &crate::sin(Expr::from(&x)), &x));
}

#[test]
fn mixed_tower_simultaneously_solves_all_primitive_blocks() {
    for input in [
        "arcsin(x)*log(x)",
        "x*arcsin(x)*sqrt(1-x^2)^-1",
        "arcsin(x)*sqrt(1-x^2)^-1",
        "arcsin(x)*(1+sqrt(1-x^2))^-1",
        "arcsin(x)*(x^2*sqrt(1-x^2))^-1",
        "x*arctan(x)*sqrt(1+x^2)^-1",
        "x*arctan(x)*sqrt(1-x^2)^-1",
        "arctan(x)*(x^2*sqrt(1+x^2))^-1",
        "x*log(x+sqrt(x^2-1))*sqrt(x^2-1)^-1",
        "x^3*exp(arcsin(x))*sqrt(1-x^2)^-1",
        "x*log(1+x^2)*log(x+sqrt(1+x^2))*sqrt(1+x^2)^-1",
    ] {
        check(input);
    }
}

#[test]
fn unresolved_curves_are_not_negative_decisions() {
    let x = Symbol::new("x");
    for text in ["sqrt(x^3+1)^-1", "sqrt(x^5-x+1)", "arcsin(x*sqrt(1-x^2))"] {
        let input = parse_expr(text).unwrap();
        assert_eq!(
            integrate(&input, &x, RischLimits::unbounded()).unwrap(),
            None
        );
    }
}

#[test]
fn limits_are_checked_before_solving() {
    let x = Symbol::new("x");
    let input = parse_expr("x^3*arcsin(x)*sqrt(1-x^2)^-1").unwrap();
    for limits in [
        RischLimits::unbounded().with_max_degree(2),
        RischLimits::unbounded().with_max_extensions(0),
        RischLimits::unbounded().with_max_rde_degree(1),
    ] {
        assert!(matches!(
            integrate(&input, &x, limits),
            Err(RischError::Unsupported(RischUnsupported::Limit(_)))
        ));
    }
}
