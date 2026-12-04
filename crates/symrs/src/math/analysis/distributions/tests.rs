use crate::{
    Assumptions, DomainCondition, Expr, Piecewise, PiecewiseEvaluation, Predicate, Symbol,
    parse_expr,
};

use super::*;

fn e(source: &str) -> Expr {
    parse_expr(source).unwrap_or_else(|error| panic!("invalid fixture {source:?}: {error}"))
}

#[test]
fn elementary_jump_and_delta_derivatives() {
    let x = Symbol::new("x");
    for (input, order, expected) in [
        ("Heaviside(x)", 1, "DiracDelta(x)"),
        ("Heaviside(2-2*x)", 2, "-DiracDelta(x-1, 1)"),
        ("abs(x)", 1, "2*Heaviside(x)-1"),
        ("abs(x)", 2, "2*DiracDelta(x)"),
        ("Abs(2-2*x)", 3, "4*DiracDelta(x-1, 1)"),
        ("3*x^2 + 5*Heaviside(x)", 2, "6 + 5*DiracDelta(x, 1)"),
        ("DiracDelta(2-2*x, 1)", 2, "-1/4*DiracDelta(x-1, 3)"),
    ] {
        assert_eq!(
            distributional_derivative(&e(input), &x, order).unwrap(),
            e(expected),
            "{input}"
        );
    }
    let sign = distributional_derivative(&e("abs(x)"), &x, 1).unwrap();
    assert_eq!(
        distributional_derivative(&sign, &x, 1).unwrap(),
        e("2*DiracDelta(x)")
    );
    let scaled_sign = distributional_derivative(&e("3*abs(2-2*x)"), &x, 1).unwrap();
    assert_eq!(
        distributional_derivative(&scaled_sign, &x, 1).unwrap(),
        e("12*DiracDelta(x-1)")
    );
    assert_eq!(
        dirac_delta_derivative(&e("2-2*x"), &x, 0).unwrap(),
        e("1/2*DiracDelta(x-1)")
    );
    assert_eq!(
        dirac_delta_derivative(&e("2-2*x"), &x, 3).unwrap(),
        e("-1/16*DiracDelta(x-1, 3)")
    );
}

#[test]
fn sifting_uses_the_derivative_sign_and_affine_jacobian() {
    let x = Symbol::new("x");
    for (test, argument, order, expected) in [
        ("x^3", "x-2", 1, "-12"),
        ("x^3", "x-2", 2, "12"),
        ("x^3", "2*x-4", 1, "-3"),
        ("x^3", "4-2*x", 1, "3"),
        ("x^3", "4-2*x", 2, "3/2"),
        ("x^-1", "x-2", 1, "1/4"),
        ("cos(x)", "x", 2, "-1"),
    ] {
        assert_eq!(
            sift_dirac_delta_derivative(&e(test), &e(argument), &x, order).unwrap(),
            e(expected)
        );
    }
}

#[test]
fn ordered_piecewise_uses_right_minus_left_jets_and_ignores_point_values() {
    let x = Symbol::new("x");
    let source = Piecewise::new(
        [
            (e("Heaviside(x)"), Predicate::equal(e("x"), e("0"))),
            (e("x^2"), Predicate::negative(e("x"))),
            (e("2*x+3"), Predicate::negative(e("x-1"))),
            (e("log(x)"), Predicate::negative(e("x"))),
        ],
        Some(e("4*x")),
    )
    .unwrap();
    let first = piecewise_distributional_derivative(&source, &x, 1).unwrap();
    assert_eq!(first.singular(), &e("3*DiracDelta(x)-DiracDelta(x-1)"));
    assert_eq!(first.regular().branches()[0].value, e("2*x"));
    assert_eq!(first.regular().branches()[1].value, e("2"));
    assert_eq!(first.regular().default(), Some(&e("4")));
    let second = piecewise_distributional_derivative(&source, &x, 2).unwrap();
    assert_eq!(
        second.singular(),
        &e("3*DiracDelta(x,1)-DiracDelta(x-1,1)+2*DiracDelta(x)+2*DiracDelta(x-1)")
    );
    let third = piecewise_distributional_derivative(&source, &x, 3).unwrap();
    assert_eq!(
        third.singular(),
        &e(
            "3*DiracDelta(x,2)-DiracDelta(x-1,2)+2*DiracDelta(x,1)+2*DiracDelta(x-1,1)-2*DiracDelta(x)"
        )
    );
}

#[test]
fn continuous_piecewise_cusp_has_only_a_second_derivative_delta() {
    let x = Symbol::new("x");
    let source = Piecewise::new(
        [
            (e("x"), Predicate::nonnegative(e("3*x"))),
            (e("-x"), Predicate::positive(e("-x"))),
        ],
        None,
    )
    .unwrap();
    let first = piecewise_distributional_derivative(&source, &x, 1).unwrap();
    assert!(first.singular().is_zero());
    let mut at_zero = Assumptions::new();
    at_zero
        .assume(Predicate::equal(e("x"), e("0")), true)
        .unwrap();
    assert!(
        matches!(first.regular().evaluate(&at_zero), PiecewiseEvaluation::Selected { value, .. } if value == e("1"))
    );
    let second = piecewise_distributional_derivative(&source, &x, 2).unwrap();
    assert_eq!(second.singular(), &e("2*DiracDelta(x)"));
}

#[test]
fn factored_interval_predicate_produces_an_ordered_box_jump() {
    let x = Symbol::new("x");
    let source = Piecewise::new(
        [(e("1"), Predicate::positive(e("x*(1-x)*(x-2)^2")))],
        Some(e("0")),
    )
    .unwrap();
    let first = piecewise_distributional_derivative(&source, &x, 1).unwrap();
    assert_eq!(first.singular(), &e("DiracDelta(x)-DiracDelta(x-1)"));
}

#[test]
fn piecewise_rational_smoothness_is_certified_on_the_active_cells() {
    let x = Symbol::new("x");
    let source = Piecewise::new(
        [(e("(x-1)^-1"), Predicate::negative(e("x")))],
        Some(e("sin(x)")),
    )
    .unwrap();
    let first = piecewise_distributional_derivative(&source, &x, 1).unwrap();
    assert_eq!(first.singular(), &e("DiracDelta(x)"));
    assert_eq!(first.regular().default(), Some(&e("cos(x)")));
    let source =
        Piecewise::new([(e("(x+1)^-1"), Predicate::negative(e("x")))], Some(e("0"))).unwrap();
    assert_eq!(
        piecewise_distributional_derivative(&source, &x, 1),
        Err(DistributionError::NotSmooth)
    );
}

#[test]
fn principal_value_and_boundary_values_distinguish_signed_and_unsigned_scaling() {
    let x = Symbol::new("x");
    assert_eq!(
        principal_value_reciprocal(&e("x"), &x).unwrap(),
        e("PrincipalValueReciprocal(x)")
    );
    let argument = e("2-2*x");
    assert_eq!(
        principal_value_reciprocal(&argument, &x).unwrap(),
        e("-1/2*PrincipalValueReciprocal(x-1)")
    );
    assert_eq!(
        sokhotski_plemelj(&argument, &x, BoundarySide::Upper).unwrap(),
        e("-1/2*PrincipalValueReciprocal(x-1)-1/2*I()*Pi()*DiracDelta(x-1)")
    );
    assert_eq!(
        sokhotski_plemelj(&argument, &x, BoundarySide::Lower).unwrap(),
        e("-1/2*PrincipalValueReciprocal(x-1)+1/2*I()*Pi()*DiracDelta(x-1)")
    );
}

#[test]
fn hilbert_transform_exact_pairs_and_linearity() {
    let x = Symbol::new("x");
    for (input, expected) in [
        ("3 + 2*sin(2*x+b) - cos(-3*x)", "-2*cos(2*x+b)+sin(-3*x)"),
        ("cos(Pi()*x)", "sin(Pi()*x)"),
        ("DiracDelta(x-2)", "PrincipalValueReciprocal(x-2)*Pi()^-1"),
        ("PrincipalValueReciprocal(x-2)", "-Pi()*DiracDelta(x-2)"),
        ("(x^2+1)^-1", "x*(x^2+1)^-1"),
        ("x*(x^2+1)^-1", "-(x^2+1)^-1"),
        ("(x-3)*(4*x^2-24*x+52)^-1", "-2*(4*x^2-24*x+52)^-1"),
        ("((x-3)^2+4)^-1", "1/2*(x-3)*((x-3)^2+4)^-1"),
    ] {
        assert_eq!(
            hilbert_transform(&e(input), &x).unwrap(),
            e(expected),
            "{input}"
        );
    }
    let half = BigRational::new(1.into(), 2.into());
    let sqrt_two = Expr::pow_rational(Expr::integer(2), half.clone()).unwrap();
    let inverse_sqrt_two = Expr::pow_rational(Expr::integer(2), -half).unwrap();
    let lorentzian = e("(x^2+2)^-1");
    let conjugate = e("x*(x^2+2)^-1");
    assert_eq!(
        hilbert_transform(&lorentzian, &x).unwrap(),
        inverse_sqrt_two * &conjugate
    );
    assert_eq!(
        hilbert_transform(&conjugate, &x).unwrap(),
        -sqrt_two * lorentzian
    );
}

#[test]
fn kramers_kronig_recovers_both_parts_of_an_upper_half_plane_response() {
    let x = Symbol::new("x");
    let real = e("x*(x^2+1)^-1");
    let imaginary = e("-(x^2+1)^-1");
    assert_eq!(
        kramers_kronig(&real, &x, KramersKronigInput::Real).unwrap(),
        imaginary
    );
    assert_eq!(
        kramers_kronig(&imaginary, &x, KramersKronigInput::Imaginary).unwrap(),
        real
    );
}

#[test]
fn unsupported_inputs_fail_closed() {
    let x = Symbol::new("x");
    for argument in [e("0"), e("x^2"), e("a*x"), e("I()*x")] {
        assert_eq!(
            dirac_delta_derivative(&argument, &x, 0),
            Err(DistributionError::InvalidAffineArgument)
        );
        assert_eq!(
            principal_value_reciprocal(&argument, &x),
            Err(DistributionError::InvalidAffineArgument)
        );
        assert_eq!(
            sokhotski_plemelj(&argument, &x, BoundarySide::Upper),
            Err(DistributionError::InvalidAffineArgument)
        );
    }
    for malformed in ["DiracDelta(x,-1)", "DiracDelta(x,1/2)", "DiracDelta(x,n)"] {
        assert_eq!(
            distributional_derivative(&e(malformed), &x, 1),
            Err(DistributionError::InvalidDeltaOrder)
        );
    }
    let order = MAX_DISTRIBUTION_ORDER + 1;
    assert_eq!(
        distributional_derivative(&e("x"), &x, order),
        Err(DistributionError::OrderLimit { order })
    );
    assert_eq!(
        distributional_derivative(&e("DiracDelta(x,16)"), &x, 1),
        Err(DistributionError::OrderLimit { order })
    );
    assert_eq!(
        distributional_derivative(&e("x*Heaviside(x)"), &x, 1),
        Err(DistributionError::UnsupportedDistribution)
    );
    assert!(sift_dirac_delta_derivative(&e("x^-1"), &e("x"), &x, 1).is_err());
    assert!(sift_dirac_delta_derivative(&e("abs(x)"), &e("x"), &x, 1).is_err());
    assert!(hilbert_transform(&e("x^-1"), &x).is_err());
    assert!(hilbert_transform(&e("x^-1").without_conditions(), &x).is_err());
    assert!(hilbert_transform(&e("(x^2-1)^-1"), &x).is_err());
    assert!(hilbert_transform(&e("sin(a*x)"), &x).is_err());
    assert!(hilbert_transform(&e("cos(I()*x)"), &x).is_err());
    let guarded = e("sin(x)").with_domain_condition(DomainCondition::predicate("opaque", [e("x")]));
    assert_eq!(
        hilbert_transform(&guarded, &x),
        Err(DistributionError::NotSmooth)
    );
    assert_eq!(
        distributional_derivative(&guarded, &x, 1),
        Err(DistributionError::NotSmooth)
    );
    assert!(kramers_kronig(&e("I()*x*(x^2+1)^-1"), &x, KramersKronigInput::Real).is_err());
}

#[test]
fn unsupported_or_incomplete_piecewise_partitions_fail_closed() {
    let x = Symbol::new("x");
    let incomplete = Piecewise::new([(e("x"), Predicate::positive(e("x")))], None).unwrap();
    assert_eq!(
        piecewise_distributional_derivative(&incomplete, &x, 1),
        Err(DistributionError::UncoveredPiecewiseInterval)
    );
    let nonlinear =
        Piecewise::new([(e("x"), Predicate::negative(e("x^2-1")))], Some(e("0"))).unwrap();
    assert_eq!(
        piecewise_distributional_derivative(&nonlinear, &x, 1),
        Err(DistributionError::UnsupportedPiecewiseCondition { branch: 0 })
    );
    let singular_trace =
        Piecewise::new([(e("x^-1"), Predicate::negative(e("x")))], Some(e("0"))).unwrap();
    assert_eq!(
        piecewise_distributional_derivative(&singular_trace, &x, 1),
        Err(DistributionError::NotSmooth)
    );
}
