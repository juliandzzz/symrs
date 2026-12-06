use super::support::*;
use super::*;
use crate::structured_coprime::certifies_coprime_linear_powers;

#[test]
fn algebraic_cancellation_and_strict_domain_guards_are_separate() {
    let x = Expr::symbol("x");
    let denominator = difference(x.clone(), Expr::integer(1));
    let numerator = difference(Expr::pow(x.clone(), 2).expect("square"), Expr::integer(1));
    let quotient = Expr::mul([
        numerator,
        Expr::pow(denominator.clone(), -1).expect("guarded inverse"),
    ]);
    let algebraic =
        RationalFunction::from_expr_algebraic(&quotient).expect("rational expression fragment");
    assert_eq!(
        algebraic,
        RationalFunction::from_polynomial(polynomial(&Expr::add([x.clone(), Expr::integer(1),])))
    );
    let strict = RationalFunction::simplify_expr_preserving_domain(&quotient)
        .expect("domain-preserving rational simplification");
    assert_eq!(strict.as_rational(), None);
    assert_eq!(
        strict.domain_conditions(),
        &[crate::DomainCondition::NonZero(denominator)]
    );
    assert_eq!(
        strict,
        Expr::add([x.clone(), Expr::integer(1)]).with_domain_condition(
            crate::DomainCondition::NonZero(difference(x.clone(), Expr::integer(1)))
        )
    );

    let inverse = Expr::pow(x.clone(), -1).expect("guarded inverse");
    let x_over_x = Expr::mul([x.clone(), inverse.clone()]);
    let algebraic_x_over_x =
        RationalFunction::from_expr_algebraic(&x_over_x).expect("field element");
    assert!(algebraic_x_over_x.is_one());
    assert_eq!(
        RationalFunction::simplify_expr_preserving_domain(&x_over_x)
            .expect("guard preservation")
            .domain_conditions(),
        &[crate::DomainCondition::NonZero(x.clone())]
    );

    let zero_over_x = Expr::mul([Expr::integer(0), inverse]);
    assert!(
        RationalFunction::from_expr_algebraic(&zero_over_x)
            .expect("zero field element")
            .is_zero()
    );
    let strict_zero = RationalFunction::simplify_expr_preserving_domain(&zero_over_x)
        .expect("strict zero simplification");
    assert_eq!(strict_zero.as_rational(), Some(&BigRational::zero()));
    assert_eq!(
        strict_zero.domain_conditions(),
        &[crate::DomainCondition::NonZero(x)]
    );

    let unsupported = Expr::apply("sin", [Expr::symbol("x")]);
    assert!(matches!(
        RationalFunction::simplify_expr_preserving_domain(&unsupported),
        Err(RationalFunctionError::UnsupportedExpression(_))
    ));
}

#[test]
fn multivariate_difference_cancellation_retains_x_neq_y() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let denominator = difference(x.clone(), y.clone());
    let numerator = difference(
        Expr::pow(x.clone(), 2).expect("square"),
        Expr::pow(y.clone(), 2).expect("square"),
    );
    let quotient = Expr::mul([
        numerator,
        Expr::pow(denominator.clone(), -1).expect("guarded inverse"),
    ]);
    let strict = RationalFunction::simplify_expr_preserving_domain(&quotient)
        .expect("supported rational expression");
    assert_eq!(
        strict,
        Expr::add([x.clone(), y.clone()])
            .with_domain_condition(crate::DomainCondition::NonZero(denominator))
    );
    let algebraic =
        RationalFunction::from_expr_algebraic(&quotient).expect("algebraic interpretation");
    assert_eq!(
        algebraic.to_expr().expect("strict expression"),
        Expr::add([x, y])
    );
}

#[test]
fn combines_structurally_coprime_linear_power_denominators_exactly() {
    let variables = ["a", "b", "c", "d", "f", "g"].map(Expr::symbol);
    let left_form = Expr::add(variables.clone());
    let mut right_terms = variables;
    right_terms[0] *= 2;
    let right_form = Expr::add(right_terms);
    let left_denominator = Expr::add([
        Expr::pow(left_form, 5).expect("fifth power"),
        Expr::integer(3),
    ]);
    let right_denominator = Expr::add([
        Expr::pow(right_form, 5).expect("fifth power"),
        Expr::integer(4),
    ]);
    let left = RationalFunction::new(Polynomial::one(), polynomial(&left_denominator))
        .expect("left denominator is nonzero");
    let right = RationalFunction::new(Polynomial::one(), polynomial(&right_denominator))
        .expect("right denominator is nonzero");
    assert!(certifies_coprime_linear_powers(
        left.denominator(),
        right.denominator()
    ));

    let common_denominator = multiply_polynomials(left.denominator(), right.denominator())
        .expect("bounded denominator product");
    let left_product =
        multiply_polynomials(left.numerator(), right.denominator()).expect("left cross-product");
    let right_product =
        multiply_polynomials(right.numerator(), left.denominator()).expect("right cross-product");
    let expected_sum_numerator =
        add_polynomials(&left_product, &right_product).expect("aligned numerator sum");
    let expected_difference_numerator =
        subtract_polynomials(&left_product, &right_product).expect("aligned numerator difference");
    let sum = left.add(&right).expect("exact sum");
    let difference = left.sub(&right).expect("exact difference");
    assert_eq!(sum.numerator(), &expected_sum_numerator);
    assert_eq!(sum.denominator(), &common_denominator);
    assert_eq!(difference.numerator(), &expected_difference_numerator);
    assert_eq!(difference.denominator(), &common_denominator);
}

#[test]
fn rational_function_default_neg_and_from_traits_work() {
    assert_eq!(RationalFunction::default(), RationalFunction::zero());
    let p = Polynomial::from_expr(&Expr::symbol("x")).unwrap();
    let rf = RationalFunction::from(p.clone());
    assert_eq!(rf.numerator(), &p);
    assert_eq!(-&rf, rf.neg());
    let c = RationalFunction::from(BigRational::new(3.into(), 2.into()));
    assert_eq!(c.as_rational(), Some(BigRational::new(3.into(), 2.into())));
}
