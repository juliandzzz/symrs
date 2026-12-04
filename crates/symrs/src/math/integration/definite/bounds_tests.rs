use super::*;
use crate::substitute;
use std::collections::HashMap;

#[test]
fn reciprocal_radical_bound_preserves_strict_parameter_domain() {
    let x = Expr::symbol("x");
    let u = Expr::symbol("u");
    let lower = Expr::integer(0);
    let positive = Predicate::positive(u.clone());
    let domain = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [u.clone()]);
    let mut positive_facts = Assumptions::new();
    positive_facts.assume(positive, true).unwrap();
    for upper in [
        Expr::pow_rational(u.clone(), BigRational::new((-1).into(), 2.into())).unwrap(),
        Expr::pow(Expr::apply("sqrt", [u.clone()]), -1).unwrap(),
    ] {
        for (facts, needs_guard) in [(&Assumptions::new(), true), (&positive_facts, false)] {
            let result = definite_integral_with_bounds(
                &Expr::pow(x.clone(), 2).unwrap(),
                x.as_symbol().unwrap(),
                DefiniteIntegralBound::Finite(&lower),
                DefiniteIntegralBound::Finite(&upper),
                facts,
            )
            .unwrap();
            if needs_guard {
                assert!(
                    result.domain_conditions().contains(&domain)
                        || result
                            .domain_conditions()
                            .contains(&DomainCondition::NonZero(u.clone()))
                );
            }
            let value = substitute(
                &result.without_conditions(),
                &HashMap::from([(u.clone(), Expr::integer(4))]),
            )
            .unwrap();
            assert_eq!(
                crate::math::simplify_elementary(&value)
                    .unwrap()
                    .without_conditions(),
                Expr::rational(1, 24).unwrap()
            );
        }
    }
}

#[test]
fn radical_bound_supports_endpoint_arctangent_and_square_root_primitive() {
    use DefiniteIntegralBound::Finite;
    let x = Expr::symbol("x");
    let u = Expr::symbol("u");
    let upper = Expr::pow_rational(u.clone(), BigRational::new((-1).into(), 2.into())).unwrap();
    let lower = Expr::integer(0);
    let rational = Expr::pow(Expr::integer(1) + Expr::pow(x.clone(), 2).unwrap(), -1).unwrap();
    let radical = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into())).unwrap();
    let values = HashMap::from([(u, Expr::integer(16))]);
    for (source, expected) in [
        (rational, Expr::arctan(Expr::rational(1, 4).unwrap())),
        (radical, Expr::rational(1, 12).unwrap()),
    ] {
        let result = definite_integral_with_bounds(
            &source,
            x.as_symbol().unwrap(),
            Finite(&lower),
            Finite(&upper),
            &Assumptions::new(),
        )
        .unwrap();
        assert_eq!(
            substitute(&result.without_conditions(), &values)
                .unwrap()
                .without_conditions(),
            expected
        );
    }
}

#[test]
fn nonreal_radical_and_complex_bounds_are_rejected() {
    use DefiniteIntegralBound::Finite;
    let x = Expr::symbol("x");
    let reversed =
        Expr::pow_rational(Expr::symbol("u"), BigRational::new((-1).into(), 2.into())).unwrap();
    for upper in [Expr::apply("sqrt", [Expr::integer(-1)]), Expr::symbol("I")] {
        assert!(matches!(
            definite_integral_with_bounds(
                &x,
                x.as_symbol().unwrap(),
                Finite(&Expr::integer(0)),
                Finite(&upper),
                &Assumptions::new()
            ),
            Err(DefiniteIntegralError::Unsupported(
                DefiniteIntegralUnsupported::Bounds
            ))
        ));
    }
    assert!(matches!(
        definite_integral_with_bounds(
            &x,
            x.as_symbol().unwrap(),
            Finite(&reversed),
            Finite(&Expr::integer(0)),
            &Assumptions::new()
        ),
        Err(DefiniteIntegralError::Unsupported(
            DefiniteIntegralUnsupported::InvalidInterval
        ))
    ));
}
