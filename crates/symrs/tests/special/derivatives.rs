use symrs::{DomainCondition, Expr, Symbol, differentiate};

#[test]
fn guarded_special_function_derivatives_preserve_domains_and_chain_rules() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");

    let polygamma = differentiate(
        &Expr::apply(
            "PolyGamma",
            [Expr::integer(1), Expr::mul([Expr::integer(2), x.clone()])],
        ),
        &variable,
    )
    .unwrap();
    assert_eq!(
        polygamma.without_conditions(),
        Expr::mul([
            Expr::integer(2),
            Expr::apply("PolyGamma", [Expr::integer(2), Expr::integer(2) * &x]),
        ])
    );
    assert!(polygamma.domain_conditions().iter().any(|condition| matches!(
        condition,
        DomainCondition::Predicate { name, .. } if name.as_ref() == "symrs::math::real_polygamma_domain"
    )));

    let log_integral = differentiate(
        &Expr::apply("LogIntegral", [Expr::mul([Expr::integer(3), x.clone()])]),
        &variable,
    )
    .unwrap();
    let logarithm = Expr::apply("log", [Expr::integer(3) * &x]);
    assert_eq!(
        log_integral.without_conditions(),
        (Expr::integer(3) * Expr::pow(logarithm, -1).unwrap()).without_conditions()
    );
    assert!(log_integral.domain_conditions().iter().any(|condition| matches!(
        condition,
        DomainCondition::Predicate { name, .. } if name.as_ref() == "symrs::math::real_log_integral_domain"
    )));
}
