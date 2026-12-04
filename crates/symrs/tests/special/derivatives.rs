use symrs::{DomainCondition, Expr, Symbol, differentiate};

#[test]
fn guarded_special_function_derivatives_preserve_domains_and_chain_rules() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");

    let gamma = differentiate(&Expr::apply("Gamma", [x.clone()]), &variable).unwrap();
    assert!(gamma.to_string().contains("gamma(x)"));
    assert!(gamma.to_string().contains("digamma(x)"));
    assert!(gamma.domain_conditions().iter().any(|condition| matches!(
        condition,
        DomainCondition::Predicate { name, .. } if name.as_ref() == "symrs::math::real_gamma_domain"
    )));

    let polygamma = differentiate(
        &Expr::apply(
            "PolyGamma",
            [Expr::integer(1), Expr::mul([Expr::integer(2), x.clone()])],
        ),
        &variable,
    )
    .unwrap();
    assert!(polygamma.to_string().contains("PolyGamma(2, 2*x)"));
    assert!(polygamma.to_string().starts_with("2*"));
    assert!(polygamma.domain_conditions().iter().any(|condition| matches!(
        condition,
        DomainCondition::Predicate { name, .. } if name.as_ref() == "symrs::math::real_polygamma_domain"
    )));

    let log_integral = differentiate(
        &Expr::apply("LogIntegral", [Expr::mul([Expr::integer(3), x.clone()])]),
        &variable,
    )
    .unwrap();
    assert!(log_integral.to_string().contains("log(3*x)^-1"));
    assert!(log_integral.to_string().starts_with("3*"));
    assert!(log_integral.domain_conditions().iter().any(|condition| matches!(
        condition,
        DomainCondition::Predicate { name, .. } if name.as_ref() == "symrs::math::real_log_integral_domain"
    )));

    let erf = differentiate(&Expr::apply("Erfc", [x.clone()]), &variable).unwrap();
    assert!(erf.to_string().contains("exp(-x^2)"));
    assert!(erf.to_string().starts_with("-2*"));
}
