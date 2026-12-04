use super::{LaurentDomain, LaurentError, MAX_LAURENT_SERIES_ORDER, laurent_series};
use crate::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

fn q(a: i64, b: i64) -> BigRational {
    BigRational::new(BigInt::from(a), BigInt::from(b))
}
fn pow(x: Expr, n: i64) -> Expr {
    Expr::pow(x, n).expect("defined test power")
}
fn c(s: &super::LaurentSeries, n: i32) -> BigRational {
    s.coefficient(n).expect("represented exponent")
}

#[test]
fn poles_removable_quotients_and_two_sided_domains() {
    let x = Expr::symbol("x");
    let v = Symbol::new("x");
    let inv = laurent_series(&pow(x.clone(), -1), &v, 3).unwrap();
    assert_eq!(inv.lowest_exponent(), -1);
    assert_eq!(c(&inv, -1), BigRational::one());
    assert_eq!(c(&inv, 0), BigRational::zero());
    assert_eq!(inv.remainder_order(), 4);
    assert_eq!(inv.domain(), LaurentDomain::BothSidesPuncturedNeighborhood);
    assert!(
        inv.source_domain_conditions()
            .contains(&DomainCondition::NonZero(x.clone()))
    );

    let sinx = Expr::apply("sin", [x.clone()]);
    let s = laurent_series(&Expr::mul([sinx.clone(), pow(x.clone(), -2)]), &v, 4).unwrap();
    assert_eq!(c(&s, -1), BigRational::one());
    assert_eq!(c(&s, 1), q(-1, 6));
    assert_eq!(c(&s, 3), q(1, 120));
    let rem = Expr::mul([sinx, pow(x.clone(), -1)]);
    let s = laurent_series(&rem, &v, 4).unwrap();
    assert_eq!(c(&s, 0), BigRational::one());
    assert_eq!(c(&s, 2), q(-1, 6));
    assert_eq!(c(&s, 4), q(1, 120));
    assert_eq!(s.to_expr().domain_conditions(), rem.domain_conditions());
}

#[test]
fn high_order_poles_and_domain_guards_request_more_precision() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let exp = Expr::apply("exp", [x.clone()]);
    let pole = Expr::mul([exp.clone(), pow(x.clone(), -48)]);
    let expanded = laurent_series(&pole, &variable, 3).unwrap();
    assert_eq!(expanded.lowest_exponent(), -48);
    assert_eq!(expanded.remainder_order(), 4);
    assert_eq!(c(&expanded, -48), BigRational::one());
    let factorial_coefficient =
        |n: u32| BigRational::new(BigInt::one(), (1..=n).map(BigInt::from).product());
    assert_eq!(c(&expanded, 0), factorial_coefficient(48));
    assert_eq!(c(&expanded, 3), factorial_coefficient(51));

    let leading_unknown_at_initial_order =
        Expr::add(std::iter::once(exp).chain((0..=12).map(|degree| {
            Expr::mul([
                Expr::from_normalized_rational(-factorial_coefficient(degree)),
                pow(x.clone(), i64::from(degree)),
            ])
        })));
    let condition = DomainCondition::NonZero(leading_unknown_at_initial_order);
    let guarded = Expr::integer(9).with_domain_condition(condition);
    let certified = laurent_series(&guarded, &variable, 0).unwrap();
    assert_eq!(c(&certified, 0), q(9, 1));
    assert_eq!(certified.domain_conditions(), guarded.domain_conditions());
}

#[test]
fn products_quotients_and_canceled_zeros_use_exact_coefficients() {
    let x = Expr::symbol("x");
    let v = Symbol::new("x");
    let one_plus = Expr::add([Expr::integer(1), x.clone()]);
    let p = Expr::mul([one_plus.clone(), pow(one_plus, -1)]);
    let s = laurent_series(&p, &v, 8).unwrap();
    assert_eq!(
        s.coefficients(),
        &std::collections::BTreeMap::from([(0, BigRational::one())])
    );
    let quotient = Expr::mul([
        Expr::apply("log", [Expr::add([Expr::integer(1), x.clone()])]),
        pow(x.clone(), -1),
    ]);
    let s = laurent_series(&quotient, &v, 5).unwrap();
    assert_eq!(c(&s, 0), BigRational::one());
    assert_eq!(c(&s, 1), q(-1, 2));
    assert_eq!(c(&s, 2), q(1, 3));
    assert_eq!(c(&s, 3), q(-1, 4));
    assert_eq!(c(&s, 4), q(1, 5));
    assert_eq!(c(&s, 5), q(-1, 6));
    let diff = Expr::add([
        Expr::apply("sin", [x.clone()]),
        Expr::mul([Expr::integer(-1), x.clone()]),
    ]);
    let s = laurent_series(&Expr::mul([diff, pow(x, -3)]), &v, 4).unwrap();
    assert_eq!(c(&s, 0), q(-1, 6));
    assert_eq!(c(&s, 2), q(1, 120));
    assert_eq!(c(&s, 4), q(-1, 5040));
}

#[test]
fn log_domain_and_remainder_are_certified() {
    let x = Expr::symbol("x");
    let v = Symbol::new("x");
    let arg = Expr::add([Expr::integer(1), x]);
    let s = laurent_series(&Expr::apply("log", [arg.clone()]), &v, 4).unwrap();
    assert_eq!(c(&s, 1), BigRational::one());
    assert_eq!(c(&s, 2), q(-1, 2));
    assert_eq!(s.remainder_order(), 5);
    assert_eq!(
        s.function_domain_conditions(),
        &[DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [arg]
        )]
    );
}

#[test]
fn essential_logarithmic_and_opaque_domain_cases_are_rejected() {
    let x = Expr::symbol("x");
    let v = Symbol::new("x");
    assert!(matches!(
        laurent_series(&Expr::apply("exp", [pow(x.clone(), -1)]), &v, 2),
        Err(LaurentError::UnsupportedEssentialSingularity { .. })
    ));
    assert!(matches!(
        laurent_series(&Expr::apply("sin", [pow(x.clone(), -1)]), &v, 2),
        Err(LaurentError::UnsupportedEssentialSingularity { .. })
    ));
    assert!(matches!(
        laurent_series(&Expr::apply("log", [x.clone()]), &v, 2),
        Err(LaurentError::UnsupportedLogarithmicSingularity { .. })
    ));
    let positive_x = x.with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [Expr::symbol("x")],
    ));
    assert!(matches!(
        laurent_series(&positive_x, &v, 2),
        Err(LaurentError::UncertifiedDomainCondition { .. })
    ));
    let opaque = Expr::symbol("x").with_domain_condition(DomainCondition::predicate(
        "test::opaque",
        [Expr::symbol("x")],
    ));
    assert!(matches!(
        laurent_series(&opaque, &v, 2),
        Err(LaurentError::UnsupportedDomainPredicate { .. })
    ));
}

#[test]
fn unsupported_symbols_functions_and_resource_limits_are_typed() {
    let x = Expr::symbol("x");
    let v = Symbol::new("x");
    assert!(matches!(
        laurent_series(&Expr::symbol("y"), &v, 2),
        Err(LaurentError::UnsupportedSymbol { .. })
    ));
    assert!(matches!(
        laurent_series(&Expr::apply("tan", [x.clone()]), &v, 2),
        Err(LaurentError::UnsupportedFunction { .. })
    ));
    assert!(matches!(
        laurent_series(&x, &v, MAX_LAURENT_SERIES_ORDER + 1),
        Err(LaurentError::OrderLimitExceeded { .. })
    ));
    let too_large = Expr::pow(Expr::add([Expr::integer(1), x]), BigInt::from(4097)).unwrap();
    assert!(matches!(
        laurent_series(&too_large, &v, 2),
        Err(LaurentError::PowerLimitExceeded { .. })
    ));
}
