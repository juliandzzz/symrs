//! Exact real-domain tests for integer-order PolyLog values and derivatives.

use symrs::math::{
    REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, polylog,
};
use symrs::{DomainCondition, Expr, Symbol, differentiate};

#[test]
fn fixed_integer_polylog_derivatives_match_exact_recurrences() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let one_minus_x = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x.clone()])]);

    for order in 0..=7 {
        let value = Expr::apply("PolyLog", [Expr::integer(order), x.clone()]);
        let derivative = differentiate(&value, &variable)
            .unwrap_or_else(|error| panic!("differentiate Li_{order}: {error}"));
        let expected = match order {
            0 => Expr::pow(one_minus_x.clone(), -2).expect("Li_0 derivative"),
            1 => Expr::pow(one_minus_x.clone(), -1)
                .expect("Li_1 derivative")
                .with_domain_condition(DomainCondition::predicate(
                    REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE,
                    [x.clone()],
                ))
                .with_domain_condition(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [one_minus_x.clone()],
                )),
            order => Expr::mul([
                polylog(order - 1, x.clone()).expect("lower-order Li value"),
                Expr::pow(x.clone(), -1).expect("recurrence argument is nonzero"),
            ])
            .with_domain_condition(DomainCondition::predicate(
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [x.clone()],
            )),
        };
        assert_eq!(derivative, expected, "order {order}");
    }

    let outside_domain = Expr::apply("PolyLog", [Expr::integer(3), Expr::integer(2)]);
    assert!(differentiate(&outside_domain, &variable).is_err());
}
