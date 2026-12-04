use super::{
    LaurentDomain, LaurentError, MAX_LAURENT_SERIES_ORDER, laurent_series, puiseux_power_series,
};
use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, real_power};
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

#[test]
fn puiseux_expands_the_radical_difference_through_absolute_order() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let shifted = Expr::add([Expr::integer(1), x.clone()]);
    let root = Expr::pow_rational(shifted, q(1, 2)).unwrap();
    let base = Expr::add([root, Expr::integer(-1)]);
    let sources = [
        Expr::pow_rational(base.clone(), q(3, 2)).unwrap(),
        real_power(base, Expr::from_normalized_rational(q(3, 2))),
    ];
    let expected = Expr::mul([
        Expr::pow_rational(Expr::from_normalized_rational(q(1, 2)), q(3, 2)).unwrap(),
        Expr::pow_rational(x.clone(), q(3, 2)).unwrap(),
        Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::from_normalized_rational(q(-3, 8)), x.clone()]),
            Expr::mul([
                Expr::from_normalized_rational(q(27, 128)),
                pow(x.clone(), 2),
            ]),
            Expr::mul([Expr::from_normalized_rational(q(-143, 1024)), pow(x, 3)]),
        ]),
    ]);
    for source in sources {
        let expanded = puiseux_power_series(&source, &variable, 5).unwrap();
        assert_eq!(expanded.without_conditions(), expected.without_conditions());
        assert!(
            source
                .domain_conditions()
                .iter()
                .all(|c| expanded.domain_conditions().contains(c))
        );
        let empty = puiseux_power_series(&source, &variable, 1).unwrap();
        assert_eq!(empty.as_rational(), Some(&BigRational::zero()));
        assert_eq!(empty.domain_conditions(), source.domain_conditions());
    }
}

#[test]
fn puiseux_preserves_both_sided_cusps_and_left_hand_branches() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let left = Expr::mul([Expr::integer(-1), x.clone()]);
    let left_unit = Expr::add([Expr::integer(1), x.clone()]);
    let left_branch = Expr::pow_rational(Expr::mul([left.clone(), left_unit]), q(1, 2)).unwrap();
    let left_expected = Expr::mul([
        Expr::pow_rational(left, q(1, 2)).unwrap(),
        Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::from_normalized_rational(q(1, 2)), x.clone()]),
        ]),
    ]);
    let even_monomial = pow(x.clone(), 2);
    let cusp = Expr::pow_rational(even_monomial.clone(), q(1, 2)).unwrap();
    let negative_even = Expr::mul([Expr::integer(-1), even_monomial]);
    let no_real_branch = Expr::pow_rational(negative_even.clone(), q(1, 2)).unwrap();
    let no_positive_branch = real_power(
        negative_even.clone(),
        Expr::from_normalized_rational(q(1, 3)),
    );
    let odd_root = Expr::pow_rational(negative_even, q(1, 3)).unwrap();

    assert_eq!(puiseux_power_series(&cusp, &variable, 1).unwrap(), cusp);
    assert_eq!(
        puiseux_power_series(&left_branch, &variable, 2)
            .unwrap()
            .without_conditions(),
        left_expected.without_conditions(),
    );
    assert!(puiseux_power_series(&odd_root, &variable, 1).is_ok());
    assert_eq!(
        puiseux_power_series(&no_positive_branch, &variable, 1),
        Err(LaurentError::NoRealPowerBranch),
    );
    assert_eq!(
        puiseux_power_series(&no_real_branch, &variable, 0),
        Err(LaurentError::NoRealPowerBranch),
    );
}

#[test]
fn puiseux_negative_powers_retain_the_fractional_pole_and_tail() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let base = Expr::mul([x.clone(), Expr::add([Expr::integer(1), x.clone()])]);
    let source = Expr::pow_rational(base, q(-1, 2)).unwrap();
    let expected = Expr::mul([
        Expr::pow_rational(x.clone(), q(-1, 2)).unwrap(),
        Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::from_normalized_rational(q(-1, 2)), x.clone()]),
            Expr::mul([Expr::from_normalized_rational(q(3, 8)), pow(x, 2)]),
        ]),
    ]);

    let expanded = puiseux_power_series(&source, &variable, 2).unwrap();

    assert_eq!(expanded.without_conditions(), expected.without_conditions());
    assert!(
        source
            .domain_conditions()
            .iter()
            .all(|c| expanded.domain_conditions().contains(c))
    );
}

#[test]
fn puiseux_finds_the_first_nonzero_term_after_initial_precision() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let factorial_coefficient =
        |n: u32| BigRational::new(BigInt::one(), (1..=n).map(BigInt::from).product());
    let base = Expr::add(
        std::iter::once(Expr::apply("exp", [x.clone()])).chain((0..=12).map(|degree| {
            Expr::mul([
                Expr::from_normalized_rational(-factorial_coefficient(degree)),
                if degree == 0 {
                    Expr::integer(1)
                } else {
                    pow(x.clone(), i64::from(degree))
                },
            ])
        })),
    );
    let source = Expr::pow_rational(base, q(1, 2)).unwrap();
    let expected = Expr::mul([
        Expr::pow_rational(
            Expr::from_normalized_rational(factorial_coefficient(13)),
            q(1, 2),
        )
        .unwrap(),
        Expr::pow_rational(x, q(13, 2)).unwrap(),
    ]);

    let expanded = puiseux_power_series(&source, &variable, 7).unwrap();

    assert_eq!(expanded.without_conditions(), expected.without_conditions());
}

#[test]
fn puiseux_composes_roots_and_preserves_symbolic_outer_coefficients() {
    let x = Expr::symbol("x");
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let power = |n, d| Expr::pow_rational(x.clone(), q(n, d)).unwrap();
    let root = Expr::apply("sqrt", [x.clone()]);
    let geometric = &root * pow(Expr::integer(1) - &x, -1);
    let exponential = Expr::apply("exp", [root]);
    let shifted_root = Expr::pow_rational(Expr::integer(1) + &x, q(1, 2)).unwrap();
    let cases = [
        (
            Expr::integer(1) + power(3, 2),
            4,
            Expr::integer(1) + power(3, 2),
        ),
        (
            &a * power(3, 2) + &b * power(2, 1),
            4,
            a * power(3, 2) + b * power(2, 1),
        ),
        (geometric, 2, power(1, 2) + power(3, 2)),
        (
            exponential,
            2,
            Expr::integer(1)
                + power(1, 2)
                + Expr::rational(1, 2).unwrap() * power(1, 1)
                + Expr::rational(1, 6).unwrap() * power(3, 2)
                + Expr::rational(1, 24).unwrap() * power(2, 1),
        ),
        (
            shifted_root * power(3, 2),
            3,
            power(3, 2) + Expr::rational(1, 2).unwrap() * power(5, 2),
        ),
    ];
    for (source, order, expected) in cases {
        let result = puiseux_power_series(&source, x.as_symbol().unwrap(), order).unwrap();
        assert_eq!(result.without_conditions(), expected.without_conditions());
        assert!(
            source
                .domain_conditions()
                .iter()
                .all(|guard| result.domain_conditions().contains(guard))
        );
    }
}

#[test]
fn puiseux_uses_common_grid_without_losing_real_branches() {
    let x = Expr::symbol("x");
    let root = |base, n, d| Expr::pow_rational(base, q(n, d)).unwrap();
    let cusp = root(pow(x.clone(), 2), 1, 2);
    let cases = [
        (cusp.clone() + &x, cusp + &x),
        (
            root(root(x.clone(), 1, 2), 1, 3) + root(x.clone(), 1, 5),
            root(x.clone(), 1, 6) + root(x.clone(), 1, 5),
        ),
        (
            Expr::integer(1) + root(-&x, 1, 2),
            Expr::integer(1) + root(-&x, 1, 2),
        ),
    ];
    for (source, expected) in cases {
        assert_eq!(
            puiseux_power_series(&source, x.as_symbol().unwrap(), 1)
                .unwrap()
                .without_conditions(),
            expected.without_conditions()
        );
    }
    assert!(matches!(
        puiseux_power_series(
            &(root(x.clone(), 1, 17) + root(x.clone(), 1, 19)),
            x.as_symbol().unwrap(),
            1
        ),
        Err(LaurentError::RamificationLimitExceeded { .. })
    ));
}
