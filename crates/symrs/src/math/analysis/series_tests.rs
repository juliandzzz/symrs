use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::{DomainCondition, Expr, Symbol};

use super::{
    MAX_TAYLOR_SERIES_ORDER, MAX_TAYLOR_SERIES_POWER_EXPONENT, SeriesError, inverse_series,
    multiply_series, taylor_series,
};

use crate::math::REAL_POSITIVE_DOMAIN_PREDICATE;

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn rational_expr(numerator: i64, denominator: i64) -> Expr {
    Expr::from_rational(rational(numerator, denominator)).expect("nonzero test denominator")
}

fn power(base: Expr, exponent: i64) -> Expr {
    Expr::pow(base, exponent).expect("test power is defined")
}

fn positive(argument: Expr) -> DomainCondition {
    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument])
}

fn assert_coefficients(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
    expected: &[(i64, i64)],
) {
    let series = taylor_series(expression, variable, order).expect("supported series");
    let expected = expected
        .iter()
        .map(|(numerator, denominator)| rational(*numerator, *denominator))
        .collect::<Vec<_>>();
    assert_eq!(series.coefficients(), expected.as_slice());
}

#[test]
fn basic_rational_series_match_exact_known_coefficients() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");

    let exp_x = Expr::apply("exp", [x.clone()]);
    let exp = taylor_series(&exp_x, &variable, 3).expect("exp series");
    assert_coefficients(&exp_x, &variable, 3, &[(1, 1), (1, 1), (1, 2), (1, 6)]);
    assert_eq!(exp.order(), 3);
    assert_eq!(exp.coefficient(3), Some(&rational(1, 6)));
    assert_eq!(exp.coefficient(4), None);
    assert_eq!(
        exp.to_expr(),
        Expr::add([
            Expr::integer(1),
            x.clone(),
            Expr::mul([rational_expr(1, 2), power(x.clone(), 2)]),
            Expr::mul([rational_expr(1, 6), power(x.clone(), 3)]),
        ])
    );

    let one_plus_x = Expr::add([Expr::integer(1), x.clone()]);
    let log = Expr::apply("log", [one_plus_x.clone()]);
    let log_series = taylor_series(&log, &variable, 4).expect("log series");
    assert_eq!(
        log_series.coefficients(),
        &[
            rational(0, 1),
            rational(1, 1),
            rational(-1, 2),
            rational(1, 3),
            rational(-1, 4),
        ]
    );
    let log_guard = positive(one_plus_x.clone());
    assert!(log_series.source_domain_conditions().is_empty());
    assert_eq!(
        log_series.function_domain_conditions(),
        std::slice::from_ref(&log_guard)
    );
    assert_eq!(
        log_series.domain_conditions(),
        std::slice::from_ref(&log_guard)
    );
    assert_eq!(
        log_series.to_expr().domain_conditions(),
        std::slice::from_ref(&log_guard)
    );

    let sin = Expr::apply("sin", [x.clone()]);
    assert_coefficients(
        &sin,
        &variable,
        5,
        &[(0, 1), (1, 1), (0, 1), (-1, 6), (0, 1), (1, 120)],
    );

    let cos = Expr::apply("cos", [x.clone()]);
    assert_coefficients(
        &cos,
        &variable,
        4,
        &[(1, 1), (0, 1), (-1, 2), (0, 1), (1, 24)],
    );

    let one_minus_x = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x])]);
    let geometric = power(one_minus_x, -1);
    assert_coefficients(
        &geometric,
        &variable,
        4,
        &[(1, 1), (1, 1), (1, 1), (1, 1), (1, 1)],
    );
}

#[test]
fn nested_compositions_and_rational_functions_are_exact() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");

    let exp_square = Expr::apply("exp", [power(x.clone(), 2)]);
    assert_coefficients(
        &exp_square,
        &variable,
        6,
        &[(1, 1), (0, 1), (1, 1), (0, 1), (1, 2), (0, 1), (1, 6)],
    );

    let exp_sin = Expr::apply("exp", [Expr::apply("sin", [x.clone()])]);
    assert_coefficients(
        &exp_sin,
        &variable,
        5,
        &[(1, 1), (1, 1), (1, 2), (0, 1), (-1, 8), (-1, 15)],
    );

    let log_square = Expr::apply("log", [Expr::add([Expr::integer(1), power(x.clone(), 2)])]);
    assert_coefficients(
        &log_square,
        &variable,
        6,
        &[(0, 1), (0, 1), (1, 1), (0, 1), (-1, 2), (0, 1), (1, 3)],
    );

    let sin_cos = Expr::mul([
        Expr::apply("sin", [x.clone()]),
        Expr::apply("cos", [x.clone()]),
    ]);
    assert_coefficients(
        &sin_cos,
        &variable,
        5,
        &[(0, 1), (1, 1), (0, 1), (-2, 3), (0, 1), (2, 15)],
    );

    let one_plus_x = Expr::add([Expr::integer(1), x.clone()]);
    let numerator = power(one_plus_x, 2);
    let denominator = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x])]);
    let rational_function = Expr::mul([numerator, power(denominator, -1)]);
    assert_coefficients(
        &rational_function,
        &variable,
        5,
        &[(1, 1), (3, 1), (4, 1), (4, 1), (4, 1), (4, 1)],
    );
}

#[test]
fn nested_logarithms_require_one_at_each_composition_point() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let inner_argument = Expr::add([Expr::integer(1), x]);
    let inner_log = Expr::apply("log", [inner_argument.clone()]);
    let outer_argument = Expr::add([Expr::integer(1), inner_log]);
    let nested = Expr::apply("log", [outer_argument.clone()]);
    let series = taylor_series(&nested, &variable, 4).expect("nested formal logarithm");

    assert_eq!(series.function_domain_conditions().len(), 2);
    assert!(
        series
            .function_domain_conditions()
            .contains(&positive(inner_argument))
    );
    assert!(
        series
            .function_domain_conditions()
            .contains(&positive(outer_argument))
    );
    assert_eq!(series.coefficients().len(), 5);
}

#[test]
fn formal_identities_hold_in_the_truncated_ring() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let negative_x = Expr::mul([Expr::integer(-1), x.clone()]);

    let exp_pair = Expr::mul([
        Expr::apply("exp", [x.clone()]),
        Expr::apply("exp", [negative_x]),
    ]);
    assert_coefficients(
        &exp_pair,
        &variable,
        8,
        &[
            (1, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
        ],
    );

    let sin_cos_identity = Expr::add([
        power(Expr::apply("sin", [x.clone()]), 2),
        power(Expr::apply("cos", [x.clone()]), 2),
    ]);
    assert_coefficients(
        &sin_cos_identity,
        &variable,
        8,
        &[
            (1, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
        ],
    );

    let v = Expr::add([Expr::integer(1), x.clone(), power(x, 2)]);
    let v_series = taylor_series(&v, &variable, 8).expect("invertible v");
    let inverse = inverse_series(v_series.coefficients(), 8, "test inverse")
        .expect("v has nonzero constant term");
    let product = multiply_series(v_series.coefficients(), &inverse, 8);
    assert_eq!(product[0], BigRational::one());
    assert!(product.iter().skip(1).all(Zero::is_zero));
}

#[test]
fn zero_order_and_polynomial_conversion_preserve_domains() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let exp_x = Expr::apply("exp", [x.clone()]);
    let order_zero = taylor_series(&exp_x, &variable, 0).expect("order zero");
    assert_eq!(order_zero.coefficients(), &[BigRational::one()]);
    assert_eq!(order_zero.to_expr(), Expr::integer(1));

    let removable = Expr::mul([x.clone(), power(x.clone(), -1)]);
    let series = taylor_series(&removable, &variable, 3).expect("formal removable series");
    assert_eq!(
        series.coefficients(),
        &[
            BigRational::one(),
            BigRational::zero(),
            BigRational::zero(),
            BigRational::zero()
        ]
    );
    assert_eq!(
        series.source_domain_conditions(),
        removable.domain_conditions()
    );
    assert_eq!(
        series.to_expr().domain_conditions(),
        removable.domain_conditions()
    );

    let guarded_x = x.with_domain_condition(DomainCondition::predicate(
        "test::opaque_domain",
        [Expr::symbol("x")],
    ));
    let guarded_log = Expr::apply("log", [Expr::add([Expr::integer(1), guarded_x])]);
    let guarded_series = taylor_series(&guarded_log, &variable, 3).expect("guarded log");
    assert_eq!(guarded_series.source_domain_conditions().len(), 1);
    assert_eq!(guarded_series.function_domain_conditions().len(), 1);
    assert_eq!(guarded_series.to_expr().domain_conditions().len(), 2);
}

#[test]
fn dag_subexpressions_are_memoized_and_storage_is_reported() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let shared = Expr::apply("sin", [x]);
    let expression = Expr::add([
        Expr::apply("exp", [shared.clone()]),
        Expr::apply("cos", [shared]),
    ]);
    let series = taylor_series(&expression, &variable, 8).expect("shared expression");

    assert_eq!(series.statistics().memo_hits, 1);
    assert_eq!(series.statistics().evaluated_nodes, expression.node_count());
    assert!(series.statistics().estimated_memo_coefficient_bytes > 0);
    assert!(series.statistics().maximum_intermediate_coefficient_bits > 0);
}

#[test]
fn unsupported_domains_functions_and_resource_limits_are_typed() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");

    assert_eq!(
        taylor_series(&Expr::symbol("y"), &variable, 3),
        Err(SeriesError::UnsupportedSymbol {
            symbol: "y".to_owned()
        })
    );
    assert_eq!(
        taylor_series(&Expr::apply("tan", [x.clone()]), &variable, 3),
        Err(SeriesError::UnsupportedFunction {
            function: "tan".to_owned()
        })
    );
    assert_eq!(
        taylor_series(&Expr::apply("exp", [x.clone(), x.clone()]), &variable, 3),
        Err(SeriesError::UnsupportedFunctionArity {
            function: "exp".to_owned(),
            expected: 1,
            actual: 2,
        })
    );

    let log_x = Expr::apply("log", [x.clone()]);
    assert_eq!(
        taylor_series(&log_x, &variable, 3),
        Err(SeriesError::UnsupportedConstantTerm {
            function: "log".to_owned(),
            expected: Box::new(BigRational::one()),
            actual: Box::new(BigRational::zero()),
        })
    );
    let log_two = Expr::apply("log", [Expr::integer(2)]);
    assert_eq!(
        taylor_series(&log_two, &variable, 3),
        Err(SeriesError::UnsupportedConstantTerm {
            function: "log".to_owned(),
            expected: Box::new(BigRational::one()),
            actual: Box::new(BigRational::from_integer(BigInt::from(2))),
        })
    );
    let exp_one_plus_x = Expr::apply("exp", [Expr::add([Expr::integer(1), x.clone()])]);
    assert!(matches!(
        taylor_series(&exp_one_plus_x, &variable, 3),
        Err(SeriesError::UnsupportedConstantTerm { function, .. }) if function == "exp"
    ));

    let inverse_x = power(x.clone(), -1);
    assert_eq!(
        taylor_series(&inverse_x, &variable, 3),
        Err(SeriesError::NonInvertibleConstantTerm {
            operation: "negative integer power".to_owned()
        })
    );

    assert_eq!(
        taylor_series(&x, &variable, MAX_TAYLOR_SERIES_ORDER + 1),
        Err(SeriesError::OrderLimitExceeded {
            requested: MAX_TAYLOR_SERIES_ORDER + 1,
            maximum: MAX_TAYLOR_SERIES_ORDER,
        })
    );
    let excessive_power = power(
        Expr::add([Expr::integer(1), x]),
        i64::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) + 1,
    );
    assert!(matches!(
        taylor_series(&excessive_power, &variable, 3),
        Err(SeriesError::PowerLimitExceeded { maximum, .. })
            if maximum == MAX_TAYLOR_SERIES_POWER_EXPONENT
    ));
}
