//! Exact real polylogarithm values at integer orders and their real domains.
//!
//! Orders zero and one reduce to rational and logarithmic expressions. Higher
//! positive orders remain exact named function nodes, while negative orders use
//! the rational recurrence. Symbolic arguments retain explicit domain guards.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE;
use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, ExactConstant, Expr, ExprError, ExprView};

/// Largest negative order expanded to an exact rational function.
///
/// The numerator recurrence is quadratic in the order and its integer
/// coefficients grow rapidly. Orders beyond this bound are rejected rather
/// than risking unbounded allocation.
pub const MAX_EXACT_NEGATIVE_POLYLOG_ORDER: usize = 128;

/// Predicate for the real order-one polylogarithm's power-series domain.
///
/// A single argument satisfies this predicate exactly when it is real and lies
/// in (-1, 1). Expression construction preserves the requirement but does not
/// decide it for a general symbolic argument.
pub const REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE: &str =
    "symrs::math::real_polylog_order_one_convergence_domain";

/// Predicate for the complex power-series convergence disk, |z| < 1.
pub const POLYLOG_POWER_SERIES_DOMAIN_PREDICATE: &str =
    "symrs::math::polylog_power_series_convergence_domain";

/// Errors returned when constructing a supported integer-order polylogarithm.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PolylogError {
    /// The requested integer order cannot be represented within the supported exact fragment.
    #[error("integer polylogarithm order {order} is not supported")]
    UnsupportedOrder { order: i32 },
    /// A negative integer order exceeds the bounded exact rational expansion.
    #[error("negative polylogarithm order {order} exceeds exact expansion limit {maximum}")]
    NegativeOrderLimit { order: i32, maximum: usize },
    /// An explicit rational argument lies outside the real value's defined domain.
    #[error("Li_{order} is outside its real domain at the exact argument")]
    OutsideConvergenceDomain { order: i32 },
    /// A symbolic order requires a strict power-series convergence argument.
    #[error("symbolic-order PolyLog requires an argument strictly inside the unit disk")]
    SymbolicOrderOutsideConvergenceDomain,
    /// An exact integer order exceeds the representation used by the integer API.
    #[error("exact integer polylogarithm order {order} is outside the supported range")]
    UnsupportedExactIntegerOrder { order: BigInt },
    /// Approximate-order or approximate-argument expressions are unsupported.
    #[error("inexact polylogarithm inputs are not supported")]
    InexactInput,
    /// An exact expression constructor rejected an internally generated value.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Constructs the exact integer-order polylogarithm.
///
/// Li_0(x) is x/(1-x) on the real domain x != 1. Li_1(x) is -log(1-x), and
/// Li_1(x) is -log(1-x), and Li_n(x) for n >= 2 is retained as an exact
/// named function node except for exact special values such as Li_2(1) and
/// Li_2(1/2); positive orders require |x| < 1 or the convergent endpoint 1.
/// Negative orders are expanded as exact rational
/// functions for orders through [`MAX_EXACT_NEGATIVE_POLYLOG_ORDER`]. Explicit
/// exact-rational arguments outside each domain return an error. Symbolic
/// arguments carry the appropriate domain predicates.
///
/// This integer-only constructor does not accept symbolic orders. Use
/// polylog_with_order for exact symbolic or noninteger orders; it carries the
/// power-series convergence condition and fails for exact arguments outside
/// the open unit disk. Higher positive integer orders remain opaque exact
/// values, and negative orders are bounded because their rational numerator
/// coefficients grow rapidly.
///
/// # Errors
/// Returns [`PolylogError::UnsupportedOrder`] for an unrepresentable order,
/// [`PolylogError::NegativeOrderLimit`] beyond the negative-order bound, or
/// [`PolylogError::OutsideConvergenceDomain`] for an exact rational argument
/// outside its real domain.
pub fn polylog(order: i32, argument: Expr) -> Result<Expr, PolylogError> {
    match order {
        0 => polylog_zero(argument),
        1 => polylog_one(argument),
        order if order > 1 => polylog_positive(order, argument),
        order => polylog_negative(order, argument),
    }
}

/// Constructs an exact polylogarithm with an exact symbolic order.
///
/// Integer orders in the supported range use polylog. Noninteger exact or
/// symbolic orders remain as named PolyLog values. Those generic orders use
/// the defining power series only for |argument| < 1: an exact rational
/// argument outside that open disk is rejected, while a symbolic argument
/// carries an explicit real interval or complex disk predicate. Approximate
/// inputs are rejected rather than silently assigned exact semantics.
///
/// # Errors
/// Returns an error for an unsupported exact integer order, an inexact input,
/// or an exact rational argument outside the power-series convergence region.
pub fn polylog_with_order(order: Expr, argument: Expr) -> Result<Expr, PolylogError> {
    if contains_inexact_expression(&order) || contains_inexact_expression(&argument) {
        return Err(PolylogError::InexactInput);
    }

    if let Some(exact_order) = order.as_rational()
        && exact_order.denom().is_one()
    {
        let Some(integer_order) = exact_order.numer().to_i32() else {
            return Err(PolylogError::UnsupportedExactIntegerOrder {
                order: exact_order.numer().clone(),
            });
        };
        return polylog(integer_order, argument);
    }

    if argument
        .as_rational()
        .is_some_and(|value| !in_open_unit_interval(value))
    {
        return Err(PolylogError::SymbolicOrderOutsideConvergenceDomain);
    }
    if argument.as_rational().is_some_and(Zero::is_zero) {
        return Ok(with_argument_conditions(Expr::integer(0), &argument));
    }

    let mut value = Expr::apply("PolyLog", [order, argument.clone()]);
    if argument.as_rational().is_none() {
        let predicate = if contains_explicit_complex_value(&argument) {
            POLYLOG_POWER_SERIES_DOMAIN_PREDICATE
        } else {
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE
        };
        value =
            value.with_domain_condition(DomainCondition::predicate(predicate, [argument.clone()]));
    }
    Ok(with_argument_conditions(value, &argument))
}

fn polylog_zero(argument: Expr) -> Result<Expr, PolylogError> {
    let exact_argument = argument.as_rational();
    if exact_argument.is_some_and(|value| value == &BigRational::from_integer(BigInt::from(1))) {
        return Err(PolylogError::OutsideConvergenceDomain { order: 0 });
    }

    let value = if let Some(argument_value) = exact_argument {
        let denominator = BigRational::from_integer(BigInt::from(1)) - argument_value;
        Expr::from_rational(argument_value.clone() / denominator)?
    } else {
        let denominator = one_minus(&argument);
        Expr::mul([argument.clone(), Expr::pow(denominator.clone(), -1)?])
            .with_domain_condition(DomainCondition::NonZero(denominator))
    };

    Ok(with_argument_conditions(value, &argument))
}

fn polylog_one(argument: Expr) -> Result<Expr, PolylogError> {
    let exact_argument = argument.as_rational();
    if exact_argument.is_some_and(|value| !in_open_unit_interval(value)) {
        return Err(PolylogError::OutsideConvergenceDomain { order: 1 });
    }

    if exact_argument.is_some_and(|value| value.is_zero()) {
        return Ok(with_argument_conditions(Expr::integer(0), &argument));
    }

    let log_argument = one_minus(&argument);
    let mut value = Expr::mul([
        Expr::integer(-1),
        Expr::apply("log", [log_argument.clone()]),
    ]);
    if exact_argument.is_none() {
        if contains_explicit_complex_value(&argument) {
            value = value.with_domain_condition(DomainCondition::predicate(
                POLYLOG_POWER_SERIES_DOMAIN_PREDICATE,
                [argument.clone()],
            ));
        } else {
            value = value
                .with_domain_condition(DomainCondition::predicate(
                    REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE,
                    [argument.clone()],
                ))
                .with_domain_condition(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [log_argument],
                ));
        }
    }

    Ok(with_argument_conditions(value, &argument))
}

fn polylog_positive(order: i32, argument: Expr) -> Result<Expr, PolylogError> {
    if order == 2
        && argument
            .as_rational()
            .is_some_and(|value| value == &BigRational::from_integer(BigInt::from(1)))
    {
        return Ok(with_argument_conditions(polylog_two_at_one(), &argument));
    }
    if argument
        .as_rational()
        .is_some_and(|value| !in_open_unit_interval(value))
    {
        return Err(PolylogError::OutsideConvergenceDomain { order });
    }
    if argument.as_rational().is_some_and(Zero::is_zero) {
        return Ok(with_argument_conditions(Expr::integer(0), &argument));
    }

    if order == 2
        && argument
            .as_rational()
            .is_some_and(|value| value == &BigRational::new(BigInt::from(1), BigInt::from(2)))
    {
        return Ok(with_argument_conditions(polylog_two_at_half(), &argument));
    }

    let value = Expr::apply("PolyLog", [Expr::integer(order), argument.clone()]);
    let value = if argument.as_rational().is_none() {
        let predicate = if contains_explicit_complex_value(&argument) {
            POLYLOG_POWER_SERIES_DOMAIN_PREDICATE
        } else {
            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE
        };
        value.with_domain_condition(DomainCondition::predicate(predicate, [argument.clone()]))
    } else {
        value
    };
    Ok(with_argument_conditions(value, &argument))
}

/// Li_2(1/2) = pi^2/12 - log(2)^2/2.
fn polylog_two_at_half() -> Expr {
    let pi_squared = Expr::pow(Expr::exact_constant(ExactConstant::Pi), 2)
        .expect("squaring an exact constant is valid");
    let log_two_squared = Expr::pow(Expr::apply("log", [Expr::integer(2)]), 2)
        .expect("squaring an exact logarithm is valid");
    Expr::add([
        Expr::mul([
            Expr::rational(1, 12).expect("nonzero denominator"),
            pi_squared,
        ]),
        Expr::mul([
            Expr::rational(-1, 2).expect("nonzero denominator"),
            log_two_squared,
        ]),
    ])
}

/// Li_2(1) = pi^2/6.
fn polylog_two_at_one() -> Expr {
    let pi_squared = Expr::pow(Expr::exact_constant(ExactConstant::Pi), 2)
        .expect("squaring an exact constant is valid");
    Expr::mul([
        Expr::rational(1, 6).expect("nonzero denominator"),
        pi_squared,
    ])
}

fn polylog_negative(order: i32, argument: Expr) -> Result<Expr, PolylogError> {
    let Some(positive_order) = order
        .checked_abs()
        .and_then(|value| usize::try_from(value).ok())
    else {
        return Err(PolylogError::UnsupportedOrder { order });
    };
    if positive_order > MAX_EXACT_NEGATIVE_POLYLOG_ORDER {
        return Err(PolylogError::NegativeOrderLimit {
            order,
            maximum: MAX_EXACT_NEGATIVE_POLYLOG_ORDER,
        });
    }
    if argument
        .as_rational()
        .is_some_and(|value| value == &BigRational::from_integer(BigInt::from(1)))
    {
        return Err(PolylogError::OutsideConvergenceDomain { order });
    }

    let numerator = negative_order_numerator(positive_order, &argument)?;
    let denominator = one_minus(&argument);
    let exponent = i32::try_from(positive_order + 1)
        .expect("bounded negative order fits the expression exponent")
        .checked_neg()
        .expect("positive denominator exponent has a negative counterpart");
    let value = Expr::mul([numerator, Expr::pow(denominator, exponent)?]);
    Ok(with_argument_conditions(value, &argument))
}

/// Returns the numerator of Li_{-order}(x) / (1-x)^(order+1).
fn negative_order_numerator(order: usize, argument: &Expr) -> Result<Expr, ExprError> {
    let mut coefficients = vec![BigInt::zero(), BigInt::from(1)];
    for previous_order in 0..order {
        let mut next = vec![BigInt::zero(); coefficients.len() + 1];
        for (power, coefficient) in coefficients.iter().enumerate() {
            let weight = BigInt::from(previous_order + 1 - power);
            let mut next_coefficient = coefficient * weight;
            if let Some(following_coefficient) = coefficients.get(power + 1) {
                next_coefficient += following_coefficient * BigInt::from(power + 1);
            }
            next[power + 1] = next_coefficient;
        }
        while next.last().is_some_and(Zero::is_zero) {
            next.pop();
        }
        coefficients = next;
    }

    let terms = coefficients
        .into_iter()
        .enumerate()
        .filter(|(_, coefficient)| !coefficient.is_zero())
        .map(|(power, coefficient)| {
            if power == 0 {
                Ok(Expr::integer(coefficient))
            } else {
                let power = i32::try_from(power).expect("bounded numerator degree fits i32");
                Ok(Expr::mul([
                    Expr::integer(coefficient),
                    Expr::pow(argument.clone(), power)?,
                ]))
            }
        })
        .collect::<Result<Vec<_>, ExprError>>()?;
    Ok(Expr::add(terms))
}

fn one_minus(argument: &Expr) -> Expr {
    Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), argument.clone()]),
    ])
}

fn in_open_unit_interval(value: &BigRational) -> bool {
    let minus_one = BigRational::from_integer(BigInt::from(-1));
    let one = BigRational::from_integer(BigInt::from(1));
    value > &minus_one && value < &one
}

fn contains_explicit_complex_value(expression: &Expr) -> bool {
    match expression.view() {
        ExprView::Rational(_) => false,
        ExprView::Symbol(symbol) => symbol.name() == "I",
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            terms.iter().any(contains_explicit_complex_value)
        }
        ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
            contains_explicit_complex_value(base)
        }
        ExprView::Function { function, args } => {
            matches!(function.name(), "I" | "Complex" | "complex")
                || args.iter().any(contains_explicit_complex_value)
        }
    }
}

fn contains_inexact_expression(expression: &Expr) -> bool {
    match expression.view() {
        ExprView::Rational(_) => false,
        ExprView::Symbol(symbol) => matches!(symbol.name(), "NaN" | "Infinity"),
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            terms.iter().any(contains_inexact_expression)
        }
        ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
            contains_inexact_expression(base)
        }
        ExprView::Function { function, args } => {
            matches!(function.name(), "N" | "Float" | "Approx" | "Decimal")
                || args.iter().any(contains_inexact_expression)
        }
    }
}

fn with_argument_conditions(mut value: Expr, argument: &Expr) -> Expr {
    for condition in argument.domain_conditions() {
        value = value.with_domain_condition(condition.clone());
    }
    value
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::{
        MAX_EXACT_NEGATIVE_POLYLOG_ORDER, POLYLOG_POWER_SERIES_DOMAIN_PREDICATE, PolylogError,
        REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE, polylog, polylog_two_at_half, polylog_with_order,
    };
    use crate::math::rational_function::RationalFunction;
    use crate::{
        DomainCondition, ExactConstant, Expr, ExprView, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
        REAL_POSITIVE_DOMAIN_PREDICATE, Symbol, math::differentiate,
    };

    fn rational(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero denominator")
    }

    fn rational_function(value: &Expr) -> RationalFunction {
        RationalFunction::from_expr_algebraic(value).expect("rational expression")
    }

    #[test]
    fn order_zero_values_are_exact_except_at_the_pole() {
        assert_eq!(polylog(0, rational(0, 1)).unwrap(), Expr::integer(0));
        assert_eq!(polylog(0, rational(1, 2)).unwrap(), Expr::integer(1));
        assert_eq!(polylog(0, rational(-1, 2)).unwrap(), rational(-1, 3));
        assert_eq!(polylog(0, Expr::integer(-1)).unwrap(), rational(-1, 2));
        assert_eq!(polylog(0, Expr::integer(2)).unwrap(), Expr::integer(-2));

        let symbolic = polylog(0, Expr::symbol("x")).expect("symbolic Li_0");
        let one_minus_x = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), Expr::symbol("x")]),
        ]);
        assert!(
            symbolic
                .domain_conditions()
                .contains(&DomainCondition::NonZero(one_minus_x))
        );
    }

    #[test]
    fn dilogarithm_endpoint_is_pi_squared_over_six() {
        let value = polylog(2, Expr::integer(1)).expect("Li_2(1)");
        let expected = Expr::mul([
            rational(1, 6),
            Expr::pow(Expr::exact_constant(ExactConstant::Pi), 2).expect("Pi squared"),
        ]);
        assert_eq!(value, expected);
        assert_eq!(
            polylog(2, rational(2, 1)),
            Err(PolylogError::OutsideConvergenceDomain { order: 2 })
        );
    }

    #[test]
    fn order_one_symbolic_value_carries_its_open_interval_and_log_domains() {
        let zero = polylog(1, Expr::integer(0)).expect("Li_1(0)");
        assert_eq!(zero, Expr::integer(0));

        let symbolic = polylog(1, Expr::symbol("x")).expect("symbolic Li_1");
        assert!(
            symbolic
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE,
                    [Expr::symbol("x")],
                ))
        );
        assert!(
            symbolic
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [Expr::add([
                        Expr::integer(1),
                        Expr::mul([Expr::integer(-1), Expr::symbol("x")]),
                    ])],
                ))
        );
    }

    #[test]
    fn higher_positive_orders_remain_exact_named_values_with_convergence_guards() {
        let x = Expr::symbol("x");
        let value = polylog(12, x.clone()).expect("integer order twelve");
        assert!(matches!(
            value.view(),
            ExprView::Function { function, args }
                if function.name() == "PolyLog"
                    && args == [Expr::integer(12), x.clone()]
        ));
        assert!(
            value
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                    [x.clone()],
                ))
        );
        assert_eq!(polylog(2, rational(1, 2)).unwrap(), polylog_two_at_half());
        assert_eq!(polylog(8, Expr::integer(0)).unwrap(), Expr::integer(0));
    }

    #[test]
    fn symbolic_orders_are_exact_only_with_their_convergence_domain() {
        let order = Expr::symbol("s");
        let x = Expr::symbol("x");
        let symbolic = polylog_with_order(order.clone(), x.clone()).unwrap();
        assert!(matches!(
            symbolic.view(),
            ExprView::Function { function, args }
                if function.name() == "PolyLog" && args == [order.clone(), x.clone()]
        ));
        assert!(
            symbolic
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                    [x.clone()]
                ))
        );

        let at_half = polylog_with_order(order.clone(), rational(1, 2)).unwrap();
        assert_eq!(at_half.to_string(), "PolyLog(s, 1/2)");
        assert!(at_half.domain_conditions().is_empty());
        assert_eq!(
            polylog_with_order(order.clone(), Expr::integer(0)).unwrap(),
            Expr::integer(0)
        );
        assert_eq!(
            polylog_with_order(order.clone(), Expr::integer(2)),
            Err(PolylogError::SymbolicOrderOutsideConvergenceDomain)
        );
        assert_eq!(
            polylog_with_order(order.clone(), Expr::apply("N", [Expr::integer(1)])),
            Err(PolylogError::InexactInput)
        );

        let complex_argument = Expr::mul([
            rational(1, 2),
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
        ]);
        let complex_value = polylog_with_order(order, complex_argument.clone()).unwrap();
        assert!(
            complex_value
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    POLYLOG_POWER_SERIES_DOMAIN_PREDICATE,
                    [complex_argument],
                ))
        );
    }

    #[test]
    fn negative_orders_are_exact_rational_functions() {
        assert_eq!(polylog(-1, rational(1, 2)).unwrap(), Expr::integer(2));
        assert_eq!(polylog(-2, rational(1, 2)).unwrap(), Expr::integer(6));
        assert_eq!(polylog(-3, rational(1, 2)).unwrap(), Expr::integer(26));

        let symbolic = polylog(-2, Expr::symbol("x")).expect("symbolic rational Li_-2");
        assert_eq!(
            rational_function(&symbolic),
            rational_function(&Expr::mul([
                Expr::symbol("x"),
                Expr::add([Expr::integer(1), Expr::symbol("x")]),
                Expr::pow(
                    Expr::add([
                        Expr::integer(1),
                        Expr::mul([Expr::integer(-1), Expr::symbol("x")]),
                    ]),
                    -3,
                )
                .unwrap(),
            ]))
        );
        assert!(
            symbolic
                .domain_conditions()
                .contains(&DomainCondition::NonZero(Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(-1), Expr::symbol("x")]),
                ])))
        );
    }

    #[test]
    fn derivative_rules_hold_as_exact_rational_functions() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let one_minus_x = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x.clone()])]);

        let derivative_zero =
            differentiate(&polylog(0, x.clone()).unwrap(), &variable).expect("differentiate Li_0");
        let expected_zero = Expr::pow(one_minus_x.clone(), -2).expect("square inverse");
        assert_eq!(
            rational_function(&derivative_zero),
            rational_function(&expected_zero)
        );

        let derivative_one =
            differentiate(&polylog(1, x.clone()).unwrap(), &variable).expect("differentiate Li_1");
        let expected_one = Expr::pow(one_minus_x, -1).expect("inverse");
        assert_eq!(
            rational_function(&derivative_one),
            rational_function(&expected_one)
        );
        let recurrence = Expr::mul([
            polylog(0, x.clone()).expect("Li_0 recurrence term"),
            Expr::pow(x.clone(), -1).expect("nonzero recurrence argument"),
        ]);
        assert_eq!(
            rational_function(&derivative_one),
            rational_function(&recurrence)
        );
        assert!(
            recurrence
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x.clone()))
        );

        let square = Expr::pow(x.clone(), 2).expect("square");
        let derivative_composed = differentiate(&polylog(1, square).unwrap(), &variable)
            .expect("differentiate composed Li_1");
        let denominator = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), Expr::pow(x.clone(), 2).unwrap()]),
        ]);
        let expected_composed = Expr::mul([
            Expr::integer(2),
            x,
            Expr::pow(denominator, -1).expect("composed inverse"),
        ]);
        assert_eq!(
            rational_function(&derivative_composed),
            rational_function(&expected_composed)
        );
    }

    #[test]
    fn convergence_boundaries_and_negative_order_resource_limit_are_rejected() {
        assert_eq!(
            polylog(0, Expr::integer(1)),
            Err(PolylogError::OutsideConvergenceDomain { order: 0 })
        );
        for value in [-1, 1, 2] {
            assert_eq!(
                polylog(1, Expr::integer(value)),
                Err(PolylogError::OutsideConvergenceDomain { order: 1 })
            );
        }
        for value in [-1, 1, 2, -2] {
            assert_eq!(
                polylog(3, Expr::integer(value)),
                Err(PolylogError::OutsideConvergenceDomain { order: 3 })
            );
        }
        assert_eq!(
            polylog(-1, Expr::integer(1)),
            Err(PolylogError::OutsideConvergenceDomain { order: -1 })
        );
        assert_eq!(
            polylog(
                -i32::try_from(MAX_EXACT_NEGATIVE_POLYLOG_ORDER).unwrap() - 1,
                Expr::symbol("x"),
            ),
            Err(PolylogError::NegativeOrderLimit {
                order: -129,
                maximum: MAX_EXACT_NEGATIVE_POLYLOG_ORDER,
            })
        );
    }

    #[test]
    fn exact_rational_order_zero_preserves_rational_values() {
        let value = polylog(0, rational(-1, 2)).expect("Li_0(-1/2)");
        assert_eq!(
            value.as_rational().cloned(),
            Some(BigRational::new(BigInt::from(-1), BigInt::from(3)))
        );
    }
}
