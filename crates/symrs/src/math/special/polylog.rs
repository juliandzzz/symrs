//! Exact real polylogarithm values at integer orders and their real domains.
//!
//! Orders zero and one reduce to rational and logarithmic expressions. Higher
//! positive orders remain exact named function nodes, while negative orders use
//! the rational recurrence. Symbolic arguments retain explicit domain guards.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use thiserror::Error;

use super::contains_explicit_complex_value;
use crate::math::REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE;
use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, ExactConstant, Expr, ExprError};

/// Largest negative order magnitude representable by the integer API.
pub const MAX_EXACT_NEGATIVE_POLYLOG_ORDER: usize = i32::MIN.unsigned_abs() as usize;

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
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("cannot reserve storage for polylogarithm coefficients")]
    Allocation,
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
/// Li_n(x) for n >= 2 is retained as an exact
/// named function node except for exact special values such as Li_2(1) and
/// Li_2(1/2); positive orders require |x| < 1 or the convergent endpoint 1.
/// Negative orders are expanded as exact rational functions. Explicit
/// exact-rational arguments outside each domain return an error. Symbolic
/// arguments carry the appropriate domain predicates.
///
/// This integer-only constructor does not accept symbolic orders. Use
/// polylog_with_order for exact symbolic or noninteger orders; it carries the
/// power-series convergence condition and fails for exact arguments outside
/// the open unit disk. Higher positive integer orders remain opaque exact
/// values.
///
/// # Errors
/// Returns a recurrence error or [`PolylogError::OutsideConvergenceDomain`]
/// for an exact rational argument outside its real domain.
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
    if contains_inexact_expression(&order)? || contains_inexact_expression(&argument)? {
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
        return Ok(polylog(integer_order, argument)?
            .with_conditions(order.domain_conditions().iter().cloned()));
    }

    if argument
        .as_rational()
        .is_some_and(|value| !in_open_unit_interval(value))
    {
        return Err(PolylogError::SymbolicOrderOutsideConvergenceDomain);
    }
    if argument.as_rational().is_some_and(Zero::is_zero) {
        return Ok(Expr::integer(0).with_conditions(
            order
                .domain_conditions()
                .iter()
                .chain(argument.domain_conditions())
                .cloned(),
        ));
    }

    let mut value = Expr::apply("PolyLog", [order, argument.clone()]);
    if argument.as_rational().is_none() {
        let predicate = if contains_explicit_complex_value(&argument)? {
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
        if contains_explicit_complex_value(&argument)? {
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
        let predicate = if contains_explicit_complex_value(&argument)? {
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
    if argument.is_zero() {
        return Ok(with_argument_conditions(Expr::integer(0), &argument));
    }
    if argument
        .as_rational()
        .is_some_and(|value| value == &BigRational::from_integer(BigInt::from(1)))
    {
        return Err(PolylogError::OutsideConvergenceDomain { order });
    }

    let numerator = negative_order_numerator(order.unsigned_abs() as usize, &argument)?;
    let denominator = one_minus(&argument);
    let exponent = i64::from(order) - 1;
    let value = Expr::mul([numerator, Expr::pow(denominator, exponent)?]);
    Ok(with_argument_conditions(value, &argument))
}

/// Li_{-n}(x) has numerator x times the Eulerian polynomial of degree n-1.
fn negative_order_numerator(order: usize, argument: &Expr) -> Result<Expr, PolylogError> {
    let coefficients = negative_order_coefficients(order)?;
    let mut terms = Vec::new();
    terms
        .try_reserve_exact(order)
        .map_err(|_| PolylogError::Allocation)?;
    for (k, coefficient) in coefficients.into_iter().enumerate() {
        crate::check_cancelled()?;
        terms.push(Expr::mul([
            Expr::integer(coefficient),
            Expr::pow(argument.clone(), k + 1)?,
        ]));
    }
    Ok(Expr::add(terms))
}

pub(in crate::math) fn negative_order_coefficients(
    order: usize,
) -> Result<Vec<BigInt>, PolylogError> {
    let mut coefficients = vec![BigInt::one()];
    for n in 2..=order {
        crate::check_cancelled()?;
        coefficients
            .try_reserve(1)
            .map_err(|_| PolylogError::Allocation)?;
        coefficients.push(BigInt::zero());
        for k in (1..n).rev() {
            crate::check_cancelled()?;
            coefficients[k] = &coefficients[k] * (k + 1) + &coefficients[k - 1] * (n - k);
        }
    }
    Ok(coefficients)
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

fn contains_inexact_expression(expression: &Expr) -> Result<bool, crate::Cancelled> {
    for node in expression.subexprs() {
        crate::check_cancelled()?;
        if super::is_inexact_node(node.view()) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn with_argument_conditions(value: Expr, argument: &Expr) -> Expr {
    value.with_conditions(argument.domain_conditions().iter().cloned())
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::{
        POLYLOG_POWER_SERIES_DOMAIN_PREDICATE, PolylogError,
        REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE, polylog, polylog_two_at_half, polylog_with_order,
    };
    use crate::math::rational_function::RationalFunction;
    use crate::math::{
        REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE, differentiate,
    };
    use crate::{DomainCondition, ExactConstant, Expr, ExprView, Symbol};

    fn rational(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero denominator")
    }

    fn rational_function(value: &Expr) -> RationalFunction {
        RationalFunction::from_expr_algebraic(value).expect("rational expression")
    }

    #[test]
    fn order_and_argument_guards_survive_constant_reductions() {
        let order_guard = DomainCondition::NonZero(Expr::symbol("x"));
        let argument_guard = DomainCondition::NonZero(Expr::symbol("y"));
        for order in [Expr::integer(1), Expr::symbol("s"), rational(1, 2)] {
            let value = polylog_with_order(
                order.with_domain_condition(order_guard.clone()),
                Expr::integer(0).with_domain_condition(argument_guard.clone()),
            )
            .unwrap();
            assert!(value.is_zero());
            assert!(value.domain_conditions().contains(&order_guard));
            assert!(value.domain_conditions().contains(&argument_guard));
        }
    }

    #[test]
    fn imaginary_guard_operands_do_not_change_real_convergence_domains() {
        let argument_guard =
            DomainCondition::NonZero(Expr::exact_constant(ExactConstant::ImaginaryUnit));
        let order_guard = DomainCondition::NonZero(Expr::symbol("u"));
        let argument = Expr::symbol("x").with_domain_condition(argument_guard.clone());
        for (order, predicate) in [
            (Expr::integer(1), REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE),
            (Expr::symbol("s"), REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE),
        ] {
            let result = polylog_with_order(
                order.with_domain_condition(order_guard.clone()),
                argument.clone(),
            )
            .unwrap();
            let guards = result.domain_conditions();
            assert!(guards.contains(&argument_guard));
            assert!(guards.contains(&order_guard));
            assert!(guards.iter().any(|guard| matches!(
                guard, DomainCondition::Predicate { name, .. } if name.as_ref() == predicate
            )));
            assert!(!guards.iter().any(|guard| matches!(
                guard, DomainCondition::Predicate { name, .. }
                    if name.as_ref() == POLYLOG_POWER_SERIES_DOMAIN_PREDICATE
            )));
        }
    }

    #[test]
    fn shared_argument_is_scanned_once_per_node() {
        let mut argument = Expr::symbol("x");
        for _ in 0..32 {
            argument = Expr::apply("f", [argument.clone(), argument]);
        }
        let value = polylog_with_order(Expr::integer(2), argument).unwrap();
        assert!(value.domain_conditions().iter().any(|guard| matches!(
            guard, DomainCondition::Predicate { name, .. }
                if name.as_ref() == REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE
        )));
    }

    #[test]
    fn order_zero_values_are_exact_except_at_the_pole() {
        assert_eq!(polylog(0, rational(0, 1)).unwrap(), Expr::integer(0));
        assert_eq!(polylog(0, rational(1, 2)).unwrap(), Expr::integer(1));
        assert_eq!(polylog(0, rational(-1, 2)).unwrap(), rational(-1, 3));
        assert_eq!(polylog(0, Expr::integer(-1)).unwrap(), rational(-1, 2));
        assert_eq!(polylog(0, Expr::integer(2)).unwrap(), Expr::integer(-2));

        let symbolic = polylog(0, Expr::symbol("x")).expect("symbolic Li_0");
        assert!(
            symbolic
                .domain_conditions()
                .contains(&DomainCondition::NonZero(Expr::symbol("x") - 1))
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
        assert_eq!(
            at_half,
            Expr::apply("PolyLog", [order.clone(), rational(1, 2)])
        );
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
                .contains(&DomainCondition::NonZero(Expr::symbol("x") - 1))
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
    fn convergence_boundaries_are_rejected() {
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
    }

    #[test]
    fn large_negative_polylog_matches_alternating_zeta() {
        let factor = (BigInt::from(1) << 130usize) - 1u8;
        let zeta = crate::math::zeta(-129).unwrap();
        assert_eq!(
            polylog(-129, Expr::integer(-1)).unwrap(),
            Expr::mul([Expr::integer(factor), zeta])
        );
        assert_eq!(
            polylog(i32::MIN, Expr::integer(0)).unwrap(),
            Expr::integer(0)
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
