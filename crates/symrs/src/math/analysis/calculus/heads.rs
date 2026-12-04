//! Derivative rules for argument-carrying real heads.

use num_bigint::BigInt;
use num_traits::Zero;

use crate::{DomainCondition, Expr, Symbol};

use super::construction::real_quotient;
use super::{
    DERIVATIVE_FUNCTION_NAME, DifferentiationError, REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE, REAL_POWER_FUNCTION_NAME,
    derivative_application,
};

pub(crate) fn reciprocal_inverse_alias(name: &str, arity: usize) -> Option<&'static str> {
    Some(match (name, arity) {
        ("arccot", 1) => "ArcCot",
        ("arcsec", 1) => "ArcSec",
        ("arccsc", 1) => "ArcCsc",
        ("arccoth", 1) => "ArcCoth",
        ("arcsech", 1) => "ArcSech",
        ("arccsch", 1) => "ArcCsch",
        _ => return None,
    })
}

pub(super) fn differentiate_derivative_family(
    arguments: &[Expr],
    variable: &Symbol,
    differentiate: &mut impl FnMut(&Expr) -> Result<Expr, DifferentiationError>,
) -> Result<Expr, DifferentiationError> {
    let [order, function, argument] = arguments else {
        return Err(DifferentiationError::UnsupportedFunctionArity {
            function: DERIVATIVE_FUNCTION_NAME.to_owned(),
            expected: 3,
            actual: arguments.len(),
        });
    };
    let unsupported = || DifferentiationError::UnsupportedFunction {
        function: DERIVATIVE_FUNCTION_NAME.to_owned(),
    };
    if order.contains_symbol(variable) || function.contains_symbol(variable) {
        return Err(unsupported());
    }
    let next = derivative_application(
        Expr::add([order.clone(), Expr::integer(1)]),
        function.clone(),
        argument.clone(),
    )
    .ok_or_else(unsupported)?;
    Ok(Expr::mul([differentiate(argument)?, next]))
}

pub(super) fn differentiate_real_power(
    arguments: &[Expr],
    differentiate: &mut impl FnMut(&Expr) -> Result<Expr, DifferentiationError>,
) -> Result<Expr, DifferentiationError> {
    if arguments.len() != 2 {
        return Err(DifferentiationError::UnsupportedFunctionArity {
            function: REAL_POWER_FUNCTION_NAME.to_owned(),
            expected: 2,
            actual: arguments.len(),
        });
    }

    let base = &arguments[0];
    let exponent = &arguments[1];
    let base_derivative = differentiate(base)?;
    let exponent_derivative = differentiate(exponent)?;

    let exponent_term = if exponent_derivative.as_rational().is_some_and(Zero::is_zero) {
        Expr::integer(0)
    } else {
        let logarithm = Expr::apply("log", [base.clone()]).with_domain_condition(
            DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [base.clone()]),
        );
        Expr::mul([exponent_derivative, logarithm])
    };
    let base_term = if base_derivative.as_rational().is_some_and(Zero::is_zero) {
        Expr::integer(0)
    } else {
        Expr::mul([
            exponent.clone(),
            base_derivative,
            Expr::pow(base.clone(), BigInt::from(-1))?,
        ])
    };

    Ok(Expr::mul([
        Expr::apply(REAL_POWER_FUNCTION_NAME, [base.clone(), exponent.clone()]),
        Expr::add([exponent_term, base_term]),
    ])
    .with_domain_condition(DomainCondition::predicate(
        REAL_POWER_DOMAIN_PREDICATE,
        [base.clone(), exponent.clone()],
    )))
}

pub(super) fn differentiate_arctan_two_arguments(
    arguments: &[Expr],
    differentiate: &mut impl FnMut(&Expr) -> Result<Expr, DifferentiationError>,
) -> Result<Expr, DifferentiationError> {
    let [x, y] = arguments else {
        unreachable!("the two-argument head was checked")
    };
    let dx = differentiate(x)?;
    let dy = differentiate(y)?;
    let radius_squared = Expr::add([
        Expr::pow(x.clone(), BigInt::from(2))?,
        Expr::pow(y.clone(), BigInt::from(2))?,
    ]);
    let derivative = if dx.as_rational().is_some_and(Zero::is_zero)
        && dy.as_rational().is_some_and(Zero::is_zero)
    {
        Expr::integer(0)
    } else {
        let numerator = Expr::add([
            Expr::mul([x.clone(), dy]),
            Expr::mul([Expr::integer(-1), y.clone(), dx]),
        ]);
        real_quotient(numerator, radius_squared.clone())?.with_domain_condition(
            DomainCondition::predicate(
                REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
                [x.clone(), y.clone()],
            ),
        )
    };
    Ok(derivative.with_domain_condition(DomainCondition::NonZero(radius_squared)))
}
