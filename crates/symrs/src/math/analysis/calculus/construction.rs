//! Expression construction helpers for generated derivatives.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;

use crate::{DomainCondition, Expr, ExprError};

use super::REAL_POSITIVE_DOMAIN_PREDICATE;

pub(crate) const DERIVATIVE_FUNCTION_NAME: &str = "Derivative";

pub(crate) fn derivative_application(order: Expr, function: Expr, argument: Expr) -> Option<Expr> {
    let symbol = function.as_symbol()?;
    Some(if order.as_rational().is_some_and(Zero::is_zero) {
        Expr::apply(symbol.name(), [argument]).with_conditions(
            order
                .domain_conditions()
                .iter()
                .chain(function.domain_conditions())
                .cloned(),
        )
    } else {
        Expr::apply(DERIVATIVE_FUNCTION_NAME, [order, function, argument])
    })
}

pub(super) fn inverse_positive_sqrt(radicand: Expr) -> Result<Expr, ExprError> {
    Expr::pow_rational(
        radicand.clone(),
        BigRational::new(BigInt::from(-1), BigInt::from(2)),
    )
    .map(|power| {
        power.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [radicand],
        ))
    })
}

pub(super) fn real_quotient(numerator: Expr, denominator: Expr) -> Result<Expr, ExprError> {
    if numerator
        .as_rational()
        .is_some_and(num_traits::Zero::is_zero)
    {
        return Ok(numerator);
    }
    Ok(Expr::mul([
        numerator,
        Expr::pow(denominator, BigInt::from(-1))?,
    ]))
}
