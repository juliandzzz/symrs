//! Exact integer Riemann zeta constants and symbolic real Hurwitz zeta.
//!
//! Nonpositive orders are evaluated from the Bernoulli-number formula within a
//! fixed bound. Positive orders above the pole at one remain named exact
//! constants in the expression DAG; no numerical approximation is performed.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use thiserror::Error;

use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, ExprError};

/// Largest absolute negative integer order evaluated exactly by the zeta API.
pub const MAX_EXACT_NEGATIVE_ZETA_ORDER: u32 = 128;

/// Errors returned when constructing an integer-order zeta value.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ZetaError {
    /// The zeta function has a pole at the requested order.
    #[error("the Riemann zeta function has a pole at order 1")]
    PoleAtOne,
    /// Exact Bernoulli evaluation is bounded to control coefficient growth.
    #[error("negative zeta order {order} exceeds the exact-evaluation limit {maximum}")]
    NegativeOrderLimit { order: i32, maximum: u32 },
    /// An exact expression constructor rejected an internally generated value.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Constructs the Riemann zeta value at an integer order.
///
/// For nonpositive integers this returns the exact rational value using
/// zeta(-n) = (-1)^n B_(n+1)/(n+1), with the convention B_1 = -1/2, for
/// 0 <= n <= MAX_EXACT_NEGATIVE_ZETA_ORDER. At positive integer orders greater
/// than one, it returns an unevaluated exact zeta(order) function node. Order
/// one is rejected because the function is singular there.
///
/// # Errors
/// Returns ZetaError::PoleAtOne at order 1 and ZetaError::NegativeOrderLimit
/// below the supported negative-order bound.
pub fn zeta(order: i32) -> Result<Expr, ZetaError> {
    if order == 1 {
        return Err(ZetaError::PoleAtOne);
    }

    if order > 1 {
        return Ok(Expr::apply("zeta", [Expr::integer(order)]));
    }

    let magnitude = order.unsigned_abs();
    if magnitude > MAX_EXACT_NEGATIVE_ZETA_ORDER {
        return Err(ZetaError::NegativeOrderLimit {
            order,
            maximum: MAX_EXACT_NEGATIVE_ZETA_ORDER,
        });
    }

    let bernoulli = bernoulli_number(magnitude + 1);
    let signed = if magnitude.is_multiple_of(2) {
        bernoulli
    } else {
        -bernoulli
    };
    let denominator = BigRational::from_integer(BigInt::from(magnitude + 1));
    Ok(Expr::from_rational(signed / denominator)?)
}

/// Constructs real Hurwitz zeta for shift a > 0 and order s ≠ 1.
pub fn hurwitz_zeta(order: Expr, shift: Expr) -> Expr {
    let pole_offset = Expr::add([order.clone(), Expr::integer(-1)]);
    Expr::apply("Zeta", [order, shift.clone()]).with_conditions([
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [shift]),
        DomainCondition::NonZero(pole_offset),
    ])
}

fn bernoulli_number(index: u32) -> BigRational {
    let mut values = Vec::with_capacity(index as usize + 1);
    values.push(BigRational::one());

    for m in 1..=index {
        let mut sum = BigRational::from_integer(BigInt::from(0));
        for (k, value) in values.iter().enumerate() {
            let coefficient = binomial(m + 1, k as u32);
            sum += BigRational::from_integer(coefficient) * value;
        }
        let divisor = BigRational::from_integer(BigInt::from(m + 1));
        values.push(-sum / divisor);
    }

    values[index as usize].clone()
}

fn binomial(n: u32, k: u32) -> BigInt {
    let k = k.min(n - k);
    let mut result = BigInt::one();
    for index in 0..k {
        result *= BigInt::from(n - index);
        result /= BigInt::from(index + 1);
    }
    result
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::{MAX_EXACT_NEGATIVE_ZETA_ORDER, ZetaError, zeta};
    use crate::ExprView;

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    #[test]
    fn nonpositive_integer_values_are_exact_rationals() {
        let cases = [
            (0, -1, 2),
            (-1, -1, 12),
            (-2, 0, 1),
            (-3, 1, 120),
            (-5, -1, 252),
            (-7, 1, 240),
        ];

        for (order, numerator, denominator) in cases {
            assert_eq!(
                zeta(order)
                    .expect("supported integer zeta value")
                    .as_rational()
                    .cloned(),
                Some(rational(numerator, denominator)),
                "zeta({order})"
            );
        }
    }

    #[test]
    fn positive_convergent_orders_remain_named_exact_constants() {
        let value = zeta(2).expect("positive order is convergent");
        assert!(matches!(
            value.view(),
            ExprView::Function { function, args }
                if function.name() == "zeta"
                    && args == [crate::Expr::integer(2)]
        ));
    }

    #[test]
    fn pole_and_negative_order_resource_bound_are_explicit() {
        assert_eq!(zeta(1), Err(ZetaError::PoleAtOne));
        assert!(zeta(-(MAX_EXACT_NEGATIVE_ZETA_ORDER as i32)).is_ok());
        assert_eq!(
            zeta(-((MAX_EXACT_NEGATIVE_ZETA_ORDER as i32) + 1)),
            Err(ZetaError::NegativeOrderLimit {
                order: -((MAX_EXACT_NEGATIVE_ZETA_ORDER as i32) + 1),
                maximum: MAX_EXACT_NEGATIVE_ZETA_ORDER,
            })
        );
        assert!(matches!(
            zeta(i32::MIN),
            Err(ZetaError::NegativeOrderLimit { .. })
        ));
    }
}
