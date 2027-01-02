//! Exact integer Riemann zeta constants and symbolic real Hurwitz zeta.
//!
//! Nonpositive orders are evaluated from the Bernoulli-number formula.
//! Positive orders above the pole at one remain named exact
//! constants in the expression DAG; no numerical approximation is performed.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::ntheory::{BernoulliError, bernoulli_numbers};
use thiserror::Error;

use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, ExactConstant, Expr, ExprError};

/// Largest negative order magnitude representable by the integer API.
pub const MAX_EXACT_NEGATIVE_ZETA_ORDER: u32 = i32::MIN.unsigned_abs();

/// Largest positive even integer order representable by the integer API.
pub const MAX_EXACT_EVEN_ZETA_ORDER: i32 = i32::MAX - 1;

/// Errors returned when constructing an integer-order zeta value.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ZetaError {
    /// The zeta function has a pole at the requested order.
    #[error("the Riemann zeta function has a pole at order 1")]
    PoleAtOne,
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("cannot reserve storage for Bernoulli coefficients")]
    Allocation,
    /// An exact expression constructor rejected an internally generated value.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Constructs the Riemann zeta value at an integer order.
///
/// For nonpositive integers this returns the exact rational value using
/// zeta(-n) = (-1)^n B_(n+1)/(n+1), with the convention B_1 = -1/2.
/// For positive integers above one it returns an unevaluated exact zeta(order)
/// function node. Order one is rejected because the function is singular there.
///
/// # Errors
/// Returns ZetaError::PoleAtOne at order 1 or a recurrence error.
pub fn zeta(order: i32) -> Result<Expr, ZetaError> {
    if order == 1 {
        return Err(ZetaError::PoleAtOne);
    }

    if order > 1 {
        return Ok(Expr::apply("zeta", [Expr::integer(order)]));
    }

    let magnitude = order.unsigned_abs();
    if magnitude != 0 && magnitude.is_multiple_of(2) {
        return Ok(Expr::integer(0));
    }
    let bernoulli = bernoulli_number(magnitude + 1)?;
    let signed = if magnitude.is_multiple_of(2) {
        bernoulli
    } else {
        -bernoulli
    };
    let denominator = BigRational::from_integer(BigInt::from(magnitude + 1));
    Ok(Expr::from_rational(signed / denominator)?)
}

/// Returns the exact value of the Riemann zeta function at a positive even
/// integer, or None for other orders.
///
/// The closed form is zeta(2n) = (-1)^(n+1) B_(2n) (2 Pi)^(2n) / (2 (2n)!).
/// It is exposed separately from [`zeta`] so the integer constructor keeps
/// positive orders as named constants while the unified normalizer
/// can fold the Basel-type values.
pub fn exact_positive_even_zeta(order: i32) -> Result<Option<Expr>, ZetaError> {
    if order <= 1 || order % 2 != 0 {
        return Ok(None);
    }

    let half_order = order / 2;
    let bernoulli = bernoulli_number(order.unsigned_abs())?;
    let sign = if half_order % 2 == 0 { -1 } else { 1 };
    let two_power = BigInt::from(2).pow(order.unsigned_abs());
    let factorial = super::factorial(order.unsigned_abs() as usize)?;
    let numerator = BigInt::from(sign) * bernoulli.numer() * two_power;
    let denominator = bernoulli.denom() * BigInt::from(2) * factorial;
    let coefficient = BigRational::new(numerator, denominator);
    Ok(Some(Expr::mul([
        Expr::from_rational(coefficient)?,
        Expr::pow(Expr::exact_constant(ExactConstant::Pi), order)?,
    ])))
}

/// Constructs real Hurwitz zeta for shift a > 0 and order s ≠ 1.
pub fn hurwitz_zeta(order: Expr, shift: Expr) -> Expr {
    let pole_offset = Expr::add([order.clone(), Expr::integer(-1)]);
    Expr::apply("Zeta", [order, shift.clone()]).with_conditions([
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [shift]),
        DomainCondition::NonZero(pole_offset),
    ])
}

fn bernoulli_number(index: u32) -> Result<BigRational, ZetaError> {
    let mut numbers = bernoulli_numbers(index as usize).map_err(|error| match error {
        BernoulliError::Cancelled(reason) => ZetaError::Cancelled(reason),
        BernoulliError::Allocation => ZetaError::Allocation,
    })?;
    Ok(numbers.pop().expect("B₀ exists"))
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::{ZetaError, exact_positive_even_zeta, zeta};
    use crate::{ExactConstant, Expr, ExprView};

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
    fn positive_even_values_fold_to_pi_powers() {
        let two = exact_positive_even_zeta(2)
            .expect("zeta(2) reduction")
            .expect("supported even order");
        let expected_two = Expr::mul([
            Expr::from_rational(rational(1, 6)).expect("1/6"),
            Expr::pow(Expr::exact_constant(ExactConstant::Pi), 2).expect("Pi squared"),
        ]);
        assert_eq!(two, expected_two);

        let four = exact_positive_even_zeta(4)
            .expect("zeta(4) reduction")
            .expect("supported even order");
        let expected_four = Expr::mul([
            Expr::from_rational(rational(1, 90)).expect("1/90"),
            Expr::pow(Expr::exact_constant(ExactConstant::Pi), 4).expect("Pi fourth"),
        ]);
        assert_eq!(four, expected_four);
        assert_eq!(exact_positive_even_zeta(3).unwrap(), None);
        let scale = -zeta(-65).unwrap().as_rational().unwrap() * (BigInt::from(1) << 65usize)
            / (1..=65).map(BigInt::from).product::<BigInt>();
        assert_eq!(
            exact_positive_even_zeta(66).unwrap(),
            Some(Expr::mul([
                Expr::from_rational(scale).unwrap(),
                Expr::pow(Expr::exact_constant(ExactConstant::Pi), 66).unwrap(),
            ]))
        );
    }

    #[test]
    fn zeta_handles_high_negative_orders_and_the_pole() {
        assert_eq!(zeta(1), Err(ZetaError::PoleAtOne));
        assert_eq!(zeta(i32::MIN).unwrap(), Expr::integer(0));
        assert_ne!(zeta(-129).unwrap(), Expr::integer(0));
    }
}
