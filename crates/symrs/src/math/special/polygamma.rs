use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use thiserror::Error;

use super::zeta::{ZetaError, zeta};
use crate::{DomainCondition, ExactConstant, Expr, ExprError};

/// Domain predicate for real PolyGamma: order is a nonnegative integer and the argument is positive.
pub use crate::math::primitives::domain_predicates::REAL_POLYGAMMA_DOMAIN_PREDICATE;

/// Errors from exact, guarded real PolyGamma construction.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PolyGammaError {
    #[error("PolyGamma order must be a nonnegative integer")]
    InvalidOrder,
    #[error("PolyGamma is only supported on positive real arguments")]
    OutsideDomain,
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("PolyGamma shift does not fit a machine index")]
    ShiftOverflow,
    #[error("PolyGamma successor order exceeds the supported integer range")]
    OrderOverflow,
    #[error(transparent)]
    Zeta(#[from] ZetaError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Construct real PolyGamma(n, x) for a fixed nonnegative integer order.
///
/// For order n >= 1 and an exact positive integer m, the value is reduced to
/// (-1)^(n+1) n! (zeta(n+1) - H_(m-1)^(n+1)); for an exact positive half-integer
/// m + 1/2, it is the psi^(n)(1/2) zeta value plus exact rational recurrence
/// corrections. zeta(2) is represented as Pi^2/6. Other positive exact rational arguments
/// remain named exact PolyGamma values. Order zero (digamma) is also retained as
/// a named value because exact integer values require Euler's constant.
///
/// Exact rational arguments must be positive real; nonpositive arguments return
/// PolyGammaError::OutsideDomain. Symbolic arguments carry
/// REAL_POLYGAMMA_DOMAIN_PREDICATE.
pub fn polygamma(order: i32, argument: Expr) -> Result<Expr, PolyGammaError> {
    if order < 0 {
        return Err(PolyGammaError::InvalidOrder);
    }
    if let Some(value) = argument.as_rational() {
        if value <= &BigRational::zero() {
            return Err(PolyGammaError::OutsideDomain);
        }
        let conditions = argument.domain_conditions().to_vec();
        if let Some(expression) = exact_polygamma_value(order, value)? {
            return Ok(expression.with_conditions(conditions));
        }
        return Ok(
            Expr::apply("PolyGamma", [Expr::integer(order), argument]).with_conditions(conditions)
        );
    }
    Ok(
        Expr::apply("PolyGamma", [Expr::integer(order), argument.clone()]).with_domain_condition(
            DomainCondition::predicate(
                REAL_POLYGAMMA_DOMAIN_PREDICATE,
                [Expr::integer(order), argument],
            ),
        ),
    )
}

/// Construct d/dx PolyGamma(n, x) = PolyGamma(n + 1, x).
pub fn polygamma_derivative(order: i32, argument: Expr) -> Result<Expr, PolyGammaError> {
    if order < 0 {
        return Err(PolyGammaError::InvalidOrder);
    }
    let next_order = order.checked_add(1).ok_or(PolyGammaError::OrderOverflow)?;
    polygamma(next_order, argument)
}

fn exact_polygamma_value(
    order: i32,
    argument: &BigRational,
) -> Result<Option<Expr>, PolyGammaError> {
    if order == 0 {
        return Ok(None);
    }
    let is_half_integer = argument.denom() == &BigInt::from(2);
    if !is_half_integer && !argument.is_integer() {
        return Ok(None);
    }
    let shift = argument
        .to_integer()
        .to_usize()
        .ok_or(PolyGammaError::ShiftOverflow)?;
    let power = order.checked_add(1).ok_or(PolyGammaError::OrderOverflow)?;
    let factorial = super::factorial(order.unsigned_abs() as usize)?;
    let signed_factorial = if order % 2 == 1 {
        BigRational::from_integer(factorial)
    } else {
        -BigRational::from_integer(factorial)
    };

    let (zeta_coefficient, rational_part) = if is_half_integer {
        let two_power = BigInt::one() << power.unsigned_abs();
        let zeta_coefficient = &signed_factorial * BigRational::from_integer(two_power.clone() - 1);
        let correction = -&signed_factorial
            * BigRational::from_integer(two_power)
            * harmonic_sum(power.unsigned_abs(), shift, true)?;
        (zeta_coefficient, correction)
    } else {
        let correction = -&signed_factorial * harmonic_sum(power.unsigned_abs(), shift - 1, false)?;
        (signed_factorial, correction)
    };

    let value = scaled_zeta(power, zeta_coefficient)?;
    if rational_part.is_zero() {
        Ok(Some(value))
    } else {
        Ok(Some(Expr::add([
            value,
            Expr::from_rational(rational_part)?,
        ])))
    }
}

fn harmonic_sum(power: u32, terms: usize, odd: bool) -> Result<BigRational, crate::Cancelled> {
    let mut sum = BigRational::zero();
    for term in 1..=terms {
        crate::check_cancelled()?;
        let denominator = if odd {
            BigInt::from(term) * 2 - 1
        } else {
            BigInt::from(term)
        };
        sum += BigRational::new(BigInt::one(), denominator.pow(power));
    }
    Ok(sum)
}

fn scaled_zeta(power: i32, coefficient: BigRational) -> Result<Expr, PolyGammaError> {
    if power == 2 {
        let scale = coefficient / BigRational::from_integer(BigInt::from(6));
        return Ok(Expr::mul([Expr::from_rational(scale)?, pi_squared()]));
    }
    Ok(Expr::mul([Expr::from_rational(coefficient)?, zeta(power)?]))
}

fn pi_squared() -> Expr {
    Expr::pow(Expr::exact_constant(ExactConstant::Pi), 2)
        .expect("squaring the exact constant Pi is valid")
}

#[cfg(test)]
mod tests {
    use super::{PolyGammaError, REAL_POLYGAMMA_DOMAIN_PREDICATE, polygamma, polygamma_derivative};
    use crate::{DomainCondition, ExactConstant, Expr};

    fn rational(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero denominator")
    }

    fn pi_squared() -> Expr {
        Expr::pow(Expr::exact_constant(ExactConstant::Pi), 2).expect("pi squared")
    }

    #[test]
    fn polygamma_is_guarded_and_derivative_increments_order() {
        let x = Expr::symbol("x");
        let value = polygamma(2, x.clone()).unwrap();
        assert!(value.to_string().contains("PolyGamma(2, x)"));
        assert!(
            value
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_POLYGAMMA_DOMAIN_PREDICATE,
                    [Expr::integer(2), x.clone()]
                ))
        );
        assert!(
            polygamma_derivative(2, x.clone())
                .unwrap()
                .to_string()
                .contains("PolyGamma(3, x)")
        );
        assert!(polygamma(0, Expr::integer(2)).is_ok());
        assert_eq!(
            polygamma(0, Expr::integer(0)),
            Err(PolyGammaError::OutsideDomain)
        );
        assert_eq!(polygamma(-1, x), Err(PolyGammaError::InvalidOrder));
        assert_eq!(
            polygamma_derivative(-1, Expr::symbol("x")),
            Err(PolyGammaError::InvalidOrder)
        );
    }

    #[test]
    fn integer_and_half_integer_values_are_reduced_exactly() {
        let pi_squared = pi_squared();
        assert_eq!(
            polygamma(1, Expr::integer(1)).unwrap(),
            Expr::mul([rational(1, 6), pi_squared.clone()])
        );
        assert_eq!(
            polygamma(1, rational(1, 2)).unwrap(),
            Expr::mul([rational(1, 2), pi_squared.clone()])
        );
        assert_eq!(
            polygamma(1, Expr::integer(2)).unwrap(),
            Expr::add([
                Expr::mul([rational(1, 6), pi_squared.clone()]),
                Expr::integer(-1),
            ])
        );
        assert_eq!(
            polygamma(1, rational(3, 2)).unwrap(),
            Expr::add([Expr::mul([rational(1, 2), pi_squared]), Expr::integer(-4),])
        );

        let zeta_three = Expr::apply("zeta", [Expr::integer(3)]);
        assert_eq!(
            polygamma(2, Expr::integer(1)).unwrap(),
            Expr::mul([Expr::integer(-2), zeta_three.clone()])
        );
        assert_eq!(
            polygamma(2, rational(1, 2)).unwrap(),
            Expr::mul([Expr::integer(-14), zeta_three])
        );
        let zeta_three = Expr::apply("zeta", [Expr::integer(3)]);
        assert_eq!(
            polygamma(2, rational(3, 2)).unwrap(),
            Expr::add([
                Expr::mul([Expr::integer(-14), zeta_three]),
                Expr::integer(16)
            ])
        );
        let zeta_four = Expr::apply("zeta", [Expr::integer(4)]);
        assert_eq!(
            polygamma(3, rational(5, 2)).unwrap(),
            Expr::add([
                Expr::mul([Expr::integer(90), zeta_four]),
                rational(-2624, 27)
            ])
        );
    }

    #[test]
    fn unsupported_exact_arguments_remain_named_values() {
        assert!(
            polygamma(1, rational(1, 3))
                .unwrap()
                .to_string()
                .contains("PolyGamma(1, 1/3)")
        );
        assert!(
            polygamma(0, Expr::integer(2))
                .unwrap()
                .to_string()
                .contains("PolyGamma(0, 2)")
        );
    }

    #[test]
    fn polygamma_reduces_large_orders_and_shifts_exactly() {
        let expected = Expr::mul([
            Expr::integer(
                (2..=129)
                    .map(num_bigint::BigInt::from)
                    .product::<num_bigint::BigInt>(),
            ),
            Expr::apply("zeta", [Expr::integer(130)]),
        ]);
        assert_eq!(polygamma(129, Expr::integer(1)).unwrap(), expected);
        for numerator in [1024, 1025] {
            let previous = polygamma(1, rational(numerator, 2)).unwrap();
            let next = polygamma(1, rational(numerator + 2, 2)).unwrap();
            assert_eq!(
                next,
                Expr::add([previous, rational(-4, numerator * numerator)])
            );
        }
        assert_eq!(
            polygamma(i32::MAX, Expr::integer(1)),
            Err(PolyGammaError::OrderOverflow)
        );
        let beyond_index = num_bigint::BigInt::from(usize::MAX) + 1u8;
        assert_eq!(
            polygamma(1, Expr::integer(beyond_index)),
            Err(PolyGammaError::ShiftOverflow)
        );
    }
}
