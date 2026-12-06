use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use thiserror::Error;

use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, ExprError};

/// Maximum positive integer argument evaluated exactly by gamma.
///
/// The bound also applies to the exact target value produced by
/// gamma_successor.
pub const MAX_GAMMA_INTEGER_ARGUMENT: u32 = 512;

/// Domain predicate attached to symbolic real Gamma and Digamma applications.
///
/// It means that the argument is real and is not a non-positive integer.
pub const REAL_GAMMA_DOMAIN_PREDICATE: &str = "symrs::math::real_gamma_domain";

/// Errors returned by the bounded real Gamma and Digamma constructors.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum GammaError {
    /// Gamma or Digamma has a pole at this non-positive integer argument.
    #[error("{function} has a pole at non-positive integer {argument}")]
    Pole {
        /// Function with the pole.
        function: &'static str,
        /// Exact pole location.
        argument: BigInt,
    },
    /// Exact factorial evaluation exceeded the configured argument bound.
    #[error("exact gamma evaluation at positive integer {argument} exceeds the limit {maximum}")]
    ResourceLimit {
        /// Requested Gamma argument (or recurrence target).
        argument: BigInt,
        /// Largest positive integer argument evaluated exactly.
        maximum: u32,
    },
    /// An expression constructor rejected a generated reciprocal.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Constructs the real Gamma function, evaluating positive integer arguments.
///
/// For an exact positive integer n <= MAX_GAMMA_INTEGER_ARGUMENT, this
/// returns (n - 1)! exactly. Non-positive integer arguments are poles and
/// return GammaError::Pole. Other exact rationals and symbolic arguments are
/// retained as the lowercase gamma function head; symbolic arguments carry
/// REAL_GAMMA_DOMAIN_PREDICATE, requiring a real value outside the
/// non-positive integers. This function does not evaluate other special
/// values, numerically approximate, or continue Gamma into the complex plane.
pub fn gamma(argument: &Expr) -> Result<Expr, GammaError> {
    if let Some(value) = argument.as_rational()
        && let Some(integer) = exact_integer(value)
    {
        if !integer.is_positive() {
            return Err(GammaError::Pole {
                function: "gamma",
                argument: integer,
            });
        }
        if integer > BigInt::from(MAX_GAMMA_INTEGER_ARGUMENT) {
            return Err(GammaError::ResourceLimit {
                argument: integer,
                maximum: MAX_GAMMA_INTEGER_ARGUMENT,
            });
        }
        let n = integer.to_u32().expect("integer is within the u32 limit");
        let mut factorial = BigInt::one();
        for factor in 2..n {
            factorial *= factor;
        }
        return Ok(
            Expr::integer(factorial).with_conditions(argument.domain_conditions().iter().cloned())
        );
    }

    let expression = Expr::apply("gamma", [argument.clone()]);
    if argument.as_rational().is_some() {
        Ok(expression)
    } else {
        Ok(expression.with_domain_condition(DomainCondition::predicate(
            REAL_GAMMA_DOMAIN_PREDICATE,
            [argument.clone()],
        )))
    }
}

/// Constructs the upper incomplete Gamma function on the real domain z > 0.
pub fn upper_incomplete_gamma(shape: Expr, argument: Expr) -> Expr {
    Expr::apply("Gamma", [shape, argument.clone()]).with_domain_condition(
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument]),
    )
}

/// Constructs real LogGamma on the positive real axis.
pub fn log_gamma(argument: Expr) -> Expr {
    Expr::apply("LogGamma", [argument.clone()]).with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [argument],
    ))
}

/// Constructs the real Digamma function without numerical evaluation.
///
/// Non-positive integer arguments return GammaError::Pole. Other exact
/// rationals are known to avoid its poles and remain symbolic without an
/// additional guard. Symbolic arguments carry REAL_GAMMA_DOMAIN_PREDICATE.
/// Digamma values are not reduced to harmonic numbers and Euler's constant,
/// which is not part of the current exact scalar grammar.
pub fn digamma(argument: &Expr) -> Result<Expr, GammaError> {
    reject_non_positive_integer_pole("digamma", argument)?;

    let expression = Expr::apply("digamma", [argument.clone()]);
    if argument.as_rational().is_some() {
        Ok(expression)
    } else {
        Ok(expression.with_domain_condition(DomainCondition::predicate(
            REAL_GAMMA_DOMAIN_PREDICATE,
            [argument.clone()],
        )))
    }
}

/// Constructs Gamma(z + 1) by the recurrence z * Gamma(z).
///
/// The recurrence is represented only on its common real domain, excluding
/// non-positive integer z. Exact integer targets remain subject to
/// MAX_GAMMA_INTEGER_ARGUMENT.
pub fn gamma_successor(argument: &Expr) -> Result<Expr, GammaError> {
    let current = gamma(argument)?;
    if let Some(value) = argument.as_rational()
        && let Some(integer) = exact_integer(value)
    {
        let target = integer + BigInt::one();
        if target > BigInt::from(MAX_GAMMA_INTEGER_ARGUMENT) {
            return Err(GammaError::ResourceLimit {
                argument: target,
                maximum: MAX_GAMMA_INTEGER_ARGUMENT,
            });
        }
    }
    Ok(Expr::mul([argument.clone(), current]))
}

/// Constructs Digamma(z + 1) by Digamma(z) + 1/z.
///
/// The reciprocal contributes an explicit nonzero guard when z is symbolic;
/// the Digamma term excludes every non-positive integer.
pub fn digamma_successor(argument: &Expr) -> Result<Expr, GammaError> {
    let current = digamma(argument)?;
    let reciprocal = Expr::pow(argument.clone(), BigInt::from(-1))?;
    Ok(Expr::add([current, reciprocal]))
}

/// Constructs the derivative of Gamma with respect to its argument:
/// Gamma'(z) = Gamma(z) * Digamma(z).
///
/// This formula helper does not add a chain rule to the crate-wide
/// crate::math::differentiate dispatcher.
pub fn gamma_derivative(argument: &Expr) -> Result<Expr, GammaError> {
    Ok(Expr::mul([gamma(argument)?, digamma(argument)?]))
}

fn reject_non_positive_integer_pole(
    function: &'static str,
    argument: &Expr,
) -> Result<(), GammaError> {
    if let Some(value) = argument.as_rational()
        && let Some(integer) = exact_integer(value)
        && !integer.is_positive()
    {
        return Err(GammaError::Pole {
            function,
            argument: integer,
        });
    }
    Ok(())
}

fn exact_integer(value: &BigRational) -> Option<BigInt> {
    value.denom().is_one().then(|| value.numer().clone())
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_traits::One;

    use crate::{DomainCondition, Expr, ExprView};

    use super::{
        GammaError, MAX_GAMMA_INTEGER_ARGUMENT, REAL_GAMMA_DOMAIN_PREDICATE, digamma,
        digamma_successor, gamma, gamma_derivative, gamma_successor,
    };

    fn function_name(expression: &Expr) -> &str {
        match expression.view() {
            ExprView::Function { function, args } => {
                assert_eq!(args.len(), 1);
                function.name()
            }
            _ => panic!("expected a unary function application, got {expression}"),
        }
    }

    fn has_predicate(expression: &Expr, predicate: &str, argument: &Expr) -> bool {
        expression
            .domain_conditions()
            .iter()
            .any(|condition| match condition {
                DomainCondition::Predicate { name, args } => {
                    name.as_ref() == predicate && args.len() == 1 && args[0] == *argument
                }
                _ => false,
            })
    }

    #[test]
    fn gamma_evaluates_positive_integer_arguments_as_factorials() {
        for (argument, expected) in [(1, 1), (2, 1), (3, 2), (4, 6), (6, 120), (10, 362_880)] {
            let value = gamma(&Expr::integer(argument)).unwrap();
            assert_eq!(
                value.as_rational().unwrap().numer(),
                &BigInt::from(expected)
            );
            assert!(value.as_rational().unwrap().denom().is_one());
        }
    }

    #[test]
    fn gamma_preserves_input_conditions_when_evaluating() {
        let condition = DomainCondition::predicate("test::condition", [Expr::symbol("x")]);
        let argument = Expr::integer(5).with_domain_condition(condition.clone());
        let value = gamma(&argument).unwrap();
        assert_eq!(value.as_rational().unwrap().numer(), &BigInt::from(24));
        assert!(value.domain_conditions().contains(&condition));
    }

    #[test]
    fn gamma_and_digamma_reject_non_positive_integer_poles() {
        assert_eq!(
            gamma(&Expr::integer(0)),
            Err(GammaError::Pole {
                function: "gamma",
                argument: BigInt::from(0)
            })
        );
        assert_eq!(
            gamma(&Expr::integer(-3)),
            Err(GammaError::Pole {
                function: "gamma",
                argument: BigInt::from(-3)
            })
        );
        assert_eq!(
            digamma(&Expr::integer(-2)),
            Err(GammaError::Pole {
                function: "digamma",
                argument: BigInt::from(-2)
            })
        );
    }

    #[test]
    fn gamma_observes_the_exact_factorial_resource_limit() {
        assert!(gamma(&Expr::integer(MAX_GAMMA_INTEGER_ARGUMENT)).is_ok());
        let too_large = BigInt::from(MAX_GAMMA_INTEGER_ARGUMENT) + BigInt::from(1);
        assert_eq!(
            gamma(&Expr::integer(too_large.clone())),
            Err(GammaError::ResourceLimit {
                argument: too_large,
                maximum: MAX_GAMMA_INTEGER_ARGUMENT,
            })
        );
        assert!(matches!(
            gamma_successor(&Expr::integer(MAX_GAMMA_INTEGER_ARGUMENT)),
            Err(GammaError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn symbolic_gamma_and_digamma_are_guarded_real_function_heads() {
        let x = Expr::symbol("x");
        let gamma_x = gamma(&x).unwrap();
        let digamma_x = digamma(&x).unwrap();
        assert_eq!(function_name(&gamma_x), "gamma");
        assert_eq!(function_name(&digamma_x), "digamma");
        assert!(has_predicate(&gamma_x, REAL_GAMMA_DOMAIN_PREDICATE, &x));
        assert!(has_predicate(&digamma_x, REAL_GAMMA_DOMAIN_PREDICATE, &x));

        let noninteger_rational = Expr::rational(1, 2).unwrap();
        assert_eq!(
            function_name(&gamma(&noninteger_rational).unwrap()),
            "gamma"
        );
        assert!(
            gamma(&noninteger_rational)
                .unwrap()
                .domain_conditions()
                .is_empty()
        );
    }

    #[test]
    fn gamma_successor_is_the_recurrence_rhs_and_has_exact_values() {
        assert_eq!(
            gamma_successor(&Expr::integer(5)).unwrap(),
            Expr::integer(120)
        );
        let x = Expr::symbol("x");
        let expected = Expr::mul([x.clone(), gamma(&x).unwrap()]);
        assert_eq!(gamma_successor(&x).unwrap(), expected);
        assert!(has_predicate(
            &gamma_successor(&x).unwrap(),
            REAL_GAMMA_DOMAIN_PREDICATE,
            &x
        ));
    }

    #[test]
    fn digamma_successor_encodes_recurrence_and_nonzero_guard() {
        let x = Expr::symbol("x");
        let successor = digamma_successor(&x).unwrap();
        let expected = Expr::add([
            digamma(&x).unwrap(),
            Expr::pow(x.clone(), BigInt::from(-1)).unwrap(),
        ]);
        assert_eq!(successor, expected);
        assert!(has_predicate(&successor, REAL_GAMMA_DOMAIN_PREDICATE, &x));
        assert!(
            successor
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x))
        );
    }

    #[test]
    fn gamma_derivative_helper_uses_digamma_identity() {
        let x = Expr::symbol("x");
        assert_eq!(
            gamma_derivative(&x).unwrap(),
            Expr::mul([gamma(&x).unwrap(), digamma(&x).unwrap()])
        );
        assert_eq!(
            gamma_derivative(&Expr::integer(1)).unwrap(),
            digamma(&Expr::integer(1)).unwrap()
        );
    }
}
