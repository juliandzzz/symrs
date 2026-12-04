use num_traits::{One, Zero};
use thiserror::Error;

use crate::{DomainCondition, Expr, ExprError};

/// Domain predicate for real LogIntegral: x > 0 and x != 1.
pub const REAL_LOG_INTEGRAL_DOMAIN_PREDICATE: &str = "symrs::math::real_log_integral_domain";

/// Errors from exact, guarded real LogIntegral construction.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum LogIntegralError {
    #[error("LogIntegral is only supported for positive arguments other than one")]
    OutsideDomain,
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Construct the real logarithmic integral without numerical evaluation.
pub fn log_integral(argument: Expr) -> Result<Expr, LogIntegralError> {
    if let Some(value) = argument.as_rational() {
        if value <= &num_rational::BigRational::zero() || value.is_one() {
            return Err(LogIntegralError::OutsideDomain);
        }
        return Ok(Expr::apply("LogIntegral", [argument.clone()])
            .with_conditions(argument.domain_conditions().iter().cloned()));
    }
    Ok(
        Expr::apply("LogIntegral", [argument.clone()]).with_domain_condition(
            DomainCondition::predicate(REAL_LOG_INTEGRAL_DOMAIN_PREDICATE, [argument]),
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::{LogIntegralError, REAL_LOG_INTEGRAL_DOMAIN_PREDICATE, log_integral};
    use crate::{DomainCondition, Expr};

    #[test]
    fn log_integral_preserves_its_real_domain() {
        let x = Expr::symbol("x");
        let value = log_integral(x.clone()).unwrap();
        assert!(value.to_string().contains("LogIntegral(x)"));
        assert!(
            value
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_LOG_INTEGRAL_DOMAIN_PREDICATE,
                    [x]
                ))
        );
        assert!(log_integral(Expr::integer(2)).is_ok());
        assert_eq!(
            log_integral(Expr::integer(1)),
            Err(LogIntegralError::OutsideDomain)
        );
        assert_eq!(
            log_integral(Expr::integer(-1)),
            Err(LogIntegralError::OutsideDomain)
        );
    }
}
