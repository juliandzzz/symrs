//! Exact constructors for real special-integral functions.
//!
//! These constructors retain function heads symbolically and record only the
//! real-domain requirements needed by the corresponding definitions.

use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, ExactConstant, Expr};

pub use crate::math::domain_predicates::{
    REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
};

/// Errors returned when constructing a principal real ProductLog value.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ProductLogError {
    /// An explicitly complex argument does not belong to the supported real branch.
    #[error("principal real ProductLog does not accept complex input")]
    ComplexInput,
    /// An inexact expression cannot be assigned certified real-branch semantics.
    #[error("principal real ProductLog does not accept inexact input")]
    InexactInput,
    /// An exact rational argument is strictly below the real branch point -1/e.
    #[error("ProductLog argument is outside the principal real branch domain")]
    OutsideRealDomain,
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
}

/// Constructs the real imaginary error function (entire on the real line).
pub fn erfi(argument: Expr) -> Expr {
    Expr::apply("Erfi", [argument])
}

/// Constructs the complementary error function (entire on the real line).
pub fn erfc(argument: Expr) -> Expr {
    Expr::apply("Erfc", [argument])
}

/// Constructs the real Fresnel sine integral (entire on the real line).
pub fn fresnel_s(argument: Expr) -> Expr {
    Expr::apply("FresnelS", [argument])
}

/// Constructs the real Fresnel cosine integral (entire on the real line).
pub fn fresnel_c(argument: Expr) -> Expr {
    Expr::apply("FresnelC", [argument])
}

/// Constructs the real exponential integral, requiring a nonzero argument.
pub fn exp_integral_ei(argument: Expr) -> Expr {
    Expr::apply("ExpIntegralEi", [argument.clone()])
        .with_domain_condition(DomainCondition::NonZero(argument))
}

/// Constructs the generalized exponential integral on the real domain z > 0.
/// For order one this is E₁(z) = -Ei(-z).
pub fn exp_integral_e(order: Expr, argument: Expr) -> Expr {
    Expr::apply("ExpIntegralE", [order, argument.clone()]).with_domain_condition(
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument]),
    )
}

/// Constructs the real sine integral (entire on the real line).
pub fn sin_integral(argument: Expr) -> Expr {
    Expr::apply("SinIntegral", [argument])
}

/// Constructs the real cosine integral on the positive real axis.
pub fn cos_integral(argument: Expr) -> Expr {
    Expr::apply("CosIntegral", [argument.clone()]).with_domain_condition(
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument]),
    )
}

/// Constructs the real hyperbolic sine integral (entire on the real line).
pub fn sinh_integral(argument: Expr) -> Expr {
    Expr::apply("SinhIntegral", [argument])
}

/// Constructs the real hyperbolic cosine integral on the positive real axis.
pub fn cosh_integral(argument: Expr) -> Expr {
    Expr::apply("CoshIntegral", [argument.clone()]).with_domain_condition(
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument]),
    )
}

/// Constructs the principal real ProductLog branch, whose domain is x >= -1/e.
///
/// Exact zero and the branch point reduce to W(0) = 0 and W(-1/e) = -1.
/// Other exact rational arguments are accepted when a certified rational
/// enclosure for e decides their real-domain relation. Symbolic real
/// arguments retain the domain predicate. Explicit complex or approximate
/// arguments fail closed; complex branch-cut semantics are not implemented.
pub fn product_log(argument: Expr) -> Result<Expr, ProductLogError> {
    if super::any_value_node(&argument, super::is_inexact_node)? {
        return Err(ProductLogError::InexactInput);
    }
    if super::contains_explicit_complex_value(&argument)? {
        return Err(ProductLogError::ComplexInput);
    }

    if is_negative_inverse_e(&argument) {
        return Ok(with_argument_conditions(Expr::integer(-1), &argument));
    }
    if argument
        .as_rational()
        .is_some_and(|value| value == &BigRational::from_integer(0.into()))
    {
        return Ok(with_argument_conditions(Expr::integer(0), &argument));
    }

    let mut value = Expr::apply("ProductLog", [argument.clone()]);
    if let Some(exact_argument) = argument.as_rational() {
        require_exact_rational_real_domain(exact_argument)?;
    } else {
        value = value.with_domain_condition(DomainCondition::predicate(
            REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
            [argument.clone()],
        ));
    }
    Ok(with_argument_conditions(value, &argument))
}

fn require_exact_rational_real_domain(argument: &BigRational) -> Result<(), ProductLogError> {
    if argument >= &BigRational::from_integer(0.into()) {
        return Ok(());
    }

    // For x < 0, x >= -1/e is equivalent to -1/x >= e. Decide the latter
    // with a certified rational interval for e instead of guessing near the
    // branch point.
    let reciprocal = BigRational::from_integer(BigInt::from(-1)) / argument;
    // S_n = sum_{k=0}^n 1/k! is strictly below e. The tail is bounded by
    // (n+2)/((n+1)^2 n!). A rational cannot equal e, so refinement terminates.
    let mut factorial = BigInt::from(1);
    let mut numerator = BigInt::from(1);
    let mut next = BigInt::from(1);
    loop {
        crate::check_cancelled()?;
        let gap = reciprocal.numer() * &factorial - reciprocal.denom() * &numerator;
        if gap <= BigInt::from(0) {
            return Err(ProductLogError::OutsideRealDomain);
        }
        if gap * &next * &next >= reciprocal.denom() * (&next + 1u8) {
            return Ok(());
        }
        factorial *= &next;
        numerator = numerator * &next + 1;
        next += 1;
    }
}

fn is_negative_inverse_e(argument: &Expr) -> bool {
    let inverse_e = Expr::pow(Expr::exact_constant(ExactConstant::EulerNumber), -1)
        .expect("Euler's number is nonzero");
    let reciprocal_form = Expr::mul([Expr::integer(-1), inverse_e]);
    let exponential_form = Expr::mul([Expr::integer(-1), Expr::apply("exp", [Expr::integer(-1)])]);
    argument == &reciprocal_form || argument == &exponential_form
}

fn with_argument_conditions(value: Expr, argument: &Expr) -> Expr {
    value.with_conditions(argument.domain_conditions().iter().cloned())
}

#[cfg(test)]
mod tests {
    use crate::{DomainCondition, ExactConstant, Expr};

    use super::{
        ProductLogError, REAL_PRODUCT_LOG_DOMAIN_PREDICATE, cos_integral, cosh_integral, erfc,
        erfi, exp_integral_ei, fresnel_c, fresnel_s, product_log, sin_integral, sinh_integral,
    };

    #[test]
    fn constructors_preserve_names_and_only_restrict_required_domains() {
        let x = Expr::symbol("x");
        for value in [
            erfi(x.clone()),
            erfc(x.clone()),
            fresnel_s(x.clone()),
            fresnel_c(x.clone()),
            sin_integral(x.clone()),
            sinh_integral(x.clone()),
        ] {
            assert!(value.domain_conditions().is_empty());
        }
        assert!(
            exp_integral_ei(x.clone())
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x.clone()))
        );
        let positive = DomainCondition::predicate(
            crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE,
            [x.clone()],
        );
        assert!(
            cos_integral(x.clone())
                .domain_conditions()
                .contains(&positive)
        );
        assert!(
            cosh_integral(x.clone())
                .domain_conditions()
                .contains(&positive)
        );
        assert!(
            product_log(x.clone())
                .expect("symbolic principal real ProductLog")
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
                    [x.clone()]
                ))
        );
    }

    #[test]
    fn product_log_exact_values_and_real_branch_fail_closed() {
        let negative_inverse_e = Expr::mul([
            Expr::integer(-1),
            Expr::pow(Expr::exact_constant(ExactConstant::EulerNumber), -1)
                .expect("Euler number is nonzero"),
        ]);
        let branch_conditions = negative_inverse_e.domain_conditions().to_vec();
        assert_eq!(product_log(Expr::integer(0)).unwrap(), Expr::integer(0));
        assert_eq!(
            product_log(negative_inverse_e).unwrap(),
            Expr::integer(-1).with_conditions(branch_conditions)
        );

        let at_one = product_log(Expr::integer(1)).unwrap();
        assert_eq!(at_one, Expr::apply("ProductLog", [Expr::integer(1)]));

        assert_eq!(
            product_log(Expr::rational(-1, 2).unwrap()),
            Err(ProductLogError::OutsideRealDomain)
        );
        let near_branch_point = Expr::rational(-9, 25).unwrap();
        assert_eq!(
            product_log(near_branch_point.clone()).unwrap(),
            Expr::apply("ProductLog", [near_branch_point])
        );
        assert_eq!(
            product_log(Expr::rational(-2, 5).unwrap()),
            Err(ProductLogError::OutsideRealDomain)
        );
        assert_eq!(
            product_log(Expr::exact_constant(ExactConstant::ImaginaryUnit)),
            Err(ProductLogError::ComplexInput)
        );
        assert_eq!(
            product_log(Expr::apply("N", [Expr::integer(1)])),
            Err(ProductLogError::InexactInput)
        );
    }

    #[test]
    fn product_log_refines_enclosure_past_sixty_four_terms() {
        let mut numerator = num_bigint::BigInt::from(1);
        let mut factorial = num_bigint::BigInt::from(1);
        for k in 1..=70 {
            numerator = numerator * k + 1;
            factorial *= k;
        }
        let outside = Expr::rational(-&factorial, numerator.clone()).unwrap();
        let inside = Expr::rational(-factorial, numerator + 1).unwrap();
        assert_eq!(
            product_log(outside),
            Err(ProductLogError::OutsideRealDomain)
        );
        assert!(product_log(inside).is_ok());
    }
}
