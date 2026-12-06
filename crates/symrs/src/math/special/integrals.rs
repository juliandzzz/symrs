//! Exact constructors for real special-integral functions.
//!
//! These constructors retain function heads symbolically and record only the
//! real-domain requirements needed by the corresponding definitions.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, ExactConstant, Expr, ExprView};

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
    /// An exact rational argument is too close to -1/e to decide exactly here.
    #[error("ProductLog argument's relation to -1/e is not established exactly")]
    UndeterminedRealDomain,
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
    if contains_inexact_expression(&argument) {
        return Err(ProductLogError::InexactInput);
    }
    if contains_explicit_complex_value(&argument) {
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
    match compare_with_euler_number(&reciprocal) {
        Some(Ordering::Greater) => Ok(()),
        Some(Ordering::Less) => Err(ProductLogError::OutsideRealDomain),
        Some(Ordering::Equal) | None => Err(ProductLogError::UndeterminedRealDomain),
    }
}

/// Number of partial-sum terms used to certify e against a rational.
const MAX_EULER_ENCLOSURE_TERMS: u32 = 64;

/// Compares a positive rational with e using rigorous partial-sum bounds.
///
/// S_n = sum_(k<=n) 1/k! is a strict lower bound. The remaining tail is
/// bounded by 1/(n+1)! * sum_(j>=0) (n+2)^(-j) = (n+2)/((n+1)(n+1)!).
/// Returning None keeps the caller fail-closed when the enclosure is still
/// too wide to decide the comparison.
fn compare_with_euler_number(value: &BigRational) -> Option<Ordering> {
    let mut factorial = BigInt::from(1);
    let mut partial = BigRational::from_integer(BigInt::from(1));
    for n in 0..=MAX_EULER_ENCLOSURE_TERMS {
        if n > 0 {
            factorial *= BigInt::from(n);
            partial += BigRational::new(BigInt::from(1), factorial.clone());
        }
        let tail = BigRational::new(
            BigInt::from(n + 2),
            BigInt::from(n + 1) * &factorial * BigInt::from(n + 1),
        );
        if value <= &partial {
            return Some(Ordering::Less);
        }
        if value >= &(&partial + tail) {
            return Some(Ordering::Greater);
        }
    }
    None
}

fn is_negative_inverse_e(argument: &Expr) -> bool {
    let inverse_e = Expr::pow(Expr::exact_constant(ExactConstant::EulerNumber), -1)
        .expect("Euler's number is nonzero");
    let reciprocal_form = Expr::mul([Expr::integer(-1), inverse_e]);
    let exponential_form = Expr::mul([Expr::integer(-1), Expr::apply("exp", [Expr::integer(-1)])]);
    argument == &reciprocal_form || argument == &exponential_form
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
        assert_eq!(at_one.to_string(), "ProductLog(1)");
        assert!(at_one.domain_conditions().is_empty());

        assert_eq!(
            product_log(Expr::rational(-1, 2).unwrap()),
            Err(ProductLogError::OutsideRealDomain)
        );
        let near_branch_point = product_log(Expr::rational(-9, 25).unwrap()).unwrap();
        assert_eq!(near_branch_point.to_string(), "ProductLog(-9/25)");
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
}
