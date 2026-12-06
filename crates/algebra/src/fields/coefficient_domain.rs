//! Exact coefficient-field interfaces for the supported scalar domains.
//!
//! This module abstracts only the field operations needed by exact algebra;
//! polynomial, rational-function, and expression representations remain
//! specialized in their existing modules.

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::rational_function::{RationalFunction, RationalFunctionError};

/// An exact commutative field used as a coefficient domain.
///
/// Implementations must satisfy the usual field laws for the values they
/// produce. Equality on Element must be mathematical equality, and every
/// operation must preserve exact values. Division returns an error for a zero
/// divisor and may return other implementation-specific arithmetic errors.
///
/// This interface deliberately does not make polynomials, expression DAGs,
/// matrices, or arbitrary coefficient towers generic.
pub trait CoefficientDomain {
    /// Exact value type carried by the domain.
    type Element: Clone + Eq;

    /// Errors from operations in this coefficient domain.
    type Error;

    /// Additive identity.
    fn zero() -> Self::Element;

    /// Multiplicative identity.
    fn one() -> Self::Element;

    /// Whether a value is the additive identity.
    fn is_zero(value: &Self::Element) -> bool;

    /// Adds two values exactly.
    fn add(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error>;

    /// Subtracts two values exactly.
    fn sub(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error>;

    /// Multiplies two values exactly.
    fn mul(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error>;

    /// Divides exactly; the right operand must be nonzero.
    fn div(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error>;
}

/// The rational field Q, represented by arbitrary-precision fractions.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RationalField;

/// The rational-function field Q(X) over named, algebraically independent symbols.
///
/// Every value has finite support in X. Each RationalFunction is interpreted
/// algebraically with canonical cancellation. This is not a carrier for the
/// source-domain holes of an Expr; guarded expression rewriting remains a
/// separate operation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RationalFunctionField;

/// Failure when dividing in Q.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum RationalFieldError {
    /// The divisor was exactly zero.
    #[error("division by zero in the rational field Q")]
    DivisionByZero,
}

impl CoefficientDomain for RationalField {
    type Element = BigRational;
    type Error = RationalFieldError;

    fn zero() -> Self::Element {
        BigRational::zero()
    }

    fn one() -> Self::Element {
        BigRational::one()
    }

    fn is_zero(value: &Self::Element) -> bool {
        value.is_zero()
    }

    fn add(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error> {
        Ok(left + right)
    }

    fn sub(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error> {
        Ok(left - right)
    }

    fn mul(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error> {
        Ok(left * right)
    }

    fn div(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error> {
        if right.is_zero() {
            return Err(RationalFieldError::DivisionByZero);
        }
        Ok(left / right)
    }
}

impl CoefficientDomain for RationalFunctionField {
    type Element = RationalFunction;
    type Error = RationalFunctionError;

    fn zero() -> Self::Element {
        RationalFunction::zero()
    }

    fn one() -> Self::Element {
        RationalFunction::one()
    }

    fn is_zero(value: &Self::Element) -> bool {
        value.is_zero()
    }

    fn add(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error> {
        RationalFunction::add(left, right)
    }

    fn sub(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error> {
        RationalFunction::sub(left, right)
    }

    fn mul(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error> {
        RationalFunction::mul(left, right)
    }

    fn div(left: &Self::Element, right: &Self::Element) -> Result<Self::Element, Self::Error> {
        RationalFunction::div(left, right)
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::{CoefficientDomain, RationalField, RationalFieldError, RationalFunctionField};
    use crate::{RationalFunction, RationalFunctionMatrix, Symbol};

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn assert_field_laws<D>(a: D::Element, b: D::Element, c: D::Element)
    where
        D: CoefficientDomain,
        D::Element: Debug,
        D::Error: Debug,
    {
        let zero = D::zero();
        let one = D::one();
        assert!(D::is_zero(&zero));
        assert!(!D::is_zero(&one));

        assert_eq!(D::add(&a, &zero).expect("additive identity"), a);
        assert_eq!(D::add(&zero, &a).expect("additive identity"), a);
        assert_eq!(D::mul(&a, &one).expect("multiplicative identity"), a);
        assert_eq!(D::mul(&one, &a).expect("multiplicative identity"), a);
        assert_eq!(D::mul(&a, &zero).expect("multiplication by zero"), zero);
        assert_eq!(D::mul(&zero, &a).expect("multiplication by zero"), zero);
        assert_eq!(D::sub(&a, &a).expect("self subtraction"), zero);
        assert_eq!(
            D::add(&a, &D::sub(&zero, &a).expect("additive inverse"))
                .expect("additive inverse law"),
            zero
        );

        assert_eq!(
            D::add(&a, &b).expect("addition"),
            D::add(&b, &a).expect("commutative addition")
        );
        assert_eq!(
            D::mul(&a, &b).expect("multiplication"),
            D::mul(&b, &a).expect("commutative multiplication")
        );
        assert_eq!(
            D::add(&D::add(&a, &b).expect("addition"), &c).expect("addition"),
            D::add(&a, &D::add(&b, &c).expect("addition")).expect("addition")
        );
        assert_eq!(
            D::mul(&D::mul(&a, &b).expect("multiplication"), &c).expect("multiplication"),
            D::mul(&a, &D::mul(&b, &c).expect("multiplication")).expect("multiplication")
        );
        assert_eq!(
            D::mul(&a, &D::add(&b, &c).expect("addition")).expect("multiplication"),
            D::add(
                &D::mul(&a, &b).expect("multiplication"),
                &D::mul(&a, &c).expect("multiplication")
            )
            .expect("addition")
        );

        let inverse = D::div(&one, &a).expect("nonzero field element");
        assert_eq!(D::mul(&a, &inverse).expect("multiplicative inverse"), one);
        assert!(D::div(&a, &zero).is_err());
    }

    #[test]
    fn rational_field_satisfies_exact_field_laws() {
        assert_field_laws::<RationalField>(rational(2, 3), rational(-5, 7), rational(11, 13));
        assert_eq!(
            RationalField::div(&RationalField::one(), &RationalField::zero()),
            Err(RationalFieldError::DivisionByZero)
        );
    }

    #[test]
    fn rational_function_field_satisfies_exact_field_laws() {
        let x = RationalFunction::variable(Symbol::new("x"));
        let y = RationalFunction::variable(Symbol::new("y"));
        let one = RationalFunctionField::one();
        let a = RationalFunctionField::add(&x, &one).expect("x + 1");
        let b = RationalFunctionField::add(&x, &y).expect("x + y");
        let c = RationalFunctionField::add(&y, &one).expect("y + 1");
        assert_field_laws::<RationalFunctionField>(a, b, c);
    }

    #[test]
    fn field_operations_match_existing_polynomial_and_matrix_answers() {
        use crate::univariate::UniPolynomial;

        let q_numerator =
            UniPolynomial::from_coefficients([rational(-1, 1), rational(0, 1), rational(1, 1)]);
        let q_divisor = UniPolynomial::from_coefficients([rational(-1, 1), rational(1, 1)]);
        let (q_quotient, q_remainder) = q_numerator.div_rem(&q_divisor).expect("nonzero divisor");
        let expected_q_quotient =
            UniPolynomial::from_coefficients([RationalField::one(), RationalField::one()]);
        assert_eq!(q_quotient, expected_q_quotient);
        assert_eq!(q_remainder, UniPolynomial::zero());

        let q_matrix = RationalFunctionMatrix::from_rows(vec![
            vec![
                RationalFunction::from_rational(rational(1, 3)),
                RationalFunction::from_rational(rational(1, 1)),
            ],
            vec![
                RationalFunction::from_rational(rational(1, 1)),
                RationalFunction::from_rational(rational(2, 1)),
            ],
        ])
        .expect("rectangular Q matrix");
        let q_expected = RationalField::sub(
            &RationalField::div(&rational(2, 1), &rational(3, 1)).expect("rational quotient"),
            &RationalField::one(),
        )
        .expect("rational difference");
        assert_eq!(
            q_matrix
                .determinant()
                .expect("determinant over Q")
                .as_rational(),
            Some(q_expected)
        );

        let x = RationalFunction::variable(Symbol::new("x"));
        let reciprocal_x = RationalFunctionField::div(&RationalFunctionField::one(), &x)
            .expect("nonzero variable");
        let symbolic_matrix = RationalFunctionMatrix::from_rows(vec![
            vec![reciprocal_x, RationalFunctionField::one()],
            vec![
                RationalFunctionField::one(),
                RationalFunction::from_rational(rational(2, 1)),
            ],
        ])
        .expect("rectangular Q(x) matrix");
        let symbolic_expected = RationalFunctionField::sub(
            &RationalFunctionField::div(&RationalFunction::from_rational(rational(2, 1)), &x)
                .expect("rational-function quotient"),
            &RationalFunctionField::one(),
        )
        .expect("rational-function difference");
        assert_eq!(
            symbolic_matrix
                .determinant()
                .expect("determinant over Q(x)"),
            symbolic_expected
        );
    }
}
