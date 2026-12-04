use std::{collections::BTreeMap, fmt};

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::polynomial::Monomial;
use crate::{ExprError, Polynomial, PolynomialError, Symbol};

mod arithmetic;
mod conversion;
mod gcd;
mod polynomial_ops;

#[cfg(test)]
use conversion::*;
#[cfg(test)]
use polynomial_ops::*;

use gcd::polynomial_gcd;
use polynomial_ops::{
    canonical_support, constant_polynomial, leading_term, polynomial_is_one, scale_polynomial,
};
pub(crate) use polynomial_ops::{exact_quotient, multiply_polynomials, subtract_polynomials};

/// An exact rational function over Q in finitely many named variables.
///
/// Values are stored as a reduced pair of sparse Polynomial values. The
/// denominator is nonzero and monic, and zero is always represented as 0/1.
/// Variable names are ordered lexicographically; the leading term used for
/// monic normalization is the greatest exponent vector in pure lexicographic
/// order under that variable order.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct RationalFunction {
    numerator: Polynomial,
    denominator: Polynomial,
}

/// Errors from exact rational-function operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum RationalFunctionError {
    /// A rational function cannot have the zero polynomial as denominator.
    #[error("rational-function denominator is the zero polynomial")]
    ZeroDenominator,
    /// The normalized function has a pole at the supplied evaluation point.
    #[error("rational function is undefined at the supplied point")]
    UndefinedAtPoint,
    /// Evaluation did not receive a value for a required symbol.
    #[error("no value supplied for symbol {0}")]
    MissingValue(String),
    /// An expression node is outside the rational-function fragment.
    #[error("unsupported rational-function expression: {0}")]
    UnsupportedExpression(String),
    /// The rational function does not have a polynomial value.
    #[error("rational function is not a polynomial")]
    NotPolynomial,
    /// An exponent exceeds the existing sparse polynomial exponent range.
    #[error("rational-function monomial exponent overflow")]
    ExponentOverflow,
    /// An internal exact-division invariant failed during GCD normalization.
    #[error("internal polynomial GCD invariant failed: {0}")]
    GcdInvariant(&'static str),
    /// An expression constructor rejected a strict-domain result.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Existing polynomial arithmetic rejected an operation.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
}

impl RationalFunction {
    /// Constructs and canonically normalizes numerator / denominator.
    ///
    /// Common multivariate polynomial factors are canceled. The remaining
    /// denominator is scaled to monic form. This is algebraic normalization:
    /// it does not retain pointwise holes that were removable in the source.
    ///
    /// # Errors
    /// Returns ZeroDenominator when denominator is the zero polynomial.
    pub fn new(
        numerator: Polynomial,
        denominator: Polynomial,
    ) -> Result<Self, RationalFunctionError> {
        let numerator = canonical_support(numerator);
        let denominator = canonical_support(denominator);
        if denominator.is_zero() {
            return Err(RationalFunctionError::ZeroDenominator);
        }
        if numerator.is_zero() {
            return Ok(Self::zero());
        }

        let common = polynomial_gcd(&numerator, &denominator)?;
        let mut numerator = exact_quotient(&numerator, &common)?;
        let mut denominator = exact_quotient(&denominator, &common)?;
        let (_, leading_coefficient) = leading_term(&denominator).ok_or(
            RationalFunctionError::GcdInvariant("normalized denominator has no leading term"),
        )?;
        let scale = BigRational::one() / leading_coefficient;
        numerator = scale_polynomial(&numerator, &scale);
        denominator = scale_polynomial(&denominator, &scale);

        Ok(Self {
            numerator: canonical_support(numerator),
            denominator: canonical_support(denominator),
        })
    }

    /// Returns the canonical zero rational function.
    pub fn zero() -> Self {
        Self {
            numerator: Polynomial::zero(),
            denominator: Polynomial::one(),
        }
    }

    /// Returns the canonical unit rational function.
    pub fn one() -> Self {
        Self {
            numerator: Polynomial::one(),
            denominator: Polynomial::one(),
        }
    }

    /// Constructs a constant rational function.
    pub fn from_rational(value: BigRational) -> Self {
        Self {
            numerator: constant_polynomial(value),
            denominator: Polynomial::one(),
        }
    }

    /// Embeds a polynomial into the rational-function field.
    pub fn from_polynomial(polynomial: Polynomial) -> Self {
        Self {
            numerator: canonical_support(polynomial),
            denominator: Polynomial::one(),
        }
    }

    /// Embeds one named variable into the rational-function field.
    pub fn variable(symbol: Symbol) -> Self {
        let numerator = Polynomial {
            variables: vec![symbol],
            terms: BTreeMap::from([(Monomial(vec![1].into_boxed_slice()), BigRational::one())]),
        };
        Self {
            numerator,
            denominator: Polynomial::one(),
        }
    }

    /// Returns the canonical sparse numerator.
    pub fn numerator(&self) -> &Polynomial {
        &self.numerator
    }

    /// Returns the canonical monic sparse denominator.
    pub fn denominator(&self) -> &Polynomial {
        &self.denominator
    }

    /// Returns true when this is the algebraic zero function.
    pub fn is_zero(&self) -> bool {
        self.numerator.is_zero()
    }

    /// Returns true when this function is exactly the constant one.
    pub fn is_one(&self) -> bool {
        polynomial_is_one(&self.numerator) && polynomial_is_one(&self.denominator)
    }

    /// Returns the constant value when this function is in Q.
    pub fn as_rational(&self) -> Option<BigRational> {
        if !polynomial_is_one(&self.denominator) {
            return None;
        }
        if self.numerator.is_zero() {
            return Some(BigRational::zero());
        }
        if self.numerator.variables.is_empty() {
            return self.numerator.terms.values().next().cloned();
        }
        None
    }

    /// Returns the polynomial if the normalized denominator is one.
    pub fn to_polynomial(&self) -> Result<Polynomial, RationalFunctionError> {
        if polynomial_is_one(&self.denominator) {
            Ok(self.numerator.clone())
        } else {
            Err(RationalFunctionError::NotPolynomial)
        }
    }

    /// Returns the additive inverse.
    pub fn neg(&self) -> Self {
        Self {
            numerator: scale_polynomial(&self.numerator, &-BigRational::one()),
            denominator: self.denominator.clone(),
        }
    }

    /// Estimates owned storage for the two sparse polynomials.
    pub fn estimated_size_bytes(&self) -> usize {
        self.numerator
            .estimated_size_bytes()
            .saturating_add(self.denominator.estimated_size_bytes())
    }
}

impl fmt::Display for RationalFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let numerator = self.numerator.to_expr();
        if polynomial_is_one(&self.denominator) {
            return write!(f, "{numerator}");
        }
        write!(f, "({numerator}) / ({})", self.denominator.to_expr())
    }
}

impl Default for RationalFunction {
    fn default() -> Self {
        Self::zero()
    }
}

impl std::ops::Neg for &RationalFunction {
    type Output = RationalFunction;

    fn neg(self) -> RationalFunction {
        RationalFunction::neg(self)
    }
}

impl std::ops::Neg for RationalFunction {
    type Output = RationalFunction;

    fn neg(self) -> RationalFunction {
        RationalFunction::neg(&self)
    }
}

impl From<Polynomial> for RationalFunction {
    fn from(polynomial: Polynomial) -> Self {
        Self::from_polynomial(polynomial)
    }
}

impl From<BigRational> for RationalFunction {
    fn from(value: BigRational) -> Self {
        Self::from_rational(value)
    }
}

#[cfg(test)]
mod tests;
