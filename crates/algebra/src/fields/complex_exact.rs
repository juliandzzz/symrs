//! Exact arithmetic in the Gaussian-rational field \(\mathbb{Q}(i)\).
//!
//! This module deliberately stops at algebraic operations and elementary
//! semantic facts. It does not define complex logarithms, roots, or noninteger
//! powers, whose principal branches require additional proof obligations.

use std::ops::{Add, Mul, Neg, Sub};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

/// An exact Gaussian rational `a + b*i`, with `a,b` in `Q` and `i^2 = -1`.
///
/// Each component is stored as a reduced BigRational. The representation is
/// therefore canonical componentwise, and operations are exact.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct GaussianRational {
    real: BigRational,
    imaginary: BigRational,
}

/// Errors from exact Gaussian-rational operations.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum GaussianRationalError {
    /// A rational component was constructed with a zero denominator.
    #[error("Gaussian-rational components must have nonzero denominators")]
    InvalidRationalComponent,
    /// Division by the zero Gaussian rational is undefined.
    #[error("division by zero in the Gaussian rationals")]
    DivisionByZero,
}

impl GaussianRational {
    /// Constructs `real + imaginary*i` from exact rational components.
    ///
    /// Components are reduced again, so even unreduced BigRational::new_raw
    /// inputs are stored canonically. A raw component with zero denominator is
    /// rejected.
    ///
    /// # Errors
    /// Returns InvalidRationalComponent if either component has a zero denominator.
    pub fn new(real: BigRational, imaginary: BigRational) -> Result<Self, GaussianRationalError> {
        Ok(Self::from_normalized_parts(
            normalize_component(real)?,
            normalize_component(imaginary)?,
        ))
    }

    fn from_normalized_parts(real: BigRational, imaginary: BigRational) -> Self {
        Self { real, imaginary }
    }

    /// Returns the exact zero value.
    pub fn zero() -> Self {
        Self::from_normalized_parts(BigRational::zero(), BigRational::zero())
    }

    /// Returns the exact multiplicative identity.
    pub fn one() -> Self {
        Self::from_integer(1)
    }

    /// Returns the imaginary unit satisfying `i^2 = -1`.
    pub fn imaginary_unit() -> Self {
        Self::from_normalized_parts(BigRational::zero(), BigRational::one())
    }

    /// Embeds an arbitrary-precision integer in the real subfield `Q`.
    pub fn from_integer(value: impl Into<BigInt>) -> Self {
        Self::from_normalized_parts(BigRational::from_integer(value.into()), BigRational::zero())
    }

    /// Embeds a rational number in the real subfield `Q`.
    ///
    /// # Errors
    /// Returns InvalidRationalComponent if the input has a zero denominator.
    pub fn from_rational(value: BigRational) -> Result<Self, GaussianRationalError> {
        Self::new(value, BigRational::zero())
    }

    /// Returns the real component.
    pub fn real_part(&self) -> &BigRational {
        &self.real
    }

    /// Returns the imaginary component.
    pub fn imaginary_part(&self) -> &BigRational {
        &self.imaginary
    }

    /// Returns the rational value when this Gaussian rational is real.
    pub fn as_rational(&self) -> Option<&BigRational> {
        self.imaginary.is_zero().then_some(&self.real)
    }

    /// Returns whether this value is exactly zero.
    pub fn is_zero(&self) -> bool {
        self.real.is_zero() && self.imaginary.is_zero()
    }

    /// Returns whether this value belongs to the embedded real subfield `Q`.
    pub fn is_real(&self) -> bool {
        self.imaginary.is_zero()
    }

    /// Returns the field norm `a^2 + b^2` in `Q`.
    pub fn norm_squared(&self) -> BigRational {
        &self.real * &self.real + &self.imaginary * &self.imaginary
    }

    /// Returns the complex conjugate `a - b*i`.
    pub fn conjugate(&self) -> Self {
        Self::from_normalized_parts(self.real.clone(), -self.imaginary.clone())
    }

    /// Divides by a nonzero Gaussian rational exactly.
    ///
    /// # Errors
    /// Returns GaussianRationalError::DivisionByZero when denominator is
    /// exactly zero. No approximate or branch-sensitive operation is involved.
    pub fn try_div(&self, denominator: &Self) -> Result<Self, GaussianRationalError> {
        if denominator.is_zero() {
            return Err(GaussianRationalError::DivisionByZero);
        }
        let numerator = self.clone() * denominator.conjugate();
        let norm = denominator.norm_squared();
        Ok(Self::from_normalized_parts(
            numerator.real / norm.clone(),
            numerator.imaginary / norm,
        ))
    }
}

fn normalize_component(value: BigRational) -> Result<BigRational, GaussianRationalError> {
    if value.denom().is_zero() {
        return Err(GaussianRationalError::InvalidRationalComponent);
    }
    Ok(BigRational::new(
        value.numer().clone(),
        value.denom().clone(),
    ))
}

impl Add for GaussianRational {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::from_normalized_parts(self.real + rhs.real, self.imaginary + rhs.imaginary)
    }
}

impl Sub for GaussianRational {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::from_normalized_parts(self.real - rhs.real, self.imaginary - rhs.imaginary)
    }
}

impl Mul for GaussianRational {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        let real =
            self.real.clone() * rhs.real.clone() - self.imaginary.clone() * rhs.imaginary.clone();
        let imaginary = self.real * rhs.imaginary + self.imaginary * rhs.real;
        Self::from_normalized_parts(real, imaginary)
    }
}

impl Neg for GaussianRational {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::from_normalized_parts(-self.real, -self.imaginary)
    }
}

/// A small evidence-bearing view of a complex-valued semantic result.
///
/// `Exact` carries a value in `Q(i)`; `Unknown` stands for a complex value for
/// which this slice has no exact representation or proof facts. Unknown facts
/// stay unknown rather than being treated as false or as branch assumptions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ComplexSemantic {
    /// An exact Gaussian-rational value.
    Exact(GaussianRational),
    /// A complex value whose exact value and relevant facts are not known here.
    Unknown,
}

/// Errors from operations on partially known complex semantic values.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum ComplexSemanticError {
    /// The exact denominator is zero.
    #[error("division by zero in the complex semantic value")]
    DivisionByZero,
    /// The denominator is unknown, so its nonzero condition is unproved.
    #[error("complex denominator is not proven nonzero")]
    DenominatorNotProvenNonzero,
}

impl ComplexSemantic {
    /// Wraps an exact Gaussian-rational value.
    pub fn exact(value: GaussianRational) -> Self {
        Self::Exact(value)
    }

    /// Returns the exact Gaussian-rational value, if known.
    pub fn as_exact(&self) -> Option<&GaussianRational> {
        match self {
            Self::Exact(value) => Some(value),
            Self::Unknown => None,
        }
    }

    /// Returns a proven zero fact, or None when the value is unknown.
    pub fn is_zero(&self) -> Option<bool> {
        self.as_exact().map(GaussianRational::is_zero)
    }

    /// Returns a proven nonzero fact, or None when the value is unknown.
    pub fn is_nonzero(&self) -> Option<bool> {
        self.is_zero().map(|is_zero| !is_zero)
    }

    /// Returns a proven realness fact, or None when the value is unknown.
    pub fn is_real(&self) -> Option<bool> {
        self.as_exact().map(GaussianRational::is_real)
    }

    /// Conjugates an exact value; unknown values remain unknown.
    pub fn conjugate(&self) -> Self {
        match self {
            Self::Exact(value) => Self::Exact(value.conjugate()),
            Self::Unknown => Self::Unknown,
        }
    }

    /// Adds exact values, returning Unknown if either operand is unknown.
    pub fn add(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Exact(lhs), Self::Exact(rhs)) => Self::Exact(lhs.clone() + rhs.clone()),
            _ => Self::Unknown,
        }
    }

    /// Multiplies exact values, returning Unknown if either operand is unknown.
    pub fn multiply(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Exact(lhs), Self::Exact(rhs)) => Self::Exact(lhs.clone() * rhs.clone()),
            _ => Self::Unknown,
        }
    }

    /// Divides when the denominator's nonzero condition is established.
    ///
    /// An unknown numerator divided by a known nonzero value stays unknown. An
    /// unknown denominator is rejected rather than silently assuming nonzero.
    pub fn try_div(&self, denominator: &Self) -> Result<Self, ComplexSemanticError> {
        let Self::Exact(denominator) = denominator else {
            return Err(ComplexSemanticError::DenominatorNotProvenNonzero);
        };
        if denominator.is_zero() {
            return Err(ComplexSemanticError::DivisionByZero);
        }
        match self {
            Self::Exact(numerator) => numerator
                .try_div(denominator)
                .map(Self::Exact)
                .map_err(|_| ComplexSemanticError::DivisionByZero),
            Self::Unknown => Ok(Self::Unknown),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn gaussian(real: (i64, i64), imaginary: (i64, i64)) -> GaussianRational {
        GaussianRational::new(rational(real.0, real.1), rational(imaginary.0, imaginary.1))
            .expect("valid rational components")
    }

    #[test]
    fn gaussian_rationals_obey_exact_field_arithmetic() {
        let a = gaussian((1, 2), (2, 3));
        let b = gaussian((3, 5), (-1, 4));
        let c = gaussian((-2, 7), (3, 8));
        assert_eq!(a.clone() + b.clone(), gaussian((11, 10), (5, 12)));
        assert_eq!(a.clone() - b.clone(), gaussian((-1, 10), (11, 12)));
        assert_eq!(a.clone() * b.clone(), gaussian((7, 15), (11, 40)));
        assert_eq!(a.clone() + b.clone(), b.clone() + a.clone());
        assert_eq!(a.clone() * b.clone(), b.clone() * a.clone());
        assert_eq!(
            a.clone() * (b.clone() + c.clone()),
            a.clone() * b.clone() + a.clone() * c
        );
        assert_eq!(a.clone() + -a.clone(), GaussianRational::zero());
        assert_eq!(a.clone() * GaussianRational::one(), a);

        let x = gaussian((1, 1), (2, 1));
        let y = gaussian((3, 1), (-1, 1));
        assert_eq!(
            x.clone().try_div(&y).expect("nonzero denominator"),
            gaussian((1, 10), (7, 10))
        );
        assert_eq!(
            x.clone().try_div(&x).expect("nonzero self-divisor"),
            GaussianRational::one()
        );
    }

    #[test]
    fn conjugation_is_an_involution_and_norm_is_real() {
        let value = gaussian((1, 2), (2, 3));
        assert_eq!(value.conjugate().conjugate(), value);
        assert_eq!(
            value.clone() * value.conjugate(),
            GaussianRational::from_rational(rational(25, 36)).expect("valid rational")
        );
        assert_eq!(value.norm_squared(), rational(25, 36));
        assert_eq!(
            GaussianRational::imaginary_unit().conjugate(),
            -GaussianRational::imaginary_unit()
        );
    }

    #[test]
    fn rational_embedding_is_the_real_subfield_embedding() {
        let value = rational(17, 29);
        let embedded = GaussianRational::from_rational(value.clone()).expect("valid rational");
        assert_eq!(embedded.real_part(), &value);
        assert!(embedded.imaginary_part().is_zero());
        assert_eq!(embedded.as_rational(), Some(&value));
        assert!(embedded.is_real());
        assert_eq!(
            embedded * GaussianRational::imaginary_unit(),
            GaussianRational::new(BigRational::zero(), value).expect("valid components")
        );
    }

    #[test]
    fn constructor_canonicalizes_raw_rationals_and_rejects_zero_denominators() {
        let unreduced = BigRational::new_raw(2.into(), 4.into());
        let canonical = GaussianRational::new(unreduced, BigRational::zero())
            .expect("nonzero component denominator");
        assert_eq!(canonical.real_part(), &rational(1, 2));

        let invalid = BigRational::new_raw(1.into(), 0.into());
        assert_eq!(
            GaussianRational::new(invalid, BigRational::zero()),
            Err(GaussianRationalError::InvalidRationalComponent)
        );
    }

    #[test]
    fn exact_division_rejects_zero_and_semantic_division_requires_nonzero_proof() {
        let value = GaussianRational::one();
        assert_eq!(
            value.try_div(&GaussianRational::zero()),
            Err(GaussianRationalError::DivisionByZero)
        );
        assert_eq!(
            ComplexSemantic::exact(value.clone())
                .try_div(&ComplexSemantic::exact(GaussianRational::zero())),
            Err(ComplexSemanticError::DivisionByZero)
        );
        assert_eq!(
            ComplexSemantic::exact(value).try_div(&ComplexSemantic::Unknown),
            Err(ComplexSemanticError::DenominatorNotProvenNonzero)
        );
    }

    #[test]
    fn unknown_complex_values_do_not_prove_branch_sensitive_facts() {
        let unknown = ComplexSemantic::Unknown;
        assert_eq!(unknown.is_zero(), None);
        assert_eq!(unknown.is_nonzero(), None);
        assert_eq!(unknown.is_real(), None);
        assert_eq!(unknown.conjugate(), ComplexSemantic::Unknown);
        assert_eq!(
            unknown.try_div(&ComplexSemantic::Unknown),
            Err(ComplexSemanticError::DenominatorNotProvenNonzero)
        );
    }
}
