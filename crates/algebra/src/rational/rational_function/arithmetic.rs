use crate::Polynomial;
use crate::modular_coprime::certifies_coprime;
use crate::structured_coprime::certifies_coprime_linear_powers;

use super::polynomial_ops::{
    add_polynomials, aligned, canonical_support, multiply_polynomials, polynomial_is_one,
    subtract_polynomials,
};
use super::{RationalFunction, RationalFunctionError};

impl RationalFunction {
    /// Adds two rational functions over Q.
    pub fn add(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        if let Some((numerator, denominator)) = combine_with_coprime_denominators(
            &self.numerator,
            &self.denominator,
            &other.numerator,
            &other.denominator,
            false,
        )? {
            return Ok(Self {
                numerator,
                denominator,
            });
        }
        let left = multiply_polynomials(&self.numerator, &other.denominator)?;
        let right = multiply_polynomials(&other.numerator, &self.denominator)?;
        let numerator = add_polynomials(&left, &right)?;
        let denominator = multiply_polynomials(&self.denominator, &other.denominator)?;
        Self::new(numerator, denominator)
    }

    /// Subtracts other from this rational function.
    pub fn sub(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        if let Some((numerator, denominator)) = combine_with_coprime_denominators(
            &self.numerator,
            &self.denominator,
            &other.numerator,
            &other.denominator,
            true,
        )? {
            return Ok(Self {
                numerator,
                denominator,
            });
        }
        let left = multiply_polynomials(&self.numerator, &other.denominator)?;
        let right = multiply_polynomials(&other.numerator, &self.denominator)?;
        let numerator = subtract_polynomials(&left, &right)?;
        let denominator = multiply_polynomials(&self.denominator, &other.denominator)?;
        Self::new(numerator, denominator)
    }

    /// Multiplies two rational functions over Q.
    pub fn mul(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        Self::new(
            multiply_polynomials(&self.numerator, &other.numerator)?,
            multiply_polynomials(&self.denominator, &other.denominator)?,
        )
    }

    /// Divides this function by other.
    ///
    /// # Errors
    /// Returns ZeroDenominator when other is the zero rational function.
    pub fn div(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        if other.is_zero() {
            return Err(RationalFunctionError::ZeroDenominator);
        }
        Self::new(
            multiply_polynomials(&self.numerator, &other.denominator)?,
            multiply_polynomials(&self.denominator, &other.numerator)?,
        )
    }

    /// Returns the multiplicative inverse.
    ///
    /// # Errors
    /// Returns ZeroDenominator for zero.
    pub fn reciprocal(&self) -> Result<Self, RationalFunctionError> {
        if self.is_zero() {
            return Err(RationalFunctionError::ZeroDenominator);
        }
        Self::new(self.denominator.clone(), self.numerator.clone())
    }

    /// Raises this rational function to a nonnegative integer power.
    pub fn pow(&self, exponent: u32) -> Result<Self, RationalFunctionError> {
        let mut exponent = exponent;
        let mut result = Self::one();
        let mut base = self.clone();
        while exponent > 0 {
            if exponent & 1 == 1 {
                result = result.mul(&base)?;
            }
            exponent >>= 1;
            if exponent > 0 {
                base = base.mul(&base)?;
            }
        }
        Ok(result)
    }
}

/// Combines reduced polynomial fractions whose denominators are certified coprime.
///
/// Returns the unreduced-by-GCD canonical pair, or `None` when the denominators
/// are not certified coprime and the caller must fall back to full normalization.
fn combine_with_coprime_denominators(
    left_numerator: &Polynomial,
    left_denominator: &Polynomial,
    right_numerator: &Polynomial,
    right_denominator: &Polynomial,
    subtract: bool,
) -> Result<Option<(Polynomial, Polynomial)>, RationalFunctionError> {
    let denominators_coprime =
        if polynomial_is_one(left_denominator) || polynomial_is_one(right_denominator) {
            true
        } else {
            let (left_denominator, right_denominator, _) =
                aligned(left_denominator, right_denominator)?;
            certifies_coprime(&left_denominator, &right_denominator)
                || certifies_coprime_linear_powers(&left_denominator, &right_denominator)
        };
    if !denominators_coprime {
        return Ok(None);
    }

    let left_product = multiply_polynomials(left_numerator, right_denominator)?;
    let right_product = multiply_polynomials(right_numerator, left_denominator)?;
    let numerator = if subtract {
        subtract_polynomials(&left_product, &right_product)?
    } else {
        add_polynomials(&left_product, &right_product)?
    };
    if numerator.is_zero() {
        return Ok(Some((Polynomial::zero(), Polynomial::one())));
    }
    let denominator = multiply_polynomials(left_denominator, right_denominator)?;

    // Both inputs are reduced and d1,d2 are coprime. Modulo any irreducible
    // divisor of d1*d2, the numerator reduces to n1*d2 or +/-n2*d1, which is
    // nonzero; hence the output pair is already reduced. Monic d1,d2 make the
    // product denominator monic as well, so it is canonical without another GCD.
    Ok(Some((
        canonical_support(numerator),
        canonical_support(denominator),
    )))
}
