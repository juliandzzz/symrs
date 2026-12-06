//! Chebyshev expansion and degree reduction on the canonical interval `[-1, 1]`.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::UniPolynomial;
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionError, HighPrecisionReal, MAX_BINARY_PRECISION_BITS,
};
use thiserror::Error;

/// An exact expansion `sum_k coefficients[k] T_k(x)` in the first-kind basis.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChebyshevSeries {
    coefficients: Vec<BigRational>,
}

impl ChebyshevSeries {
    /// Converts an exact monomial polynomial without sampling or rounding.
    pub fn from_polynomial(polynomial: &UniPolynomial) -> Self {
        let half = BigRational::new(1.into(), 2.into());
        let mut coefficients: Vec<BigRational> = Vec::new();
        for constant in polynomial.coefficients().iter().rev() {
            let mut next = vec![BigRational::zero(); coefficients.len() + 1];
            for (degree, coefficient) in coefficients.into_iter().enumerate() {
                if degree == 0 {
                    next[1] += coefficient;
                } else {
                    let contribution = coefficient * &half;
                    next[degree - 1] += &contribution;
                    next[degree + 1] += contribution;
                }
            }
            next[0] += constant;
            coefficients = next;
        }
        Self { coefficients }
    }

    /// Coefficients in increasing order, with the full constant coefficient first.
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Reconstructs the exact monomial polynomial via Clenshaw recurrence.
    pub fn to_polynomial(&self) -> UniPolynomial {
        let Some((constant, nonconstant)) = self.coefficients.split_first() else {
            return UniPolynomial::zero();
        };
        let x = UniPolynomial::monomial(1, BigRational::from_integer(1.into()));
        let twice_x = UniPolynomial::monomial(1, BigRational::from_integer(2.into()));
        let mut next = UniPolynomial::zero();
        let mut after_next = UniPolynomial::zero();
        for coefficient in nonconstant.iter().rev() {
            let current =
                &twice_x * &next - after_next + UniPolynomial::constant(coefficient.clone());
            after_next = next;
            next = current;
        }
        x * next - after_next + UniPolynomial::constant(constant.clone())
    }

    /// Drops terms above `degree` and returns a rigorous uniform error bound.
    ///
    /// Since `|T_k(x)| <= 1` on `[-1, 1]`, the sum of omitted coefficient
    /// magnitudes bounds the error, and is exact when just one term is dropped.
    pub fn economize(&self, degree: usize) -> (Self, BigRational) {
        let count = self.coefficients.len().min(degree.saturating_add(1));
        let (retained, omitted) = self.coefficients.split_at(count);
        (
            Self {
                coefficients: retained.to_vec(),
            },
            omitted.iter().map(Signed::abs).sum(),
        )
    }
}

/// Errors in constructing the high-precision Chebyshev interpolant.
#[derive(Debug, Error)]
pub enum ChebyshevInterpolationError {
    #[error("Chebyshev interpolation requires between 1 and 1024 nodes")]
    NodeCount,
    #[error(transparent)]
    Arithmetic(#[from] HighPrecisionError),
}

/// Computes the degree-`nodes - 1` interpolant at the first-kind Chebyshev roots.
///
/// This is a discrete cosine expansion, not a continuous projection. Each
/// callback value must have the precision of its argument; guard bits are used
/// when available, and returned coefficients have the requested precision.
pub fn chebyshev_interpolant(
    nodes: usize,
    precision: BinaryPrecision,
    mut evaluate: impl FnMut(&HighPrecisionReal) -> Result<HighPrecisionReal, HighPrecisionError>,
) -> Result<Vec<HighPrecisionReal>, ChebyshevInterpolationError> {
    if !(1..=1024).contains(&nodes) {
        return Err(ChebyshevInterpolationError::NodeCount);
    }
    let work = BinaryPrecision::new((precision.bits() + 32).min(MAX_BINARY_PRECISION_BITS))?;
    let pi = HighPrecisionReal::pi(work)?;
    let two = HighPrecisionReal::from_integer(&2.into(), work)?;
    let mut coefficients = vec![HighPrecisionReal::zero(work); nodes];
    for j in 0..nodes {
        let fraction = BigRational::new(BigInt::from(2 * j + 1), BigInt::from(2 * nodes));
        let x = pi
            .checked_mul(&HighPrecisionReal::from_rational(&fraction, work)?)?
            .cos()?;
        let value = evaluate(&x)?;
        let twice_x = two.checked_mul(&x)?;
        let mut previous = HighPrecisionReal::one(work);
        let mut current = x;
        coefficients[0] = coefficients[0].checked_add(&value)?;
        for coefficient in coefficients.iter_mut().skip(1) {
            *coefficient = coefficient.checked_add(&value.checked_mul(&current)?)?;
            let next = twice_x.checked_mul(&current)?.checked_sub(&previous)?;
            previous = current;
            current = next;
        }
    }
    let count = HighPrecisionReal::from_integer(&BigInt::from(nodes), work)?;
    coefficients
        .into_iter()
        .enumerate()
        .map(|(degree, coefficient)| {
            let scaled = if degree == 0 {
                coefficient
            } else {
                coefficient.checked_mul(&two)?
            };
            Ok(scaled.checked_div(&count)?.with_precision(precision)?)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x_to_the_fourth_economizes_exactly() {
        let polynomial = UniPolynomial::monomial(4, BigRational::from_integer(1.into()));
        let expansion = ChebyshevSeries::from_polynomial(&polynomial);
        assert_eq!(expansion.to_polynomial(), polynomial);
        let (reduced, bound) = expansion.economize(2);
        assert_eq!(
            reduced.to_polynomial(),
            UniPolynomial::from_coefficients([
                BigRational::new((-1).into(), 8.into()),
                BigRational::zero(),
                BigRational::from_integer(1.into()),
            ])
        );
        assert_eq!(bound, BigRational::new(1.into(), 8.into()));
        let one = BigRational::from_integer(1.into());
        assert_eq!((polynomial - reduced.to_polynomial()).evaluate(&one), bound);
    }

    #[test]
    fn chebyshev_interpolant_recovers_cubic_at_128_bits() {
        let precision = BinaryPrecision::new(128).unwrap();
        let coefficients =
            chebyshev_interpolant(5, precision, |x| x.checked_mul(x)?.checked_mul(x)).unwrap();
        let expected = [0, 3, 0, 1, 0];
        let tolerance = BigRational::new(1.into(), BigInt::from(1) << 110u32);
        for (coefficient, numerator) in coefficients.iter().zip(expected) {
            let exact = BigRational::new(numerator.into(), 4.into());
            assert!((coefficient.to_rational() - exact).abs() < tolerance);
        }
    }
}
