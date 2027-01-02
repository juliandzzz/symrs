//! Exact truncated exponential generating functions.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::{CanonicalField, CanonicalRing};
use symrs_algebra::series::TruncatedPowerSeries;

use super::{CombinatoricsError, canonicalize_coefficients, coefficient_buffer, series_error};

/// Largest degree representable in a dense vector of rational coefficients.
pub const MAX_EGF_DEGREE: usize = super::MAX_COEFFICIENTS - 1;

/// A formal series `Σ a_n x^n/n!` known through a finite order.
///
/// Stores the sequence coefficients `a_n`, not the ordinary coefficients
/// `a_n/n!`. Coefficients above the truncation order are unknown, not zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Egf {
    coefficients: Vec<BigRational>,
}

impl Egf {
    /// Constructs an EGF from `[a_0, ..., a_N]`, normalizing the rationals.
    ///
    /// # Errors
    ///
    /// Rejects empty inputs and zero denominators.
    pub fn from_coefficients(coefficients: Vec<BigRational>) -> Result<Self, CombinatoricsError> {
        Ok(Self {
            coefficients: canonicalize_coefficients(coefficients, 0)?,
        })
    }

    /// Returns all known sequence coefficients in ascending degree.
    #[must_use]
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Returns `a_n`, or `None` above the truncation order.
    #[must_use]
    pub fn coefficient(&self, n: usize) -> Option<&BigRational> {
        self.coefficients.get(n)
    }

    /// Returns the largest known degree.
    #[must_use]
    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }

    /// Multiplies two EGFs using binomial convolution, preserving their common order.
    ///
    /// # Errors
    ///
    /// The truncation orders must match.
    pub fn multiply(&self, other: &Self) -> Result<Self, CombinatoricsError> {
        self.check_same_order(other)?;
        Self::from_taylor(
            self.taylor()?
                .mul(&other.taylor()?, &CanonicalRing)
                .map_err(series_error(self.coefficients.len()))?,
        )
    }

    /// Computes `self(inner(x))` through their common order.
    ///
    /// # Errors
    ///
    /// The truncation orders must match and `inner` must have zero constant coefficient.
    pub fn compose(&self, inner: &Self) -> Result<Self, CombinatoricsError> {
        self.check_same_order(inner)?;
        if !inner.coefficients[0].is_zero() {
            return Err(CombinatoricsError::NonzeroEgfConstantTerm);
        }
        Self::from_taylor(
            self.taylor()?
                .compose(&inner.taylor()?, &CanonicalRing)
                .map_err(series_error(self.coefficients.len()))?,
        )
    }

    /// Computes the formal exponential through the same order.
    ///
    /// # Errors
    ///
    /// The constant coefficient must be zero so the exponential is rational.
    pub fn exp(&self) -> Result<Self, CombinatoricsError> {
        if !self.coefficients[0].is_zero() {
            return Err(CombinatoricsError::NonzeroEgfConstantTerm);
        }
        Self::from_taylor(
            self.taylor()?
                .exp(&CanonicalField::new())
                .map_err(series_error(self.coefficients.len()))?,
        )
    }

    /// Computes the formal natural logarithm through the same order.
    ///
    /// # Errors
    ///
    /// The constant coefficient must be one so the logarithm is rational.
    pub fn log(&self) -> Result<Self, CombinatoricsError> {
        if !self.coefficients[0].is_one() {
            return Err(CombinatoricsError::EgfLogNonUnitConstantTerm);
        }
        Self::from_taylor(
            self.taylor()?
                .log(&CanonicalField::new())
                .map_err(series_error(self.coefficients.len()))?,
        )
    }

    /// Computes the compositional inverse through the same order.
    ///
    /// # Errors
    ///
    /// The constant coefficient must be zero and the linear coefficient must
    /// be known and nonzero.
    pub fn revert(&self) -> Result<Self, CombinatoricsError> {
        if !self.coefficients[0].is_zero() {
            return Err(CombinatoricsError::NonzeroEgfConstantTerm);
        }
        if self.coefficient(1).is_none_or(Zero::is_zero) {
            return Err(CombinatoricsError::NonInvertibleEgfLinearTerm);
        }
        Self::from_taylor(
            self.taylor()?
                .revert(&CanonicalField::new())
                .map_err(series_error(self.coefficients.len()))?,
        )
    }

    // The public EGF stores labelled counts. Only the boundary changes basis;
    // products, composition and calculus use ordinary Taylor coefficients.
    fn taylor(&self) -> Result<TruncatedPowerSeries<BigRational>, CombinatoricsError> {
        let mut terms = coefficient_buffer(self.coefficients.len())?;
        for (value, factorial) in self.coefficients.iter().zip(factorials()) {
            crate::check_cancelled()?;
            terms.push(value / factorial);
        }
        Ok(TruncatedPowerSeries::new(terms))
    }

    pub(super) fn from_taylor(
        series: TruncatedPowerSeries<BigRational>,
    ) -> Result<Self, CombinatoricsError> {
        let mut coefficients = series.into_coefficients();
        for (value, factorial) in coefficients.iter_mut().zip(factorials()) {
            crate::check_cancelled()?;
            *value *= factorial;
        }
        Ok(Self { coefficients })
    }

    fn check_same_order(&self, other: &Self) -> Result<(), CombinatoricsError> {
        if self.order() != other.order() {
            return Err(CombinatoricsError::PrecisionMismatch {
                left: self.order(),
                right: other.order(),
            });
        }
        Ok(())
    }
}

fn factorials() -> impl Iterator<Item = BigInt> {
    std::iter::once(BigInt::one()).chain((1usize..).scan(BigInt::one(), |value, degree| {
        *value *= degree;
        Some(value.clone())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;

    #[test]
    fn multiply_uses_binomial_weights_and_keeps_precision() {
        let left = egf(&[(1, 1), (1, 2), (1, 3)]);
        let right = egf(&[(2, 1), (-1, 3), (1, 5)]);
        let product = left.multiply(&right).unwrap();
        assert_eq!(product, egf(&[(2, 1), (2, 3), (8, 15)]));
        assert_eq!(product.order(), 2);
        assert!(product.coefficient(3).is_none());
    }

    #[test]
    fn composition_of_exp_with_exp_minus_one_counts_set_partitions() {
        let exp = integers(&[1, 1, 1, 1, 1, 1, 1]);
        let exp_minus_one = integers(&[0, 1, 1, 1, 1, 1, 1]);
        assert_eq!(
            exp.compose(&exp_minus_one).unwrap(),
            integers(&[1, 1, 2, 5, 15, 52, 203])
        );
        assert_eq!(
            exp.compose(&integers(&[0; 7])).unwrap(),
            integers(&[1, 0, 0, 0, 0, 0, 0])
        );
    }

    #[test]
    fn composition_respects_valuation_and_factorial_scaling() {
        let outer = egf(&[(3, 1), (-1, 2), (4, 3), (6, 1), (6, 1), (0, 1)]);
        let inner = egf(&[(0, 1), (0, 1), (2, 5), (3, 7), (0, 1), (0, 1)]);
        assert_eq!(
            outer.compose(&inner).unwrap(),
            egf(&[(3, 1), (0, 1), (-1, 5), (-3, 14), (16, 25), (16, 7)])
        );
        assert_eq!(
            integers(&[3]).compose(&integers(&[0])).unwrap(),
            integers(&[3])
        );
    }

    #[test]
    fn formal_exp_and_log_agree_with_known_coefficients_and_round_trip() {
        assert_eq!(
            integers(&[0, 1, 0, 0, 0, 0, 0]).exp().unwrap(),
            integers(&[1; 7])
        );
        assert_eq!(
            integers(&[1, 1, 0, 0, 0, 0, 0]).log().unwrap(),
            integers(&[0, 1, -1, 2, -6, 24, -120])
        );
        let f = egf(&[(0, 1), (-2, 3), (5, 7), (-7, 11), (0, 1), (7, 4)]);
        assert_eq!(f.exp().unwrap().log().unwrap(), f);
        let g = egf(&[(1, 1), (3, 2), (0, 1), (-7, 3), (2, 5)]);
        assert_eq!(g.log().unwrap().exp().unwrap(), g);
        assert_eq!(integers(&[0]).exp().unwrap(), integers(&[1]));
        assert_eq!(integers(&[1]).log().unwrap(), integers(&[0]));
    }

    #[test]
    fn reversion_matches_the_square_root_series_and_composes_both_ways() {
        let f = integers(&[0, 2, 2, 0, 0, 0]);
        let inverse = f.revert().unwrap();
        let x = integers(&[0, 1, 0, 0, 0, 0]);
        assert_eq!(
            inverse,
            egf(&[(0, 1), (1, 2), (-1, 4), (3, 8), (-15, 16), (105, 32)])
        );
        assert_eq!(f.compose(&inverse).unwrap(), x);
        assert_eq!(inverse.compose(&f).unwrap(), x);
        assert_eq!(integers(&[0, -1]).revert().unwrap(), integers(&[0, -1]));
    }

    #[test]
    fn constructor_checks_precision_and_canonicalizes_exact_rationals() {
        assert_eq!(
            Egf::from_coefficients(vec![]),
            Err(CombinatoricsError::EmptyCoefficientVector)
        );
        let mut coefficients = vec![BigRational::zero(); 130];
        coefficients[1] = BigRational::one();
        let x = Egf::from_coefficients(coefficients).unwrap();
        assert_eq!(x.order(), 129);
        assert_eq!(x.revert().unwrap(), x);
        assert_eq!(x.compose(&x).unwrap(), x);
        let raw =
            Egf::from_coefficients(vec![BigRational::new_raw(2.into(), (-4).into())]).unwrap();
        assert_eq!(
            raw.coefficients()[0].clone().into_raw(),
            (BigInt::from(-1), BigInt::from(2))
        );
        assert_eq!(
            Egf::from_coefficients(vec![BigRational::new_raw(1.into(), 0.into())]),
            Err(CombinatoricsError::ZeroDenominatorCoefficient { index: 0 })
        );
    }

    #[test]
    fn operations_reject_incompatible_orders_and_nonrational_or_invalid_constants() {
        let zero = integers(&[0, 0]);
        let one = integers(&[1, 0]);
        for mismatched in [
            zero.multiply(&integers(&[0])),
            zero.compose(&integers(&[0])),
        ] {
            assert_eq!(
                mismatched,
                Err(CombinatoricsError::PrecisionMismatch { left: 1, right: 0 })
            );
        }
        for nonzero in [zero.compose(&one), one.exp(), one.revert()] {
            assert_eq!(nonzero, Err(CombinatoricsError::NonzeroEgfConstantTerm));
        }
        assert_eq!(
            zero.log(),
            Err(CombinatoricsError::EgfLogNonUnitConstantTerm)
        );
        assert_eq!(
            zero.revert(),
            Err(CombinatoricsError::NonInvertibleEgfLinearTerm)
        );
        assert_eq!(
            integers(&[0]).revert(),
            Err(CombinatoricsError::NonInvertibleEgfLinearTerm)
        );
    }

    fn integers(numbers: &[i64]) -> Egf {
        Egf::from_coefficients(
            numbers
                .iter()
                .map(|&n| BigRational::from_integer(n.into()))
                .collect(),
        )
        .unwrap()
    }

    fn egf(numbers: &[(i64, i64)]) -> Egf {
        Egf::from_coefficients(
            numbers
                .iter()
                .map(|&(n, d)| BigRational::new(n.into(), d.into()))
                .collect(),
        )
        .unwrap()
    }
}
