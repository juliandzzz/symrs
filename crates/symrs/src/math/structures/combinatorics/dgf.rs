//! Exact truncated formal Dirichlet series.

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{CombinatoricsError, canonicalize_coefficients};

/// Largest index supported by the harmonic-sieve convolution and inverse.
pub const MAX_DGF_ORDER: usize = 10_000;

/// A formal Dirichlet series `Σ a_n/n^s` with known coefficients for `1 <= n <= N`.
///
/// Coefficients above `N` are unknown, not zero. The order cap bounds
/// arithmetic work, not the bit sizes of the rationals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Dgf {
    coefficients: Vec<BigRational>,
}

impl Dgf {
    /// Constructs a DGF from `[a_1, ..., a_N]`, normalizing the rationals.
    ///
    /// # Errors
    ///
    /// Rejects empty inputs, orders above [`MAX_DGF_ORDER`], and zero denominators.
    pub fn from_coefficients(coefficients: Vec<BigRational>) -> Result<Self, CombinatoricsError> {
        let order = coefficients.len();
        if order == 0 {
            return Err(CombinatoricsError::EmptyCoefficientVector);
        }
        if order > MAX_DGF_ORDER {
            return Err(CombinatoricsError::DgfOrderLimitExceeded {
                requested: order,
                maximum: MAX_DGF_ORDER,
            });
        }
        Ok(Self {
            coefficients: canonicalize_coefficients(coefficients, 1)?,
        })
    }

    /// Returns all known coefficients, starting with `a_1`.
    #[must_use]
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Returns `a_n`, or `None` if `n` is zero or beyond the truncation order.
    #[must_use]
    pub fn coefficient(&self, n: usize) -> Option<&BigRational> {
        self.coefficients.get(n.checked_sub(1)?)
    }

    /// Returns the largest known index `N`.
    #[must_use]
    pub fn order(&self) -> usize {
        self.coefficients.len()
    }

    /// Computes the Dirichlet convolution `(a * b)_n = Σ_{d|n} a_d b_{n/d}`.
    ///
    /// # Errors
    ///
    /// The truncation orders must match.
    pub fn convolve(&self, other: &Self) -> Result<Self, CombinatoricsError> {
        if self.order() != other.order() {
            return Err(CombinatoricsError::PrecisionMismatch {
                left: self.order(),
                right: other.order(),
            });
        }

        let mut coefficients = vec![BigRational::zero(); self.order()];
        for (index, a) in self.coefficients.iter().enumerate() {
            if a.is_zero() {
                continue;
            }
            let divisor = index + 1;
            let multiples = coefficients[index..].iter_mut().step_by(divisor);
            for (output, b) in multiples.zip(&other.coefficients) {
                if !b.is_zero() {
                    *output += a * b;
                }
            }
        }
        Ok(Self { coefficients })
    }

    /// Computes the Dirichlet-convolution inverse through the same order.
    ///
    /// The identity has coefficient one at `n = 1` and zero at larger indices.
    ///
    /// # Errors
    ///
    /// The coefficient at `n = 1` must be nonzero.
    pub fn inverse(&self) -> Result<Self, CombinatoricsError> {
        let leading = &self.coefficients[0];
        if leading.is_zero() {
            return Err(CombinatoricsError::NonInvertibleDgfLeadingCoefficient);
        }
        let reciprocal = leading.recip();
        let mut coefficients = vec![BigRational::zero(); self.order()];
        coefficients[0] = BigRational::one();
        for n in 1..=self.order() {
            // Before visiting n, its slot is δ(n) - Σ_{d|n, d>1} a_d b_{n/d}.
            let (solved, pending) = coefficients.split_at_mut(n);
            let inverse_coefficient = &mut solved[n - 1];
            *inverse_coefficient *= &reciprocal;
            if inverse_coefficient.is_zero() {
                continue;
            }
            let proper_multiples = pending.iter_mut().skip(n - 1).step_by(n);
            for (residual, a) in proper_multiples.zip(&self.coefficients[1..]) {
                if !a.is_zero() {
                    *residual -= a * &*inverse_coefficient;
                }
            }
        }
        Ok(Self { coefficients })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;

    #[test]
    fn zeta_convolution_counts_divisors_and_inverts_to_mobius() {
        let zeta = integers(&[1; 10]);
        assert_eq!(
            zeta.convolve(&zeta).unwrap(),
            integers(&[1, 2, 2, 3, 2, 4, 2, 4, 3, 4])
        );
        let mobius = zeta.inverse().unwrap();
        assert_eq!(mobius, integers(&[1, -1, -1, 0, -1, 1, -1, 0, 0, 1]));
        assert_eq!(
            zeta.convolve(&mobius).unwrap(),
            integers(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
    }

    #[test]
    fn inverse_handles_nonunit_rational_leading_coefficient() {
        let f = Dgf::from_coefficients(
            [(2, 3), (5, 4), (-7, 3), (1, 9), (-1, 2), (2, 7)]
                .into_iter()
                .map(|(n, d)| BigRational::new(n.into(), d.into()))
                .collect(),
        )
        .unwrap();
        let inverse = f.inverse().unwrap();
        assert_eq!(
            inverse.coefficient(1),
            Some(&BigRational::new(3.into(), 2.into()))
        );
        assert_eq!(
            inverse.coefficient(2),
            Some(&BigRational::new((-45).into(), 16.into()))
        );
        assert_eq!(
            inverse.coefficient(3),
            Some(&BigRational::new(21.into(), 4.into()))
        );
        let identity = integers(&[1, 0, 0, 0, 0, 0]);
        assert_eq!(f.convolve(&inverse).unwrap(), identity);
        assert_eq!(inverse.convolve(&f).unwrap(), identity);
        assert_eq!(integers(&[1]).inverse().unwrap(), integers(&[1]));
    }

    #[test]
    fn validates_one_based_indices_orders_and_rational_representation() {
        assert_eq!(
            Dgf::from_coefficients(vec![]),
            Err(CombinatoricsError::EmptyCoefficientVector)
        );
        assert_eq!(
            Dgf::from_coefficients(vec![BigRational::zero(); MAX_DGF_ORDER + 1]),
            Err(CombinatoricsError::DgfOrderLimitExceeded {
                requested: MAX_DGF_ORDER + 1,
                maximum: MAX_DGF_ORDER,
            })
        );
        let at_limit = Dgf::from_coefficients(vec![BigRational::zero(); MAX_DGF_ORDER]).unwrap();
        assert_eq!(at_limit.order(), MAX_DGF_ORDER);
        assert_eq!(at_limit.coefficient(0), None);
        assert_eq!(at_limit.coefficient(MAX_DGF_ORDER + 1), None);
        let raw =
            Dgf::from_coefficients(vec![BigRational::new_raw(2.into(), (-4).into())]).unwrap();
        assert_eq!(
            raw.coefficients()[0].clone().into_raw(),
            (BigInt::from(-1), BigInt::from(2))
        );
        assert_eq!(
            Dgf::from_coefficients(vec![
                BigRational::one(),
                BigRational::new_raw(1.into(), 0.into())
            ]),
            Err(CombinatoricsError::ZeroDenominatorCoefficient { index: 2 })
        );
        assert_eq!(
            integers(&[1]).convolve(&integers(&[1, 1])),
            Err(CombinatoricsError::PrecisionMismatch { left: 1, right: 2 })
        );
        assert_eq!(
            integers(&[0, 1]).inverse(),
            Err(CombinatoricsError::NonInvertibleDgfLeadingCoefficient)
        );
    }

    fn integers(numbers: &[i64]) -> Dgf {
        Dgf::from_coefficients(
            numbers
                .iter()
                .map(|&n| BigRational::from_integer(n.into()))
                .collect(),
        )
        .unwrap()
    }
}
