use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{ModularLimits, bernoulli_numbers};
use crate::{AntError, Result};

/// A rational formal q-series known modulo `q^precision`, with positive precision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QExpansion {
    coefficients: Vec<BigRational>,
}

impl QExpansion {
    /// Constructs a truncated series from coefficients in increasing order, starting at q⁰.
    ///
    /// # Errors
    /// Returns an error for an empty vector or if its length exceeds the precision limit.
    pub fn from_coefficients(
        coefficients: Vec<BigRational>,
        limits: ModularLimits,
    ) -> Result<Self> {
        limits.check_precision(coefficients.len())?;
        Ok(Self::from_known_coefficients(coefficients))
    }

    /// Returns the exclusive upper bound on known coefficient indices.
    #[must_use]
    pub fn precision(&self) -> usize {
        self.coefficients.len()
    }

    /// Returns all known coefficients, including zeros, in increasing order.
    #[must_use]
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Returns the coefficient of qⁿ, or `None` when it is unknown.
    #[must_use]
    pub fn coefficient(&self, n: usize) -> Option<&BigRational> {
        self.coefficients.get(n)
    }

    /// Returns the same expansion to lower precision.
    ///
    /// # Errors
    /// Returns an error for zero precision or when more coefficients would be required.
    pub fn truncate(&self, precision: usize) -> Result<Self> {
        if precision == 0 || precision > self.precision() {
            return Err(AntError::InvalidInput(
                "requested truncation is outside known precision",
            ));
        }
        Ok(Self {
            coefficients: self.coefficients[..precision].to_vec(),
        })
    }

    /// Adds two series through their common known precision.
    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        Self {
            coefficients: self
                .coefficients
                .iter()
                .zip(&other.coefficients)
                .map(|(a, b)| a + b)
                .collect(),
        }
    }

    /// Multiplies two series modulo q to their common known precision.
    #[must_use]
    pub fn mul(&self, other: &Self) -> Self {
        let precision = self.precision().min(other.precision());
        let mut coefficients = vec![BigRational::zero(); precision];
        for (i, a) in self.coefficients[..precision]
            .iter()
            .enumerate()
            .filter(|(_, a)| !a.is_zero())
        {
            for (out, b) in coefficients[i..].iter_mut().zip(&other.coefficients) {
                if !b.is_zero() {
                    *out += a * b;
                }
            }
        }
        Self { coefficients }
    }

    /// Multiplies every known coefficient by a scalar.
    #[must_use]
    pub fn scale(&self, scalar: &BigRational) -> Self {
        Self {
            coefficients: self
                .coefficients
                .iter()
                .map(|value| value * scalar)
                .collect(),
        }
    }

    pub(super) fn from_known_coefficients(coefficients: Vec<BigRational>) -> Self {
        Self { coefficients }
    }

    pub(super) fn from_integer_series(coefficients: Vec<BigInt>) -> Self {
        Self {
            coefficients: coefficients
                .into_iter()
                .map(BigRational::from_integer)
                .collect(),
        }
    }

    pub(super) fn pow(&self, mut exponent: u32) -> Self {
        let mut result = Self {
            coefficients: vec![BigRational::zero(); self.precision()],
        };
        result.coefficients[0] = BigRational::one();
        let mut power = self.clone();
        while exponent != 0 {
            if exponent % 2 == 1 {
                result = result.mul(&power);
            }
            exponent /= 2;
            if exponent != 0 {
                power = power.mul(&power);
            }
        }
        result
    }
}

/// Returns the normalized level-one Eisenstein series Eₖ, with constant term 1.
///
/// # Errors
/// Returns an error unless the weight is even and at least 4 and the weight and
/// positive precision are within their limits. In particular E₂ is not modular.
pub fn eisenstein_series(
    weight: u32,
    precision: usize,
    limits: ModularLimits,
) -> Result<QExpansion> {
    if weight < 4 || !weight.is_multiple_of(2) {
        return Err(AntError::InvalidInput(
            "Eisenstein weight must be even and at least four",
        ));
    }
    limits.check_weight(weight)?;
    limits.check_precision(precision)?;
    Ok(eisenstein_expansion(weight, precision))
}

pub(super) fn eisenstein_expansion(weight: u32, precision: usize) -> QExpansion {
    let bernoulli = bernoulli_numbers(weight).pop().expect("B₀ exists");
    let scale = BigRational::from_integer(-2 * BigInt::from(weight)) / bernoulli;
    // Sieve σ_(k−1)(n) in one pass, without factoring each coefficient index.
    let mut divisor_sums = vec![BigInt::zero(); precision];
    for d in 1..precision {
        let power = BigInt::from(d).pow(weight - 1);
        for multiple in divisor_sums[d..].iter_mut().step_by(d) {
            *multiple += &power;
        }
    }
    let mut coefficients: Vec<_> = divisor_sums.into_iter().map(|sum| &scale * sum).collect();
    coefficients[0] = BigRational::one();
    QExpansion { coefficients }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::delta;

    #[test]
    fn normalized_eisenstein_and_discriminant_identity() {
        let limits = ModularLimits::default();
        let e4 = eisenstein_series(4, 8, limits).unwrap();
        let e6 = eisenstein_series(6, 8, limits).unwrap();
        let d = delta(8, limits).unwrap();
        assert_eq!(
            e4.coefficient(2),
            Some(&BigRational::from_integer(2160.into()))
        );
        assert_eq!(
            e6.coefficient(2),
            Some(&BigRational::from_integer((-16632).into()))
        );
        assert_eq!(
            d.coefficient(5),
            Some(&BigRational::from_integer(4830.into()))
        );
        let scaled_delta = d.scale(&BigRational::from_integer(1728.into()));
        assert_eq!(e4.pow(3), e6.pow(2).add(&scaled_delta));
        assert_eq!(d.coefficient(8), None);
        assert_eq!(e4.mul(&d.truncate(3).unwrap()).precision(), 3);
    }

    #[test]
    fn rejects_invalid_weights_and_precision() {
        let limits = ModularLimits::default().with_max_precision(8);
        assert!(matches!(
            eisenstein_series(2, 5, limits),
            Err(AntError::InvalidInput(_))
        ));
        assert!(matches!(delta(0, limits), Err(AntError::InvalidInput(_))));
        assert!(matches!(delta(9, limits), Err(AntError::ResourceLimit(_))));
    }
}
