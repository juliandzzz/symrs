use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::factorization::FactorizationLimits;

use crate::{AntError, Result};

/// Bounds for constructing fields, importing elements, and splitting primes.
#[derive(Clone, Copy, Debug)]
pub struct NumberFieldLimits {
    max_degree: usize,
    max_coefficient_bits: u64,
    max_prime_split_trials: u64,
}

impl Default for NumberFieldLimits {
    fn default() -> Self {
        Self {
            max_degree: 12,
            max_coefficient_bits: 4096,
            max_prime_split_trials: 256,
        }
    }
}

impl NumberFieldLimits {
    /// Caps the degrees of defining polynomials and element input polynomials.
    #[must_use]
    pub const fn with_max_degree(mut self, limit: usize) -> Self {
        self.max_degree = limit;
        self
    }

    /// Caps the bit length of coefficients at field and element input boundaries.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, limit: u64) -> Self {
        self.max_coefficient_bits = limit;
        self
    }

    /// Caps the number of shifts tested when separating residue components.
    #[must_use]
    pub const fn with_max_prime_split_trials(mut self, limit: u64) -> Self {
        self.max_prime_split_trials = limit;
        self
    }

    pub(super) fn check_defining_polynomial(self, polynomial: &[BigInt]) -> Result<()> {
        if polynomial.len() < 2 || !polynomial.last().is_some_and(One::is_one) {
            return Err(AntError::InvalidInput(
                "expected a positive-degree monic polynomial",
            ));
        }
        if polynomial.len() - 1
            > self
                .max_degree
                .min(FactorizationLimits::default().max_degree)
        {
            return Err(AntError::ResourceLimit("number field degree"));
        }
        self.check_integer_bits(polynomial, "number field coefficient bits")
    }

    pub(super) fn check_element(self, values: &[BigRational]) -> Result<()> {
        if values.len().saturating_sub(1) > self.max_degree {
            return Err(AntError::ResourceLimit("number field element input degree"));
        }
        for value in values {
            if value.denom().is_zero() {
                return Err(AntError::InvalidInput(
                    "zero denominator in number field element",
                ));
            }
            if value.numer().bits().max(value.denom().bits()) > self.max_coefficient_bits {
                return Err(AntError::ResourceLimit(
                    "number field element coefficient bits",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn check_integer_bits(
        self,
        values: &[BigInt],
        resource: &'static str,
    ) -> Result<()> {
        if values
            .iter()
            .any(|value| value.bits() > self.max_coefficient_bits)
        {
            return Err(AntError::ResourceLimit(resource));
        }
        Ok(())
    }

    pub(super) fn prime_split_budget(self) -> u64 {
        self.max_prime_split_trials
    }
}
