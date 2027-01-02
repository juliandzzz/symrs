//! Exact q-expansions, modular forms on Γ₀(N) with trivial character, and Dirichlet L-functions.

mod character;
mod cyclotomic;
mod eta;
mod gamma0;
mod level;
mod q_expansion;
pub mod symbols;

use std::convert::Infallible;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::ntheory::{self, BernoulliError};
use symrs_algebra::series::SeriesError;

use crate::{AntError, Result};

pub use character::DirichletCharacter;
pub use cyclotomic::CyclotomicValue;

pub use eta::{EtaQuotient, delta};
pub use gamma0::Gamma0;
pub use q_expansion::{QExpansion, eisenstein_series};

/// Work bounds for exact and numerical modular computations.
#[derive(Clone, Copy, Debug)]
pub struct ModularLimits {
    max_precision: usize,
    max_weight: u32,
    max_level: u64,
    max_hecke_index: u64,
    max_character_modulus: usize,
    max_cyclotomic_order: usize,
    max_l_terms: usize,
}

impl Default for ModularLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl ModularLimits {
    /// No policy limits. Addressability checks and cancellation remain active.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_precision: usize::MAX,
            max_weight: u32::MAX,
            max_level: u64::MAX,
            max_hecke_index: u64::MAX,
            max_character_modulus: usize::MAX,
            max_cyclotomic_order: usize::MAX,
            max_l_terms: usize::MAX,
        }
    }

    /// Caps the number of known q-expansion coefficients.
    #[must_use]
    pub const fn with_max_precision(mut self, limit: usize) -> Self {
        self.max_precision = limit;
        self
    }

    /// Caps modular weights and the index k in exact L(1-k, χ).
    #[must_use]
    pub const fn with_max_weight(mut self, limit: u32) -> Self {
        self.max_weight = limit;
        self
    }

    /// Caps the level N of Γ₀(N).
    #[must_use]
    pub const fn with_max_level(mut self, limit: u64) -> Self {
        self.max_level = limit;
        self
    }

    /// Caps the Hecke index n before divisor discovery.
    #[must_use]
    pub const fn with_max_hecke_index(mut self, limit: u64) -> Self {
        self.max_hecke_index = limit;
        self
    }

    /// Caps the number of residues in a character table.
    #[must_use]
    pub const fn with_max_character_modulus(mut self, limit: usize) -> Self {
        self.max_character_modulus = limit;
        self
    }

    /// Caps the order of the root of unity used for exact cyclotomic arithmetic.
    #[must_use]
    pub const fn with_max_cyclotomic_order(mut self, limit: usize) -> Self {
        self.max_cyclotomic_order = limit;
        self
    }

    /// Caps the numerical Dirichlet-series term count or Euler-product prime cutoff.
    #[must_use]
    pub const fn with_max_l_terms(mut self, limit: usize) -> Self {
        self.max_l_terms = limit;
        self
    }

    fn check_precision(self, precision: usize) -> Result<()> {
        if precision == 0 {
            return Err(AntError::InvalidInput(
                "q-expansion precision must be positive",
            ));
        }
        if precision > self.max_precision
            || std::alloc::Layout::array::<BigRational>(precision).is_err()
        {
            return Err(AntError::ResourceLimit("q-expansion precision"));
        }
        Ok(())
    }

    fn check_weight(self, weight: u32) -> Result<()> {
        if weight > self.max_weight {
            return Err(AntError::ResourceLimit("weight or exact L-value index"));
        }
        Ok(())
    }
}

impl From<SeriesError<Infallible>> for AntError {
    fn from(error: SeriesError<Infallible>) -> Self {
        match error {
            SeriesError::Cancelled(reason) => Self::Cancelled(reason),
            SeriesError::Overflow => Self::ResourceLimit("series precision"),
            SeriesError::Scalar(never) => match never {},
            SeriesError::InvalidConstant | SeriesError::NonUnit | SeriesError::LogarithmicTerm => {
                Self::Arithmetic("invalid formal series operation")
            }
        }
    }
}

fn bernoulli_numbers(degree: u32) -> Result<Vec<BigRational>> {
    ntheory::bernoulli_numbers(degree as usize).map_err(|error| match error {
        BernoulliError::Cancelled(reason) => AntError::Cancelled(reason),
        BernoulliError::Allocation => AntError::ResourceLimit("Bernoulli coefficients"),
    })
}

fn binomial_row(n: u64) -> impl Iterator<Item = BigInt> {
    (0..=n).scan(BigInt::one(), move |coefficient, k| {
        let current = coefficient.clone();
        *coefficient = &current * (n - k) / (k + 1);
        Some(current)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modular_limits_are_opt_in() {
        let defaults = ModularLimits::default();
        defaults.check_weight(130).unwrap();
        defaults.check_precision(1025).unwrap();
        let bounded = defaults.with_max_precision(1024).with_max_weight(128);
        assert!(bounded.check_precision(1025).is_err());
        assert!(bounded.check_weight(130).is_err());
        assert_eq!(
            eisenstein_series(4, 1025, defaults).unwrap().precision(),
            1025
        );
    }
}
