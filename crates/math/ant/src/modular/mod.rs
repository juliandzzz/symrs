//! Exact q-expansions, modular forms on Γ₀(N) with trivial character, and Dirichlet L-functions.

mod character;
mod cyclotomic;
mod eta;
mod gamma0;
mod level;
mod q_expansion;
pub mod symbols;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::{AntError, Result};

pub use character::DirichletCharacter;
pub use cyclotomic::CyclotomicValue;
pub(crate) use cyclotomic::cyclotomic_polynomial;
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
        Self {
            max_precision: 1_024,
            max_weight: 128,
            max_level: 1_000_000,
            max_hecke_index: 1_000_000,
            max_character_modulus: 4_096,
            max_cyclotomic_order: 4_096,
            max_l_terms: 1_000_000,
        }
    }
}

impl ModularLimits {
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

// B₁ = −1/2, by the recurrence ∑_(j=0)^n binom(n+1,j) B_j = 0.
fn bernoulli_numbers(degree: u32) -> Vec<BigRational> {
    let mut values = vec![BigRational::one()];
    for n in 1..=degree {
        let denominator = BigInt::from(n) + BigInt::one();
        let next = if n > 1 && n % 2 == 1 {
            BigRational::zero()
        } else {
            -binomial_row(u64::from(n) + 1)
                .zip(&values)
                .map(|(coefficient, b)| b * coefficient)
                .sum::<BigRational>()
                / denominator
        };
        values.push(next);
    }
    values
}

fn binomial_row(n: u64) -> impl Iterator<Item = BigInt> {
    (0..=n).scan(BigInt::one(), move |coefficient, k| {
        let current = coefficient.clone();
        *coefficient = &current * (n - k) / (k + 1);
        Some(current)
    })
}
