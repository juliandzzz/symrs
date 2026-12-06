use num_bigint::BigUint;
use num_traits::ToPrimitive;
use symrs_algebra::ntheory::factor_int;

use super::ModularLimits;
use crate::{AntError, Result};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct FactoredLevel {
    number: u64,
    prime_powers: Vec<(u64, u32)>,
}

impl FactoredLevel {
    pub(super) fn new(number: u64, limits: ModularLimits) -> Result<Self> {
        if number == 0 {
            return Err(AntError::InvalidInput("Gamma0 level must be positive"));
        }
        if number > limits.max_level {
            return Err(AntError::ResourceLimit("Gamma0 level"));
        }
        let prime_powers = factor_int(&BigUint::from(number))
            .into_iter()
            .map(|(p, power)| (p.to_u64().expect("prime divisor fits its u64 level"), power))
            .collect();
        Ok(Self {
            number,
            prime_powers,
        })
    }

    pub(super) const fn number(&self) -> u64 {
        self.number
    }

    pub(super) fn prime_powers(&self) -> &[(u64, u32)] {
        &self.prime_powers
    }

    pub(super) fn divisors(&self) -> Vec<u64> {
        let mut divisors = vec![1];
        for &(p, exponent) in &self.prime_powers {
            let previous = divisors.len();
            for power in 1..=exponent {
                let multiplier = p.pow(power);
                let start = divisors.len();
                divisors.extend_from_within(..previous);
                for divisor in &mut divisors[start..] {
                    *divisor *= multiplier;
                }
            }
        }
        divisors
    }
}
