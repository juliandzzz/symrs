//! Upgrade probable factors of ANT invariants to certified prime factors.

use std::collections::BTreeMap;

use num_bigint::BigUint;
use num_integer::Integer;
use num_traits::One;
use symrs_algebra::ntheory::try_factor_int;
use symrs_core::check_cancelled;

use crate::{AntError, Result};

pub(crate) fn certified_factors(n: &BigUint) -> Result<BTreeMap<BigUint, u32>> {
    let factors = try_factor_int(n)?;
    // The algebra backend proves primality through u64, but uses BPSW above it.
    for prime in factors.keys().filter(|p| p.bits() > u64::from(u64::BITS)) {
        let order = prime - 1_u32;
        for q in certified_factors(&order)?.keys() {
            let exponent = &order / q;
            // For every prime divisor r of prime the witness forces
            // v_q(r−1) ≥ v_q(prime−1). Thus r ≥ prime.
            let mut a = BigUint::from(2_u32);
            loop {
                check_cancelled()?;
                if !a.modpow(&order, prime).is_one() {
                    return Err(AntError::Arithmetic("nonprime factor in ANT invariant"));
                }
                if (a.modpow(&exponent, prime) - 1_u32).gcd(prime).is_one() {
                    break;
                }
                a += 1_u32;
            }
        }
    }
    Ok(factors)
}
