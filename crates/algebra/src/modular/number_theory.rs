//! Exact integer gcd/lcm and deterministic primality over machine integers.

use num_bigint::BigInt;
use num_traits::{Signed, Zero};

const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
const MILLER_RABIN_BASES_U64: [u64; 7] = [2, 325, 9_375, 28_178, 450_775, 9_780_504, 1_795_265_022];

/// Returns whether a u64 integer is prime, exactly and deterministically.
///
/// The result is exact over the full u64 domain. Values below two are not
/// prime; no probabilistic rounds or random state are used.
#[must_use]
pub fn is_prime_u64(candidate: u64) -> bool {
    if candidate < 2 {
        return false;
    }
    for prime in SMALL_PRIMES {
        if candidate == prime {
            return true;
        }
        if candidate.is_multiple_of(prime) {
            return false;
        }
    }

    let mut odd_part = candidate - 1;
    let mut powers_of_two = 0_u32;
    while odd_part & 1 == 0 {
        odd_part >>= 1;
        powers_of_two += 1;
    }

    'bases: for base in MILLER_RABIN_BASES_U64 {
        let base = base % candidate;
        if base == 0 {
            continue;
        }
        let mut witness = modular_power(base, odd_part, candidate);
        if witness == 1 || witness == candidate - 1 {
            continue;
        }
        for _ in 1..powers_of_two {
            witness = modular_multiply(witness, witness, candidate);
            if witness == candidate - 1 {
                continue 'bases;
            }
        }
        return false;
    }
    true
}

/// Returns the nonnegative greatest common divisor of two arbitrary integers.
///
/// The convention is gcd(0, 0) = 0. The computation is exact and has no
/// artificial bit-size bound; runtime and memory follow the input BigInts.
#[must_use]
pub fn integer_gcd(left: &BigInt, right: &BigInt) -> BigInt {
    let mut a = left.abs();
    let mut b = right.abs();
    while !b.is_zero() {
        let remainder = &a % &b;
        a = b;
        b = remainder;
    }
    a
}

/// Returns the nonnegative least common multiple of two arbitrary integers.
///
/// The result is zero if either input is zero. The computation is exact and
/// has no artificial bit-size bound; runtime and memory follow the input and
/// output BigInts.
#[must_use]
pub fn integer_lcm(left: &BigInt, right: &BigInt) -> BigInt {
    if left.is_zero() || right.is_zero() {
        return BigInt::zero();
    }
    let divisor = integer_gcd(left, right);
    (left / &divisor * right).abs()
}

fn modular_multiply(left: u64, right: u64, modulus: u64) -> u64 {
    ((u128::from(left) * u128::from(right)) % u128::from(modulus)) as u64
}

fn modular_power(mut base: u64, mut exponent: u64, modulus: u64) -> u64 {
    let mut result = 1_u64;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = modular_multiply(result, base, modulus);
        }
        exponent >>= 1;
        if exponent != 0 {
            base = modular_multiply(base, base, modulus);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_primality_covers_small_carmichael_and_u64_boundaries() {
        assert!(!is_prime_u64(0));
        assert!(!is_prime_u64(1));
        assert!(is_prime_u64(2));
        assert!(is_prime_u64(3));
        assert!(!is_prime_u64(4));
        assert!(!is_prime_u64(561));
        assert!(!is_prime_u64(341_550_071_728_321));
        assert!(is_prime_u64(18_446_744_073_709_551_557));
        assert!(!is_prime_u64(u64::MAX));
    }

    #[test]
    fn arbitrary_integer_gcd_and_lcm_use_nonnegative_conventions() {
        assert_eq!(
            integer_gcd(&BigInt::from(-54), &BigInt::from(24)),
            BigInt::from(6)
        );
        assert_eq!(
            integer_gcd(&BigInt::zero(), &BigInt::zero()),
            BigInt::from(0)
        );
        assert_eq!(
            integer_lcm(&BigInt::from(-21), &BigInt::from(6)),
            BigInt::from(42)
        );
        assert_eq!(
            integer_lcm(&BigInt::from(0), &BigInt::from(-17)),
            BigInt::from(0)
        );
    }
}
