//! Primality tests, strict prime neighbors, and bounded prime enumeration.

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};
use rayon::prelude::*;

use crate::modular::number_theory::is_prime_u64;

const PRIME_BATCH_THRESHOLD: usize = 256;
const SIEVE_SEGMENT_ODDS: u64 = 1 << 15;

/// Tests whether a nonnegative integer is prime. Zero and one are not prime.
///
/// The result is exact for `u64` values. Larger inputs use Baillie–PSW:
/// `false` proves nonprimality, while `true` means probable prime.
#[must_use]
pub fn is_prime(n: &BigUint) -> bool {
    if let Some(n) = n.to_u64() {
        return is_prime_u64(n);
    }
    if !n.bit(0) || !strong_base_two(n) {
        return false;
    }
    let root = n.sqrt();
    &root * &root != *n && strong_lucas_selfridge(n)
}

/// Tests each nonnegative integer for primality, preserving input order and
/// using the same primality guarantees as [`is_prime`].
#[must_use]
pub fn is_prime_batch(values: &[BigUint]) -> Vec<bool> {
    if values.len() < PRIME_BATCH_THRESHOLD {
        values.iter().map(is_prime).collect()
    } else {
        values.par_iter().map(is_prime).collect()
    }
}

/// Returns the least prime strictly above the nonnegative input, with the
/// same primality guarantees as [`is_prime`].
#[must_use]
pub fn next_prime(n: &BigUint) -> BigUint {
    if n.bits() <= 1 {
        return BigUint::from(2_u32);
    }
    let mut candidate = n + if n.bit(0) { 2_u32 } else { 1_u32 };
    while !is_prime(&candidate) {
        candidate += 2_u32;
    }
    candidate
}

/// Returns the greatest prime strictly below the nonnegative input, with the
/// same primality guarantees as [`is_prime`]. Returns `None` for inputs at most two.
#[must_use]
pub fn prev_prime(n: &BigUint) -> Option<BigUint> {
    let two = BigUint::from(2_u32);
    if n <= &two {
        return None;
    }
    let mut candidate = n - if n.bit(0) { 2_u32 } else { 1_u32 };
    while !candidate.is_one() {
        if is_prime(&candidate) {
            return Some(candidate);
        }
        candidate -= 2_u32;
    }
    Some(two)
}

/// Enumerates all primes at most `limit` in ascending order, using a segmented
/// sieve. Limits below two produce an empty vector.
#[must_use]
pub fn sieve_primes(limit: u64) -> Vec<u64> {
    let mut primes = Vec::new();
    visit_primes(limit, &mut |prime| primes.push(prime));
    primes
}

/// Counts primes at most `limit` without retaining the full list of primes.
/// Limits below two give zero.
#[must_use]
pub fn prime_pi(limit: u64) -> u64 {
    let mut count = 0;
    visit_primes(limit, &mut |_| count += 1);
    count
}

fn strong_base_two(n: &BigUint) -> bool {
    let n_minus_one = n - 1_u32;
    let twos = n_minus_one.trailing_zeros().expect("n is greater than one");
    let mut witness = BigUint::from(2_u32).modpow(&(&n_minus_one >> twos), n);
    if witness.is_one() || witness == n_minus_one {
        return true;
    }
    for _ in 1..twos {
        witness = (&witness * &witness) % n;
        if witness == n_minus_one {
            return true;
        }
    }
    false
}

fn strong_lucas_selfridge(n: &BigUint) -> bool {
    let Some((discriminant, q)) = selfridge_parameters(n) else {
        return false;
    };
    let mut odd_part = n + 1_u32;
    let twos = odd_part.trailing_zeros().expect("n + 1 is positive");
    odd_part >>= twos;

    let two_n = n << 1_u32;
    let double_v = |v: &BigUint, q_power: &BigUint| (v * v + &two_n - (q_power << 1_u32)) % n;
    let mut u = BigUint::one();
    let mut v = BigUint::one();
    let mut q_power = q.clone();
    // Start at index 1 and double or double-and-increment for each remaining bit.
    for bit in (0..odd_part.bits() - 1).rev() {
        u = (u * &v) % n;
        v = double_v(&v, &q_power);
        q_power = (&q_power * &q_power) % n;
        if odd_part.bit(bit) {
            let next_u = halve_residue((&u + &v) % n, n);
            v = halve_residue((&discriminant * u + v) % n, n);
            u = next_u;
            q_power = (q_power * &q) % n;
        }
    }
    if u.is_zero() || v.is_zero() {
        return true;
    }
    for _ in 1..twos {
        v = double_v(&v, &q_power);
        if v.is_zero() {
            return true;
        }
        q_power = (&q_power * &q_power) % n;
    }
    false
}

fn selfridge_parameters(n: &BigUint) -> Option<(BigUint, BigUint)> {
    // Search D = 5, -7, 9, -11, ... for Jacobi(D, n) = -1; P = 1, Q = (1 - D) / 4.
    let mut magnitude = BigUint::from(5_u32);
    let mut negative = false;
    loop {
        let mut symbol = jacobi_unsigned(magnitude.clone(), n.clone());
        if negative && n.bit(1) {
            symbol = -symbol;
        }
        match symbol {
            -1 if negative => {
                let d = n - (&magnitude % n);
                let q = ((magnitude + 1_u32) >> 2_u32) % n;
                return Some((d, q));
            }
            -1 => {
                let d = &magnitude % n;
                let q = n - (((magnitude - 1_u32) >> 2_u32) % n);
                return Some((d, q));
            }
            0 if !(&magnitude % n).is_zero() => return None,
            _ => {}
        }
        magnitude += 2_u32;
        negative = !negative;
    }
}

fn halve_residue(mut residue: BigUint, modulus: &BigUint) -> BigUint {
    if residue.bit(0) {
        residue += modulus;
    }
    residue >> 1_u32
}

/// Binary Jacobi on a nonnegative numerator and a positive odd denominator.
pub(super) fn jacobi_unsigned(mut numerator: BigUint, mut denominator: BigUint) -> i8 {
    let mut symbol = 1;
    while let Some(twos) = numerator.trailing_zeros() {
        numerator >>= twos;
        let flip_for_twos = twos & 1 != 0 && (denominator.bit(1) ^ denominator.bit(2));
        let flip_for_swap = numerator.bit(1) && denominator.bit(1);
        if flip_for_twos ^ flip_for_swap {
            symbol = -symbol;
        }
        let remainder = denominator % &numerator;
        denominator = numerator;
        numerator = remainder;
    }
    if denominator.is_one() { symbol } else { 0 }
}

fn visit_primes(limit: u64, visit: &mut dyn FnMut(u64)) {
    if limit < 2 {
        return;
    }
    visit(2);
    if limit < 3 {
        return;
    }

    let mut base_primes = Vec::new();
    visit_primes(limit.isqrt(), &mut |prime| {
        if prime != 2 {
            base_primes.push(prime);
        }
    });

    let mut first = 3;
    let last = limit - u64::from(limit.is_multiple_of(2));
    let mut marks = vec![true; ((last - first) / 2 + 1).min(SIEVE_SEGMENT_ODDS) as usize];
    loop {
        let len = ((last - first) / 2 + 1).min(SIEVE_SEGMENT_ODDS);
        let end = first + 2 * (len - 1);
        let segment = &mut marks[..len as usize];
        segment.fill(true);
        for &prime in &base_primes {
            let square = prime * prime;
            if square > end {
                break;
            }
            let mut index = if square >= first {
                (square - first) / 2
            } else {
                // Work with offsets: the first odd multiple can exceed u64::MAX.
                let remainder = first % prime;
                let delta = if remainder == 0 { 0 } else { prime - remainder };
                (delta + u64::from(!delta.is_multiple_of(2)) * prime) / 2
            };
            while index < len {
                segment[index as usize] = false;
                index += prime;
            }
        }
        for (index, &prime) in segment.iter().enumerate() {
            if prime {
                visit(first + 2 * index as u64);
            }
        }
        if end == last {
            break;
        }
        first = end + 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lucas_rejects_an_arbitrary_precision_base_two_pseudoprime() {
        let pseudoprime = BigUint::from(318_665_857_834_031_151_167_461_u128);
        assert!(strong_base_two(&pseudoprime));
        assert!(!strong_lucas_selfridge(&pseudoprime));
        assert!(!is_prime(&pseudoprime));

        let mersenne = (BigUint::one() << 127_u32) - 1_u32;
        assert!(is_prime(&mersenne));
        assert!(!is_prime(&(&mersenne * &mersenne)));
    }

    #[test]
    fn lucas_accepts_large_primes_with_negative_selfridge_discriminant() {
        let n = BigUint::from(18_446_744_073_709_551_629_u128);
        assert_eq!(selfridge_parameters(&n), Some((&n - 11_u32, 3_u32.into())));
        assert!(is_prime(&n));
    }

    #[test]
    fn segmented_sieve_matches_machine_primality_across_multiple_segments() {
        let limit = 131_101;
        let expected: Vec<_> = (0..=limit).filter(|&n| is_prime_u64(n)).collect();
        assert_eq!(sieve_primes(limit), expected);
        assert_eq!(prime_pi(limit), expected.len() as u64);
    }
}
