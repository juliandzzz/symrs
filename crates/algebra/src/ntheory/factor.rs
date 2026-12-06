//! Integer factorization and multiplicative functions on prime powers.

use std::collections::BTreeMap;
use std::ops::AddAssign;

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};
use rayon::prelude::*;

use super::primes::is_prime;

const ODD_TRIAL_PRIMES: [u32; 24] = [
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
];
const FACTOR_BATCH_THRESHOLD: usize = 32;
const BRENT_BLOCK_LENGTH: usize = 128;
const FERMAT_STEPS: usize = 8;

/// Factors a nonnegative integer into ordered prime/exponent pairs.
/// One has the empty factorization; zero is represented by `{0: 1}`.
/// Factors above `u64::MAX` use the probable-prime test [`is_prime`].
///
/// # Panics
///
/// Panics if a prime exponent exceeds `u32::MAX`.
#[must_use]
pub fn factor_int(n: &BigUint) -> BTreeMap<BigUint, u32> {
    let Some(twos) = n.trailing_zeros() else {
        return BTreeMap::from([(BigUint::zero(), 1)]);
    };
    let mut factors = BTreeMap::new();
    let mut remainder = n >> twos;
    if twos != 0 {
        factors.insert(
            BigUint::from(2_u32),
            u32::try_from(twos).expect("prime exponent exceeds u32::MAX"),
        );
    }
    for prime in ODD_TRIAL_PRIMES {
        if remainder.is_one() {
            return factors;
        }
        let mut exponent = 0_u32;
        while (&remainder % prime).is_zero() {
            remainder /= prime;
            exponent = exponent
                .checked_add(1)
                .expect("prime exponent exceeds u32::MAX");
        }
        if exponent != 0 {
            factors.insert(BigUint::from(prime), exponent);
        }
    }

    if remainder.is_one() {
        return factors;
    }
    let mut pending = vec![(remainder, 1_u32)];
    while let Some((value, multiplicity)) = pending.pop() {
        if is_prime(&value) {
            let exponent = factors.entry(value).or_default();
            *exponent = exponent
                .checked_add(multiplicity)
                .expect("prime exponent exceeds u32::MAX");
            continue;
        }
        let root = value.sqrt();
        if &root * &root == value {
            pending.push((
                root,
                multiplicity
                    .checked_mul(2)
                    .expect("prime exponent exceeds u32::MAX"),
            ));
            continue;
        }
        let factor = match value.to_u64() {
            Some(word) => BigUint::from(brent_factor(&word)),
            None => fermat_factor(&value, root).unwrap_or_else(|| brent_factor(&value)),
        };
        pending.push((&value / &factor, multiplicity));
        pending.push((factor, multiplicity));
    }
    factors
}

/// Factors each nonnegative integer using [`factor_int`], preserving input order.
///
/// # Panics
///
/// Panics if an input has a prime exponent exceeding `u32::MAX`.
#[must_use]
pub fn factor_int_batch(values: &[BigUint]) -> Vec<BTreeMap<BigUint, u32>> {
    if values.len() < FACTOR_BATCH_THRESHOLD {
        values.iter().map(factor_int).collect()
    } else {
        values.par_iter().map(factor_int).collect()
    }
}

/// Lists positive divisors in ascending order. Returns an empty list for zero
/// by convention; the only divisor of one is one.
///
/// # Panics
///
/// Panics if a prime exponent exceeds `u32::MAX`.
#[must_use]
pub fn divisors(n: &BigUint) -> Vec<BigUint> {
    if n.is_zero() {
        return Vec::new();
    }
    let mut values = vec![BigUint::one()];
    for (prime, exponent) in factor_int(n) {
        let initial_count = values.len();
        let mut power = BigUint::one();
        for _ in 0..exponent {
            power *= &prime;
            for index in 0..initial_count {
                values.push(&values[index] * &power);
            }
        }
    }
    values.sort_unstable();
    values
}

/// Counts positive divisors. The count of zero is zero by convention, and
/// the count of one is one.
///
/// # Panics
///
/// Panics if a prime exponent exceeds `u32::MAX`.
#[must_use]
pub fn divisor_count(n: &BigUint) -> BigUint {
    if n.is_zero() {
        return BigUint::zero();
    }
    factor_int(n)
        .into_values()
        .map(|exponent| BigUint::from(u64::from(exponent) + 1))
        .product()
}

/// Sums the `power`-th powers of the positive divisors of `n`.
/// The result for one is one for every power, including zero.
///
/// # Panics
///
/// Panics if `n` is zero or a prime exponent exceeds `u32::MAX`.
#[must_use]
pub fn divisor_sigma(n: &BigUint, power: u32) -> BigUint {
    assert!(!n.is_zero(), "divisor_sigma requires positive n");
    if power == 0 {
        return divisor_count(n);
    }
    factor_int(n)
        .into_iter()
        .map(|(prime, exponent)| {
            let base = prime.pow(power);
            (base.pow(exponent) * &base - 1_u32) / (base - 1_u32)
        })
        .product()
}

/// Counts the invertible residue classes modulo `n`, with `totient(1) = 1`.
///
/// # Panics
///
/// Panics if `n` is zero or a prime exponent exceeds `u32::MAX`.
#[must_use]
pub fn totient(n: &BigUint) -> BigUint {
    assert!(!n.is_zero(), "totient requires positive n");
    factor_int(n)
        .keys()
        .fold(n.clone(), |value, prime| value / prime * (prime - 1_u32))
}

/// Returns the exponent of the multiplicative group modulo `n`, with
/// `carmichael_lambda(1) = 1`.
///
/// # Panics
///
/// Panics if `n` is zero or a prime exponent exceeds `u32::MAX`.
#[must_use]
pub fn carmichael_lambda(n: &BigUint) -> BigUint {
    assert!(!n.is_zero(), "carmichael_lambda requires positive n");
    let two = BigUint::from(2_u32);
    factor_int(n)
        .into_iter()
        .fold(BigUint::one(), |value, (prime, exponent)| {
            let component = if prime == two && exponent > 2 {
                BigUint::one() << (exponent - 2)
            } else {
                prime.pow(exponent - 1) * (prime - 1_u32)
            };
            let gcd = gcd_unsigned(value.clone(), &component);
            value / gcd * component
        })
}

/// Computes the Möbius function of a positive integer, with `mobius(1) = 1`.
///
/// # Panics
///
/// Panics if `n` is zero or a prime exponent exceeds `u32::MAX`.
#[must_use]
pub fn mobius(n: &BigUint) -> i8 {
    assert!(!n.is_zero(), "mobius requires positive n");
    let factors = factor_int(n);
    if factors.values().any(|&exponent| exponent > 1) {
        0
    } else if factors.len().is_multiple_of(2) {
        1
    } else {
        -1
    }
}

fn fermat_factor(n: &BigUint, mut a: BigUint) -> Option<BigUint> {
    // A non-square odd n satisfies n = a² − b² only when a has the parity
    // of (n + 1) / 2. Try nearby a before paying for a generic rho walk.
    a += 1_u32;
    if a.bit(0) == n.bit(1) {
        a += 1_u32;
    }
    for _ in 0..FERMAT_STEPS {
        let difference = &a * &a - n;
        let b = difference.sqrt();
        if &b * &b == difference {
            let factor = &a - b;
            return (factor > BigUint::ONE).then_some(factor);
        }
        a += 2_u32;
    }
    None
}

fn brent_factor<T: RhoResidue>(n: &T) -> T {
    let mut constant = T::one();
    loop {
        let mut y = T::from(2_u8);
        'attempt: for radius in (0..u64::BITS).map(|bit| 1_u64 << bit) {
            let x = y.clone();
            for _ in 0..radius {
                y = y.square_add_mod(&constant, n);
            }
            for start in (0..radius).step_by(BRENT_BLOCK_LENGTH) {
                let mut saved = y.clone();
                let mut product = T::one();
                let steps = (radius - start).min(BRENT_BLOCK_LENGTH as u64);
                for _ in 0..steps {
                    y = y.square_add_mod(&constant, n);
                    product = product.mul_mod(x.distance(&y), n);
                }
                let factor = product.gcd(n);
                if factor.is_one() {
                    continue;
                }
                if &factor != n {
                    return factor;
                }

                // The batch collided modulo n; replay it to isolate a proper divisor.
                for _ in 0..steps {
                    saved = saved.square_add_mod(&constant, n);
                    let factor = x.distance(&saved).gcd(n);
                    if !factor.is_one() && &factor != n {
                        return factor;
                    }
                }
                break 'attempt;
            }
        }
        // For the least prime factor p > 97, c = p - 2 exposes p in the first block:
        // f(f(2)) - 2 = (c + 2)(c + 7), and all prime factors of p + 5 are below p.
        constant += T::one();
    }
}

// One Brent loop for both integer widths; the machine path never allocates.
trait RhoResidue: Clone + Eq + One + AddAssign + From<u8> {
    fn square_add_mod(&self, constant: &Self, modulus: &Self) -> Self;
    fn mul_mod(self, rhs: Self, modulus: &Self) -> Self;
    fn distance(&self, rhs: &Self) -> Self;
    fn gcd(self, rhs: &Self) -> Self;
}

impl RhoResidue for u64 {
    fn square_add_mod(&self, constant: &Self, modulus: &Self) -> Self {
        let value = u128::from(*self);
        ((value * value + u128::from(*constant)) % u128::from(*modulus)) as u64
    }

    fn mul_mod(self, rhs: Self, modulus: &Self) -> Self {
        ((u128::from(self) * u128::from(rhs)) % u128::from(*modulus)) as u64
    }

    fn distance(&self, rhs: &Self) -> Self {
        self.abs_diff(*rhs)
    }

    fn gcd(mut self, rhs: &Self) -> Self {
        let mut rhs = *rhs;
        while rhs != 0 {
            (self, rhs) = (rhs, self % rhs);
        }
        self
    }
}

impl RhoResidue for BigUint {
    fn square_add_mod(&self, constant: &Self, modulus: &Self) -> Self {
        (self * self + constant) % modulus
    }

    fn mul_mod(self, rhs: Self, modulus: &Self) -> Self {
        (self * rhs) % modulus
    }

    fn distance(&self, rhs: &Self) -> Self {
        if self >= rhs { self - rhs } else { rhs - self }
    }

    fn gcd(self, rhs: &Self) -> Self {
        gcd_unsigned(self, rhs)
    }
}

/// Euclidean GCD on nonnegative integers, with gcd(0, 0) = 0.
pub(super) fn gcd_unsigned(mut left: BigUint, right: &BigUint) -> BigUint {
    let mut right = right.clone();
    while !right.is_zero() {
        let remainder = left % &right;
        left = right;
        right = remainder;
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factors_wide_semiprime_with_close_primes() {
        let p = BigUint::from(100_000_000_000_000_000_000_000_000_319_u128);
        let q = BigUint::from(100_000_000_000_000_000_000_000_000_379_u128);
        assert_eq!(factor_int(&(&p * &q)), BTreeMap::from([(p, 1), (q, 1)]));
    }

    #[test]
    fn brent_splits_semiprimes_in_both_integer_widths() {
        let p = 4_294_967_291_u64;
        let q = 4_294_967_279_u64;
        assert!([p, q].contains(&brent_factor(&(p * q))));

        let p = BigUint::from(1_000_003_u64);
        let q = BigUint::from(18_446_744_073_709_551_557_u64);
        assert!([p.clone(), q.clone()].contains(&brent_factor(&(&p * &q))));
        assert_eq!(factor_int(&(&p * &q)), BTreeMap::from([(p, 1), (q, 1)]));
    }
}
