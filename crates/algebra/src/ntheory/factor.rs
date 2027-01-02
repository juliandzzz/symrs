//! Integer factorization and multiplicative functions on prime powers.

use std::collections::BTreeMap;
use std::ops::AddAssign;

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};
use rayon::prelude::*;

use super::ecm::split_composite;
use super::primes::is_prime;

const ODD_TRIAL_PRIMES: [u32; 24] = [
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
];
const FACTOR_BATCH_THRESHOLD: usize = 32;
const BRENT_BLOCK_LENGTH: usize = 128;
const FERMAT_STEPS: usize = 8;
const BIG_BRENT_MAX_RADIUS: u64 = 1 << 13;

/// Factors a nonnegative integer into ordered prime/exponent pairs.
/// One has the empty factorization; zero is represented by `{0: 1}`.
/// Factors above `u64::MAX` use the probable-prime test [`is_prime`].
///
/// # Panics
///
/// Panics if a prime exponent exceeds `u32::MAX`.
#[must_use]
pub fn factor_int(n: &BigUint) -> BTreeMap<BigUint, u32> {
    factor_with_poll(n, || Ok::<_, std::convert::Infallible>(())).unwrap()
}

/// Like [`factor_int`], but interrupts long factorization walks on cancellation.
pub fn try_factor_int(n: &BigUint) -> Result<BTreeMap<BigUint, u32>, symrs_core::Cancelled> {
    factor_with_poll(n, symrs_core::check_cancelled)
}

fn factor_with_poll<E>(
    n: &BigUint,
    poll: impl Fn() -> Result<(), E>,
) -> Result<BTreeMap<BigUint, u32>, E> {
    poll()?;
    let Some(twos) = n.trailing_zeros() else {
        return Ok(BTreeMap::from([(BigUint::zero(), 1)]));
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
            return Ok(factors);
        }
        let mut exponent = 0_u32;
        while (&remainder % prime).is_zero() {
            remainder /= prime;
            poll()?;
            exponent = exponent
                .checked_add(1)
                .expect("prime exponent exceeds u32::MAX");
        }
        if exponent != 0 {
            factors.insert(BigUint::from(prime), exponent);
        }
    }

    if remainder.is_one() {
        return Ok(factors);
    }
    let mut pending = vec![(remainder, 1_u32)];
    while let Some((value, multiplicity)) = pending.pop() {
        poll()?;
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
        if let Some((base, power)) = odd_perfect_power(&value) {
            pending.push((
                base,
                multiplicity
                    .checked_mul(power)
                    .expect("prime exponent exceeds u32::MAX"),
            ));
            continue;
        }
        let factor = match value.to_u64() {
            Some(word) => BigUint::from(brent_factor(&word, &poll)?),
            None => match fermat_factor(&value, root) {
                Some(factor) => factor,
                None => match brent_factor_bounded(&value, BIG_BRENT_MAX_RADIUS, &poll)? {
                    Some(factor) => factor,
                    None => split_composite(&value, &poll)?,
                },
            },
        };
        pending.push((&value / &factor, multiplicity));
        pending.push((factor, multiplicity));
    }
    Ok(factors)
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

const MAX_DIVISOR_BYTES: u64 = 256 << 20;

/// The eager divisor list could not be completed.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum DivisorLimit {
    #[error("divisor listing exceeds the storage limit")]
    Storage,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
}

/// Lists positive divisors in ascending order. Zero has an empty list.
/// Use [`try_divisors`] for untrusted or unbounded inputs.
///
/// # Panics
/// Panics if the eager list exceeds its 256 MiB storage budget or reservation
/// fails. Use [`divisor_count`] when only the count is needed.
#[must_use]
pub fn divisors(n: &BigUint) -> Vec<BigUint> {
    divisors_with_poll(n, || Ok(())).expect("divisor listing exceeds the storage limit")
}

/// Lists all positive divisors, checking the size before generating any of them.
///
/// # Errors
/// Returns [`DivisorLimit`] on cancellation, if the conservative storage estimate
/// exceeds 256 MiB, or if reservation fails.
pub fn try_divisors(n: &BigUint) -> Result<Vec<BigUint>, DivisorLimit> {
    divisors_with_poll(n, symrs_core::check_cancelled)
}

fn divisors_with_poll(
    n: &BigUint,
    poll: impl Fn() -> Result<(), symrs_core::Cancelled>,
) -> Result<Vec<BigUint>, DivisorLimit> {
    poll()?;
    if n.is_zero() {
        return Ok(Vec::new());
    }
    // Each divisor fits in the same number of limbs as n. Reject oversized
    // inputs before factorization, which stores multiplicities as u32.
    let entry_bytes = size_of::<BigUint>() as u64 + n.bits().div_ceil(64) * 8;
    let capacity = (MAX_DIVISOR_BYTES / entry_bytes) as usize;
    if capacity == 0 {
        return Err(DivisorLimit::Storage);
    }
    let factors = factor_with_poll(n, &poll)?;
    let count = factors.values().try_fold(1_usize, |count, &exponent| {
        count
            .checked_mul(exponent as usize + 1)
            .filter(|&count| count <= capacity)
            .ok_or(DivisorLimit::Storage)
    })?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| DivisorLimit::Storage)?;
    values.push(BigUint::one());
    for (prime, exponent) in factors {
        let initial_count = values.len();
        let mut power = BigUint::one();
        for _ in 0..exponent {
            power *= &prime;
            for index in 0..initial_count {
                poll()?;
                values.push(&values[index] * &power);
            }
        }
    }
    values.sort_unstable();
    poll()?;
    Ok(values)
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

fn odd_perfect_power(n: &BigUint) -> Option<(BigUint, u32)> {
    let bits = n.bits();
    for &exp in &ODD_TRIAL_PRIMES {
        if u64::from(exp) > bits {
            break;
        }
        let root = n.nth_root(exp);
        if root.pow(exp) == *n {
            return Some((root, exp));
        }
    }
    None
}

fn brent_factor_bounded<T: RhoResidue, E>(
    n: &T,
    max_radius: u64,
    poll: &impl Fn() -> Result<(), E>,
) -> Result<Option<T>, E> {
    let constant = T::one();
    let mut y = T::from(2_u8);
    let mut radius = 1_u64;
    while radius <= max_radius {
        let x = y.clone();
        for i in 0..radius {
            if i.is_multiple_of(BRENT_BLOCK_LENGTH as u64) {
                poll()?;
            }
            y = y.square_add_mod(&constant, n);
        }
        for start in (0..radius).step_by(BRENT_BLOCK_LENGTH) {
            poll()?;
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
                return Ok(Some(factor));
            }
            for _ in 0..steps {
                saved = saved.square_add_mod(&constant, n);
                let factor = x.distance(&saved).gcd(n);
                if !factor.is_one() && &factor != n {
                    return Ok(Some(factor));
                }
            }
            return Ok(None);
        }
        radius <<= 1;
    }
    Ok(None)
}

fn brent_factor<T: RhoResidue, E>(n: &T, poll: &impl Fn() -> Result<(), E>) -> Result<T, E> {
    let mut constant = T::one();
    loop {
        let mut y = T::from(2_u8);
        'attempt: for radius in (0..u64::BITS).map(|bit| 1_u64 << bit) {
            let x = y.clone();
            for i in 0..radius {
                if i.is_multiple_of(BRENT_BLOCK_LENGTH as u64) {
                    poll()?;
                }
                y = y.square_add_mod(&constant, n);
            }
            for start in (0..radius).step_by(BRENT_BLOCK_LENGTH) {
                poll()?;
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
                    return Ok(factor);
                }

                // The batch collided modulo n; replay it to isolate a proper divisor.
                for _ in 0..steps {
                    saved = saved.square_add_mod(&constant, n);
                    let factor = x.distance(&saved).gcd(n);
                    if !factor.is_one() && &factor != n {
                        return Ok(factor);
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
    fn cancelled_factorization_returns_no_partial_factors() {
        let n = BigUint::from(101_u32) * 103_u32;
        assert_eq!(try_factor_int(&n).unwrap(), factor_int(&n));
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || try_factor_int(&n));
        assert_eq!(result, Err(symrs_core::Cancelled::timeout()));
    }

    #[test]
    fn checked_divisors_preflight_before_expansion() {
        let n = ODD_TRIAL_PRIMES
            .iter()
            .fold(BigUint::from(2_u32), |n, &prime| n * prime);
        let n = &n * &n;
        assert_eq!(divisor_count(&n), BigUint::from(3_u64.pow(25)));
        assert_eq!(try_divisors(&n), Err(DivisorLimit::Storage));
        let wide = BigUint::one() << 65_536_usize;
        assert_eq!(try_divisors(&wide), Err(DivisorLimit::Storage));
        for n in [0_u32, 1, 12, 72, 360] {
            let actual = try_divisors(&BigUint::from(n)).unwrap();
            let expected: Vec<_> = (1..=n)
                .filter(|d| n.is_multiple_of(*d))
                .map(BigUint::from)
                .collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn lists_over_a_million_divisors_within_the_storage_budget() {
        // The product of twenty distinct primes has 2^20 divisors.
        let n = ODD_TRIAL_PRIMES[..19]
            .iter()
            .fold(BigUint::from(2_u32), |n, &prime| n * prime);
        let values = divisors(&n);
        assert_eq!(values.len(), 1 << 20);
        assert_eq!(values[0], BigUint::one());
        assert_eq!(values.last(), Some(&n));
        assert!(values.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn cancelled_divisor_listing_returns_no_partial_results() {
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            try_divisors(&BigUint::from(360_u32))
        });
        assert_eq!(
            result,
            Err(DivisorLimit::Cancelled(symrs_core::Cancelled::timeout()))
        );
    }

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
        assert!([p, q].contains(&brent_factor(&(p * q), &symrs_core::check_cancelled).unwrap()));

        let p = BigUint::from(1_000_003_u64);
        let q = BigUint::from(18_446_744_073_709_551_557_u64);
        assert!(
            [p.clone(), q.clone()]
                .contains(&brent_factor(&(&p * &q), &symrs_core::check_cancelled).unwrap())
        );
        assert_eq!(factor_int(&(&p * &q)), BTreeMap::from([(p, 1), (q, 1)]));
    }

    #[test]
    fn factors_fermat_cunningham_and_ecm_composites() {
        // F_5 = 2^32 + 1 and F_6 = 2^64 + 1
        let f5 = (BigUint::one() << 32) + BigUint::one();
        assert_eq!(
            factor_int(&f5),
            BTreeMap::from([
                (BigUint::from(641_u64), 1),
                (BigUint::from(6_700_417_u64), 1)
            ])
        );
        let f6 = (BigUint::one() << 64) + BigUint::one();
        assert_eq!(
            factor_int(&f6),
            BTreeMap::from([
                (BigUint::from(274_177_u64), 1),
                (BigUint::from(67_280_421_310_721_u64), 1),
            ])
        );
        // Mersenne composites 2^67 - 1 and 2^71 - 1 and 2^79 - 1
        for exp in [67_u32, 71, 79, 83] {
            let m = (BigUint::one() << exp) - BigUint::one();
            let fac = factor_int(&m);
            assert!(fac.len() >= 2);
            let mut prod = BigUint::one();
            for (p, e) in &fac {
                assert!(is_prime(p), "factor {p} not prime");
                prod *= p.pow(*e);
            }
            assert_eq!(prod, m);
        }
        // 15-digit factor * 25-digit prime (splits cleanly via p-1 / Montgomery ECM)
        let p: BigUint = "100000000000031".parse().unwrap();
        let q: BigUint = "1000000000000000000000007".parse().unwrap();
        assert!(is_prime(&p) && is_prime(&q));
        assert_eq!(factor_int(&(&p * &q)), BTreeMap::from([(p, 1), (q, 1)]));
        // Perfect 5th power
        let base = BigUint::from(1_000_003_u64);
        assert_eq!(factor_int(&base.pow(5)), BTreeMap::from([(base, 5)]));
    }
}
