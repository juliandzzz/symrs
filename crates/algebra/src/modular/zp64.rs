use num_bigint::{BigInt, Sign};

use super::number_theory::is_prime_u64;

/// A prime field with full-width `u64` residues.
///
/// Arithmetic takes canonical residues in `[0, p)`; use [`Self::normalize`]
/// to reduce an arbitrary `u64`. All arithmetic results are canonical.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Zp64 {
    prime: u64,
}

/// An ordered pool of distinct prime fields for a bounded modular computation.
/// Construct once and reuse across independent calls or reconstruction retries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrimePool(Box<[Zp64]>);

impl PrimePool {
    /// Validates primality and rejects repeated characteristics, which cannot
    /// contribute independent CRT congruences. An empty pool is valid.
    pub fn new(primes: &[u64]) -> Option<Self> {
        let mut seen = std::collections::BTreeSet::new();
        let fields = primes
            .iter()
            .map(|&prime| {
                seen.insert(prime).then_some(())?;
                Zp64::new(prime)
            })
            .collect::<Option<_>>()?;
        Some(Self(fields))
    }

    /// Iterates over the fields in the supplied order.
    pub fn fields(&self) -> impl Iterator<Item = Zp64> + Clone + '_ {
        self.0.iter().copied()
    }
}

impl Zp64 {
    /// Constructs the field if `prime` is prime, without restricting its width.
    pub fn new(prime: u64) -> Option<Self> {
        is_prime_u64(prime).then_some(Self { prime })
    }

    /// Returns the field characteristic.
    pub const fn characteristic(self) -> u64 {
        self.prime
    }

    /// Reduces an arbitrary unsigned integer to the canonical residue range.
    pub const fn normalize(self, value: u64) -> u64 {
        value % self.prime
    }

    pub(crate) fn reduce_bigint(self, value: &BigInt) -> u64 {
        let modulus = u128::from(self.prime);
        let residue = value.iter_u64_digits().rev().fold(0_u128, |residue, limb| {
            ((residue << 64) | u128::from(limb)) % modulus
        }) as u64;
        match value.sign() {
            Sign::Minus => self.neg(residue),
            _ => residue,
        }
    }

    pub fn add(self, lhs: u64, rhs: u64) -> u64 {
        debug_assert!(lhs < self.prime && rhs < self.prime);
        let cutoff = self.prime - rhs;
        if lhs >= cutoff {
            lhs - cutoff
        } else {
            lhs + rhs
        }
    }

    pub fn sub(self, lhs: u64, rhs: u64) -> u64 {
        debug_assert!(lhs < self.prime && rhs < self.prime);
        if lhs >= rhs {
            lhs - rhs
        } else {
            self.prime - (rhs - lhs)
        }
    }

    pub fn neg(self, value: u64) -> u64 {
        self.sub(0, value)
    }

    pub fn mul(self, lhs: u64, rhs: u64) -> u64 {
        debug_assert!(lhs < self.prime && rhs < self.prime);
        ((u128::from(lhs) * u128::from(rhs)) % u128::from(self.prime)) as u64
    }

    /// Computes `base` to the given power, with `0^0 = 1`.
    pub fn pow(self, mut base: u64, mut exponent: u64) -> u64 {
        debug_assert!(base < self.prime);
        let mut result = 1;
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = self.mul(result, base);
            }
            exponent >>= 1;
            if exponent != 0 {
                base = self.mul(base, base);
            }
        }
        result
    }

    /// Returns the multiplicative inverse, or `None` for zero.
    pub fn inv(self, value: u64) -> Option<u64> {
        debug_assert!(value < self.prime);
        if value == 0 {
            return None;
        }
        let (mut remainder, mut next_remainder) = (self.prime, value);
        let (mut coefficient, mut next_coefficient) = (0_i128, 1_i128);
        while next_remainder != 0 {
            let quotient = remainder / next_remainder;
            (remainder, next_remainder) = (next_remainder, remainder % next_remainder);
            // The Bezout coefficients alternate in sign and grow to magnitude p,
            // so neither the product nor the difference can exceed p in magnitude.
            (coefficient, next_coefficient) = (
                next_coefficient,
                coefficient - i128::from(quotient) * next_coefficient,
            );
        }
        debug_assert_eq!(remainder, 1);
        Some(coefficient.rem_euclid(i128::from(self.prime)) as u64)
    }

    /// Divides by a nonzero residue; returns `None` for a zero denominator.
    pub fn div(self, numerator: u64, denominator: u64) -> Option<u64> {
        Some(self.mul(numerator, self.inv(denominator)?))
    }

    /// Inverts a slice in place using one inversion and linear-time products.
    /// Returns `None` and leaves the input unchanged if it contains zero.
    pub fn batch_inv(self, values: &mut [u64]) -> Option<()> {
        let mut prefixes = Vec::with_capacity(values.len());
        let mut product = 1;
        for &value in values.iter() {
            prefixes.push(product);
            product = self.mul(product, value);
        }
        let mut inverse = self.inv(product)?;
        for (value, prefix) in values.iter_mut().zip(prefixes).rev() {
            let input = *value;
            *value = self.mul(inverse, prefix);
            inverse = self.mul(inverse, input);
        }
        Some(())
    }
}

/// Yields up to `count` distinct primes strictly between `2^62` and `2^63`,
/// in deterministic descending order.
pub fn large_primes(count: usize) -> impl Iterator<Item = u64> {
    large_prime_fields(count).map(Zp64::characteristic)
}

pub(crate) fn large_prime_fields(count: usize) -> impl Iterator<Item = Zp64> + Clone {
    (((1_u64 << 62) + 1)..(1_u64 << 63))
        .rev()
        .step_by(2)
        .filter_map(Zp64::new)
        .take(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_operations_agree_with_exact_arithmetic_at_full_width() {
        let p = 18_446_744_073_709_551_557;
        let field = Zp64::new(p).unwrap();
        let p128 = u128::from(p);
        assert_eq!(field.normalize(u64::MAX), 58);
        for a in [0, 1, 2, p / 2, p - 2, p - 1] {
            for b in [0, 1, 2, p / 2, p - 2, p - 1] {
                let (a128, b128) = (u128::from(a), u128::from(b));
                assert_eq!(u128::from(field.add(a, b)), (a128 + b128) % p128);
                assert_eq!(u128::from(field.sub(a, b)), (a128 + p128 - b128) % p128);
                assert_eq!(u128::from(field.mul(a, b)), (a128 * b128) % p128);
                assert_eq!(u128::from(field.neg(a)), (p128 - a128) % p128);
                if b != 0 {
                    assert_eq!(field.div(field.mul(a, b), b), Some(a));
                }
            }
            assert_eq!(field.pow(a, 0), 1);
            assert_eq!(field.pow(a, 3), field.mul(field.mul(a, a), a));
        }
        assert_eq!(field.inv(0), None);
        assert_eq!(field.div(1, 0), None);
        assert_eq!(Zp64::new(u64::MAX), None);
        assert_eq!(Zp64::new(1), None);
        assert_eq!(Zp64::new(2).unwrap().inv(1), Some(1));
    }

    #[test]
    fn batch_inversion_matches_scalar_inversion_and_rejects_zero_atomically() {
        let field = Zp64::new(large_primes(1).next().unwrap()).unwrap();
        let original = [1, 42, 4_294_967_291, field.characteristic() - 1];
        let mut batch = original;
        assert_eq!(field.batch_inv(&mut batch), Some(()));
        assert_eq!(batch, original.map(|value| field.inv(value).unwrap()));
        let mut with_zero = [1, 0, 3];
        assert_eq!(field.batch_inv(&mut with_zero), None);
        assert_eq!(with_zero, [1, 0, 3]);
        assert_eq!(field.batch_inv(&mut []), Some(()));
    }

    #[test]
    fn bigint_reduction_agrees_with_exact_remainders_for_signed_multilimb_values() {
        use num_traits::ToPrimitive;

        for prime in [
            2,
            101,
            9_223_372_036_854_775_783,
            18_446_744_073_709_551_557,
        ] {
            let field = Zp64::new(prime).unwrap();
            let modulus = BigInt::from(prime);
            let large = (BigInt::from(u64::MAX) << 241_usize) + BigInt::from(u64::MAX);
            for value in [BigInt::from(0), modulus.clone(), large.clone(), -large] {
                let reference = ((&value % &modulus + &modulus) % &modulus)
                    .to_u64()
                    .unwrap();
                assert_eq!(field.reduce_bigint(&value), reference);
            }
        }
    }

    #[test]
    fn large_primes_are_deterministic_distinct_and_in_range() {
        let primes: Vec<_> = large_primes(32).collect();
        assert_eq!(primes.len(), 32);
        assert_eq!(primes[0], 9_223_372_036_854_775_783);
        assert!(
            primes
                .iter()
                .all(|&prime| (1 << 62) < prime && prime < (1 << 63))
        );
        assert!(primes.windows(2).all(|pair| pair[0] > pair[1]));
        assert!(primes.iter().copied().eq(large_primes(32)));
        assert_eq!(large_primes(0).next(), None);
    }
}
