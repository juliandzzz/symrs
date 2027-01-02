//! Exact integer root extraction for reduced rational powers.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

/// Returns the nonnegative square root if it is rational.
#[must_use]
pub fn exact_rational_sqrt(value: &BigRational) -> Option<BigRational> {
    if value.is_negative() {
        return None;
    }
    let numerator = value.numer().sqrt();
    let denominator = value.denom().sqrt();
    (&numerator * &numerator == *value.numer() && &denominator * &denominator == *value.denom())
        .then(|| BigRational::new(numerator, denominator))
}

/// Returns the exact real root for a positive `u32` degree, preferring the
/// nonnegative root for even degrees. Returns `None` for other degrees or
/// when the root is not rational.
#[must_use]
pub fn exact_rational_nth_root(value: &BigRational, degree: &BigInt) -> Option<BigRational> {
    let degree = degree.to_u32()?;
    if degree == 2 {
        return exact_rational_sqrt(value);
    }
    if degree == 0 {
        return None;
    }
    let numerator = exact_integer_nth_root(value.numer(), degree)?;
    let denominator = exact_integer_nth_root(value.denom(), degree)?;
    Some(BigRational::new(numerator, denominator))
}

fn exact_integer_nth_root(value: &BigInt, degree: u32) -> Option<BigInt> {
    if degree == 0 {
        return None;
    }
    if degree == 1 {
        return Some(value.clone());
    }
    if value.is_zero() {
        return Some(BigInt::zero());
    }

    let is_negative = value.is_negative();
    if is_negative && degree.is_multiple_of(2) {
        return None;
    }
    let magnitude = value.abs();
    if magnitude.is_one() {
        return Some(if is_negative {
            -BigInt::one()
        } else {
            BigInt::one()
        });
    }

    let bit_count = magnitude.bits();
    if u64::from(degree) >= bit_count {
        return None;
    }
    let root_bits = bit_count.div_ceil(u64::from(degree));
    let mut low = BigInt::one();
    let mut high = BigInt::one() << usize::try_from(root_bits).ok()?;
    while low <= high {
        let middle = (&low + &high) >> 1usize;
        match compare_power_to_limit(&middle, degree, &magnitude) {
            Ordering::Less => low = middle + 1,
            Ordering::Greater => {
                if middle.is_one() {
                    return None;
                }
                high = middle - 1;
            }
            Ordering::Equal => {
                return Some(if is_negative { -middle } else { middle });
            }
        }
    }
    None
}

fn compare_power_to_limit(base: &BigInt, exponent: u32, limit: &BigInt) -> Ordering {
    let mut result = BigInt::one();
    let mut factor = base.clone();
    let mut remaining = exponent;
    while remaining > 0 {
        if remaining & 1 == 1 {
            result *= &factor;
            if &result > limit {
                return Ordering::Greater;
            }
        }
        remaining >>= 1;
        if remaining > 0 {
            factor = &factor * &factor;
            if &factor > limit {
                return Ordering::Greater;
            }
        }
    }
    result.cmp(limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_roots_require_both_parts_to_be_perfect_powers() {
        let q = |n: i32, d: i32| BigRational::new(n.into(), d.into());
        assert_eq!(exact_rational_sqrt(&q(9, 16)), Some(q(3, 4)));
        assert_eq!(exact_rational_sqrt(&q(0, 1)), Some(q(0, 1)));
        for value in [q(-9, 16), q(2, 9), q(4, 3)] {
            assert_eq!(exact_rational_sqrt(&value), None);
        }
        let cube = q(-8, 27);
        assert_eq!(exact_rational_nth_root(&cube, &3.into()), Some(q(-2, 3)));
        assert_eq!(exact_rational_nth_root(&cube, &0.into()), None);
    }
}
