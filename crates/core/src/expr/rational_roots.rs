//! Exact integer root extraction for reduced rational powers.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

pub(super) fn exact_rational_nth_root(value: &BigRational, degree: &BigInt) -> Option<BigRational> {
    let degree = degree.to_u32()?;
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
