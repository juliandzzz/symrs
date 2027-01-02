//! Exact flooring of the Minkowski bound with rational π enclosures.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::number_field::NumberField;
use crate::{AntError, Result};

/// Returns `⌊(4/π)^s · n!/n^n · √|D_K|⌋`, where `n = [K:Q]` and `s` is
/// the number of complex embedding pairs. Every class has an integral ideal
/// of norm at most this integer. Returns [`AntError::ResourceLimit`] if 256
/// Machin-series terms do not certify the floor.
pub fn minkowski_bound(field: &NumberField) -> Result<BigInt> {
    let n = field.degree();
    let (_, complex_pairs) = field.signature();
    let d = field.discriminant().abs();
    let numerator: BigInt = (1..=n).map(BigInt::from).product();
    let denominator: BigInt = (0..n).map(|_| BigInt::from(n)).product();
    let factor = BigRational::new(numerator, denominator);
    if complex_pairs == 0 {
        return Ok(floor_scaled_root(&d, &factor));
    }
    let four = BigRational::from_integer(BigInt::from(4));
    for terms in [4, 8, 16, 32, 64, 128, 256] {
        let (pi_lower, pi_upper) = pi_interval(terms);
        let scaled_floor = |pi| {
            let ratio = &four / pi;
            let scale = (0..complex_pairs).fold(factor.clone(), |acc, _| acc * &ratio);
            floor_scaled_root(&d, &scale)
        };
        let lower = scaled_floor(pi_upper);
        if lower == scaled_floor(pi_lower) {
            return Ok(lower);
        }
    }
    Err(AntError::ResourceLimit("Minkowski bound π enclosure"))
}

fn floor_scaled_root(d: &BigInt, factor: &BigRational) -> BigInt {
    (d * factor.numer() * factor.numer() / (factor.denom() * factor.denom())).sqrt()
}

fn pi_interval(terms: u32) -> (BigRational, BigRational) {
    // Machin's identity π = 16 atan(1/5) − 4 atan(1/239).
    let (a_lower, a_upper) = arctan_interval(5, terms);
    let (b_lower, b_upper) = arctan_interval(239, terms);
    let sixteen = BigInt::from(16);
    let four = BigInt::from(4);
    (
        a_lower * &sixteen - b_upper * &four,
        a_upper * sixteen - b_lower * four,
    )
}

fn arctan_interval(q: u32, terms: u32) -> (BigRational, BigRational) {
    let mut sum = BigRational::zero();
    let q_squared = BigInt::from(q).pow(2);
    let mut power = BigInt::from(q);
    for k in 0..terms {
        let term = BigRational::new(BigInt::one(), &power * (2 * k + 1));
        if k.is_multiple_of(2) {
            sum += term;
        } else {
            sum -= term;
        }
        power *= &q_squared;
    }
    debug_assert!(terms.is_multiple_of(2));
    let upper = &sum + BigRational::new(BigInt::one(), power * (2 * terms + 1));
    (sum, upper)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_fields_on_opposite_sides_of_an_integer_bound() {
        for (coefficients, expected) in [(vec![10, 1, 1], 3), (vec![10, 0, 1], 4)] {
            let field =
                NumberField::new(coefficients.into_iter().map(BigInt::from).collect()).unwrap();
            assert_eq!(minkowski_bound(&field).unwrap(), BigInt::from(expected));
        }
    }
}
