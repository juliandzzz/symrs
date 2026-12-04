//! Rational isolating intervals for the monotone one-way QBER thresholds.

use std::cmp::Ordering;
use std::ops::RangeInclusive;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;

use super::ProtocolError;

/// Maximum dyadic precision for certified threshold isolation.
pub const MAX_QBER_THRESHOLD_BITS: u8 = 14;

/// Symmetric single-photon protocols with ideal one-way reconciliation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OneWayQkd {
    Bb84,
    SixState,
}

impl OneWayQkd {
    /// Isolates the first zero of the key fraction to width at most `2⁻bits`.
    /// This is a certificate over rationals, not a floating-point root estimate.
    /// On `(0, 1/2)` the corresponding entropy is strictly increasing, and its
    /// key fraction goes from `1` to `−1`.
    pub fn qber_threshold(self, bits: u8) -> Result<RangeInclusive<BigRational>, ProtocolError> {
        if !(1..=MAX_QBER_THRESHOLD_BITS).contains(&bits) {
            return Err(ProtocolError::ThresholdPrecision(bits));
        }
        let denominator = 1u32 << bits;
        let (mut lower, mut upper) = (0, denominator / 2);
        let ratio =
            |numerator| BigRational::new(BigInt::from(numerator), BigInt::from(denominator));
        while upper - lower > 1 {
            let midpoint = (lower + upper) / 2;
            match self.key_fraction_sign(midpoint, denominator) {
                Ordering::Greater => lower = midpoint,
                Ordering::Less => upper = midpoint,
                Ordering::Equal => return Ok(ratio(midpoint)..=ratio(midpoint)),
            }
        }
        Ok(ratio(lower)..=ratio(upper))
    }

    fn key_fraction_sign(self, q: u32, denominator: u32) -> Ordering {
        match self {
            Self::Bb84 => entropy_sign(&[q, denominator - q], denominator, 2),
            Self::SixState => entropy_sign(&[2 * denominator - 3 * q, q, q, q], 2 * denominator, 1),
        }
    }
}

fn entropy_sign(numerators: &[u32], denominator: u32, multiplicity: u32) -> Ordering {
    // Exponentiating D(1 − mH) gives 2^D ∏nᵢ^(m nᵢ) / D^(mD).
    let lhs = numerators
        .iter()
        .copied()
        .filter(|&n| n != 0)
        .fold(BigUint::from(1u8) << denominator, |product, n| {
            product * BigUint::from(n).pow(multiplicity * n)
        });
    lhs.cmp(&BigUint::from(denominator).pow(multiplicity * denominator))
}
