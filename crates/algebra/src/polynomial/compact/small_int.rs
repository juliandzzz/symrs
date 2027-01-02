//! Small signed integers with an inline `i64` representation and a canonical
//! arbitrary-precision fallback.

use std::cmp::Ordering;

use num_bigint::{BigInt, Sign};
use num_traits::{Signed, ToPrimitive, Zero};

/// A signed integer that stores values representable as `i64` inline.
///
/// Values outside the `i64` range are stored as a [`BigInt`]. Every
/// constructor and arithmetic operation demotes a wide result back to the
/// inline form when it fits, so equal integers always share one
/// representation. The private representation therefore makes the derived
/// `Eq` and `Hash` implementations semantic rather than representation-level.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SmallInt(Repr);

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum Repr {
    Inline(i64),
    Big(BigInt),
}

impl SmallInt {
    /// Returns the inline value, or `None` when the value needs a `BigInt`.
    pub(super) fn as_i64(&self) -> Option<i64> {
        match &self.0 {
            Repr::Inline(value) => Some(*value),
            Repr::Big(_) => None,
        }
    }

    pub(crate) fn map_integer<T>(
        &self,
        inline: impl FnOnce(i64) -> T,
        wide: impl FnOnce(&BigInt) -> T,
    ) -> T {
        match &self.0 {
            Repr::Inline(value) => inline(*value),
            Repr::Big(value) => wide(value),
        }
    }

    pub(crate) fn bits(&self) -> u64 {
        self.map_integer(
            |value| u64::from(u64::BITS - value.unsigned_abs().leading_zeros()),
            BigInt::bits,
        )
    }

    pub(super) fn as_i128(&self) -> Option<i128> {
        self.map_integer(|value| Some(i128::from(value)), ToPrimitive::to_i128)
    }

    pub(super) fn write_magnitude(&self, words: &mut [u64]) {
        match &self.0 {
            Repr::Inline(value) => words[0] = value.unsigned_abs(),
            Repr::Big(value) => {
                for (word, digit) in words.iter_mut().zip(value.iter_u64_digits()) {
                    *word = digit;
                }
            }
        }
    }

    pub(super) fn into_bigint(self) -> BigInt {
        match self.0 {
            Repr::Inline(value) => BigInt::from(value),
            Repr::Big(value) => value,
        }
    }

    /// Returns `true` when the value is zero.
    ///
    /// Canonical wide values lie outside the `i64` range, so only the
    /// inline form can hold zero.
    pub fn is_zero(&self) -> bool {
        matches!(&self.0, Repr::Inline(0))
    }

    /// Returns `true` when the value is exactly one.
    ///
    /// Canonical wide values lie outside the `i64` range, so only the
    /// inline form can hold one.
    pub fn is_one(&self) -> bool {
        matches!(&self.0, Repr::Inline(1))
    }

    /// Returns `true` when the value is strictly negative.
    pub fn is_negative(&self) -> bool {
        match &self.0 {
            Repr::Inline(value) => *value < 0,
            Repr::Big(value) => value.sign() == Sign::Minus,
        }
    }

    /// Returns the exact value as a `BigInt`.
    pub fn to_bigint(&self) -> BigInt {
        match &self.0 {
            Repr::Inline(value) => BigInt::from(*value),
            Repr::Big(value) => value.clone(),
        }
    }

    /// Returns the sum, falling back to a `BigInt` only on inline overflow.
    pub fn add(&self, other: &Self) -> Self {
        match (&self.0, &other.0) {
            (Repr::Inline(left), Repr::Inline(right)) => match left.checked_add(*right) {
                Some(sum) => Self(Repr::Inline(sum)),
                None => Self::from_bigint(BigInt::from(*left) + BigInt::from(*right)),
            },
            (Repr::Inline(left), Repr::Big(right)) => {
                Self::from_bigint(BigInt::from(*left) + right)
            }
            (Repr::Big(left), Repr::Inline(right)) => {
                Self::from_bigint(left + BigInt::from(*right))
            }
            (Repr::Big(left), Repr::Big(right)) => Self::from_bigint(left + right),
        }
    }

    /// Returns the difference, falling back to a `BigInt` only on inline overflow.
    pub fn sub(&self, other: &Self) -> Self {
        match (&self.0, &other.0) {
            (Repr::Inline(left), Repr::Inline(right)) => match left.checked_sub(*right) {
                Some(difference) => Self(Repr::Inline(difference)),
                None => Self::from_bigint(BigInt::from(*left) - BigInt::from(*right)),
            },
            (Repr::Inline(left), Repr::Big(right)) => {
                Self::from_bigint(BigInt::from(*left) - right)
            }
            (Repr::Big(left), Repr::Inline(right)) => {
                Self::from_bigint(left - BigInt::from(*right))
            }
            (Repr::Big(left), Repr::Big(right)) => Self::from_bigint(left - right),
        }
    }

    /// Returns the product, falling back to a `BigInt` only on inline overflow.
    pub fn mul(&self, other: &Self) -> Self {
        match (&self.0, &other.0) {
            (Repr::Inline(left), Repr::Inline(right)) => match left.checked_mul(*right) {
                Some(product) => Self(Repr::Inline(product)),
                None => Self::from_bigint(BigInt::from(*left) * BigInt::from(*right)),
            },
            (Repr::Inline(left), Repr::Big(right)) => {
                Self::from_bigint(BigInt::from(*left) * right)
            }
            (Repr::Big(left), Repr::Inline(right)) => {
                Self::from_bigint(left * BigInt::from(*right))
            }
            (Repr::Big(left), Repr::Big(right)) => Self::from_bigint(left * right),
        }
    }

    /// Returns the additive inverse, widening `i64::MIN` to `2^63`.
    pub fn neg(&self) -> Self {
        match &self.0 {
            Repr::Inline(value) => match value.checked_neg() {
                Some(negated) => Self(Repr::Inline(negated)),
                None => Self::from_bigint(-BigInt::from(*value)),
            },
            Repr::Big(value) => Self::from_bigint(-value),
        }
    }

    /// Returns the exact quotient when `other` is nonzero and divides `self`.
    pub fn div_exact(&self, other: &Self) -> Option<Self> {
        match (&self.0, &other.0) {
            (Repr::Inline(left), Repr::Inline(right)) => {
                if *right == 0 {
                    return None;
                }
                match left.checked_div(*right) {
                    Some(quotient) if quotient.checked_mul(*right) == Some(*left) => {
                        Some(Self(Repr::Inline(quotient)))
                    }
                    Some(_) => None,
                    // `i64::MIN / -1` overflows the quotient but is exact;
                    // its result `2^63` needs a `BigInt`.
                    None => Some(Self::from_bigint(
                        BigInt::from(*left) / BigInt::from(*right),
                    )),
                }
            }
            _ => {
                let dividend = self.to_bigint();
                let divisor = other.to_bigint();
                if divisor.is_zero() || !(&dividend % &divisor).is_zero() {
                    return None;
                }
                Some(Self::from_bigint(dividend / divisor))
            }
        }
    }

    /// Returns the nonnegative greatest common divisor, with `gcd(0, 0) = 0`.
    pub fn gcd(&self, other: &Self) -> Self {
        match (&self.0, &other.0) {
            (Repr::Inline(left), Repr::Inline(right)) => {
                let gcd = gcd_u64(left.unsigned_abs(), right.unsigned_abs());
                match i64::try_from(gcd) {
                    Ok(value) => Self(Repr::Inline(value)),
                    Err(_) => Self::from_bigint(BigInt::from(gcd)),
                }
            }
            _ => {
                let mut left = self.to_bigint();
                let mut right = other.to_bigint();
                while !right.is_zero() {
                    let remainder = &left % &right;
                    left = right;
                    right = remainder;
                }
                Self::from_bigint(left.abs())
            }
        }
    }

    /// Stores a wide value, demoting it when it fits in `i64`.
    fn from_bigint(value: BigInt) -> Self {
        match value.to_i64() {
            Some(inline) => Self(Repr::Inline(inline)),
            None => Self(Repr::Big(value)),
        }
    }
}

impl From<i64> for SmallInt {
    fn from(value: i64) -> Self {
        Self(Repr::Inline(value))
    }
}

impl From<BigInt> for SmallInt {
    fn from(value: BigInt) -> Self {
        Self::from_bigint(value)
    }
}

impl Ord for SmallInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.0, &other.0) {
            (Repr::Inline(left), Repr::Inline(right)) => left.cmp(right),
            (Repr::Inline(_), Repr::Big(right)) => {
                if right.sign() == Sign::Minus {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (Repr::Big(left), Repr::Inline(_)) => {
                if left.sign() == Sign::Minus {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (Repr::Big(left), Repr::Big(right)) => left.cmp(right),
        }
    }
}

impl PartialOrd for SmallInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub(super) fn gcd_u64(mut left: u64, mut right: u64) -> u64 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Zp64;

    fn big(value: i64) -> SmallInt {
        SmallInt::from(BigInt::from(value))
    }

    #[test]
    fn inline_construction_and_predicates_are_exact() {
        assert_eq!(big(0), SmallInt::from(0));
        assert_eq!(big(-7), SmallInt::from(-7));
        assert_eq!(big(i64::MAX), SmallInt::from(i64::MAX));
        assert_eq!(big(i64::MIN), SmallInt::from(i64::MIN));
        assert_eq!(SmallInt::from(0).as_i64(), Some(0));
        assert_eq!(SmallInt::from(i64::MIN).as_i64(), Some(i64::MIN));
        assert!(SmallInt::from(0).is_zero());
        assert!(SmallInt::from(1).is_one());
        assert!(SmallInt::from(-1).is_negative());
        assert!(!SmallInt::from(0).is_negative());
    }

    #[test]
    fn inline_arithmetic_round_trips_through_bigint() {
        let maximum = SmallInt::from(i64::MAX);
        let wide = maximum.add(&SmallInt::from(1));
        assert_eq!(wide.to_bigint(), BigInt::from(i64::MAX) + 1);
        assert_eq!(wide.as_i64(), None);
        assert_eq!(wide.sub(&SmallInt::from(1)), maximum);

        let minimum = SmallInt::from(i64::MIN);
        assert_eq!(
            minimum.sub(&SmallInt::from(1)).to_bigint(),
            BigInt::from(i64::MIN) - 1
        );
        assert_eq!(minimum.neg().to_bigint(), BigInt::from(1) << 63);
        assert_eq!(SmallInt::from(-3).neg(), SmallInt::from(3));
        assert_eq!(SmallInt::from(0).neg(), SmallInt::from(0));

        let product = SmallInt::from(i64::MAX).mul(&SmallInt::from(2));
        assert_eq!(product.to_bigint(), BigInt::from(i64::MAX) * 2);
        assert_eq!(
            product.div_exact(&SmallInt::from(2)),
            Some(SmallInt::from(i64::MAX))
        );
        assert_eq!(
            SmallInt::from(-4).mul(&SmallInt::from(3)),
            SmallInt::from(-12)
        );
    }

    #[test]
    fn nullable_operations_have_exact_contracts() {
        assert_eq!(
            SmallInt::from(12).div_exact(&SmallInt::from(3)),
            Some(SmallInt::from(4))
        );
        assert_eq!(
            SmallInt::from(-12).div_exact(&SmallInt::from(3)),
            Some(SmallInt::from(-4))
        );
        assert_eq!(
            SmallInt::from(12).div_exact(&SmallInt::from(-4)),
            Some(SmallInt::from(-3))
        );
        assert_eq!(SmallInt::from(12).div_exact(&SmallInt::from(5)), None);
        assert_eq!(
            SmallInt::from(0).div_exact(&SmallInt::from(7)),
            Some(SmallInt::from(0))
        );
        assert_eq!(SmallInt::from(0).div_exact(&SmallInt::from(0)), None);
        assert_eq!(SmallInt::from(7).div_exact(&SmallInt::from(0)), None);

        let quotient = SmallInt::from(i64::MIN).div_exact(&SmallInt::from(-1));
        assert_eq!(quotient, Some(SmallInt::from(BigInt::from(1) << 63)));

        let wide = SmallInt::from(BigInt::from(1) << 70);
        assert_eq!(
            wide.div_exact(&SmallInt::from(1 << 35)),
            Some(SmallInt::from(1 << 35))
        );
        assert_eq!(wide.div_exact(&SmallInt::from(3)), None);
    }

    #[test]
    fn gcd_is_nonnegative_and_handles_wide_inputs() {
        assert_eq!(SmallInt::from(0).gcd(&SmallInt::from(0)), SmallInt::from(0));
        assert_eq!(
            SmallInt::from(0).gcd(&SmallInt::from(-5)),
            SmallInt::from(5)
        );
        assert_eq!(
            SmallInt::from(-12).gcd(&SmallInt::from(18)),
            SmallInt::from(6)
        );
        assert_eq!(
            SmallInt::from(-4).gcd(&SmallInt::from(-6)),
            SmallInt::from(2)
        );
        assert_eq!(
            SmallInt::from(i64::MIN).gcd(&SmallInt::from(0)),
            SmallInt::from(BigInt::from(1) << 63)
        );
        assert_eq!(
            SmallInt::from(BigInt::from(1) << 64).gcd(&SmallInt::from(BigInt::from(1) << 63)),
            SmallInt::from(BigInt::from(1) << 63)
        );
        assert_eq!(
            SmallInt::from((BigInt::from(1) << 64) + 1).gcd(&SmallInt::from(2)),
            SmallInt::from(1)
        );
        assert_eq!(
            SmallInt::from(-6).gcd(&SmallInt::from(0)),
            SmallInt::from(6)
        );
    }

    #[test]
    fn zp64_reduction_matches_exact_remainders() {
        let field = Zp64::new(7).expect("7 is prime");
        assert_eq!(SmallInt::from(0).reduce_zp64(field), 0);
        assert_eq!(SmallInt::from(10).reduce_zp64(field), 3);
        assert_eq!(SmallInt::from(-10).reduce_zp64(field), 4);
        assert_eq!(SmallInt::from(i64::MIN).reduce_zp64(field), 6);
        assert_eq!(SmallInt::from(BigInt::from(1) << 64).reduce_zp64(field), 2);
        assert_eq!(
            SmallInt::from(-(BigInt::from(1) << 64u32)).reduce_zp64(field),
            5
        );
        assert_eq!(
            SmallInt::from((BigInt::from(1) << 64) + 3).reduce_zp64(field),
            5
        );
    }

    #[test]
    fn ordering_is_numeric_across_representations() {
        let mut values = vec![
            SmallInt::from(1),
            SmallInt::from(-1),
            SmallInt::from(i64::MIN),
            SmallInt::from(BigInt::from(1) << 63),
            SmallInt::from(i64::MAX),
            SmallInt::from(-(BigInt::from(1) << 63u32)),
        ];
        values.sort();
        assert_eq!(
            values,
            vec![
                SmallInt::from(-(BigInt::from(1) << 63u32)),
                SmallInt::from(i64::MIN),
                SmallInt::from(-1),
                SmallInt::from(1),
                SmallInt::from(i64::MAX),
                SmallInt::from(BigInt::from(1) << 63),
            ]
        );
    }
}
