//! Exact quadratic-surd entries for Young's orthogonal form.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;

/// An exact element `a + b * sqrt(radicand)` with squarefree integer radicand.
///
/// Radicands are squarefree, and a zero radical part normalizes the radicand to
/// one. The type is the entry field of Young's orthogonal form.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuadraticSurd {
    rational: BigRational,
    radical: BigRational,
    radicand: u128,
}

impl QuadraticSurd {
    /// Constructs a rational element.
    pub fn from_rational(value: BigRational) -> Self {
        Self {
            rational: value,
            radical: BigRational::zero(),
            radicand: 1,
        }
    }

    /// Returns the rational part `a`.
    pub fn rational_part(&self) -> &BigRational {
        &self.rational
    }

    /// Returns the coefficient `b` of the square root.
    pub fn radical_part(&self) -> &BigRational {
        &self.radical
    }

    /// Returns the squarefree radicand.
    pub fn radicand(&self) -> u128 {
        self.radicand
    }

    /// Returns whether the radical part is zero.
    pub fn is_rational(&self) -> bool {
        self.radical.is_zero()
    }

    /// Returns the exact square `(a + b sqrt(r))^2` in the same quadratic field.
    pub fn square(&self) -> Self {
        let radicand = BigRational::from_integer(BigInt::from(self.radicand));
        let rational = &self.rational * &self.rational + &self.radical * &self.radical * radicand;
        let radical = &self.rational * &self.radical * BigRational::from_integer(BigInt::from(2));
        Self::normalized(rational, radical, self.radicand)
    }

    fn normalized(rational: BigRational, radical: BigRational, radicand: u128) -> Self {
        if radical.is_zero() {
            Self {
                rational,
                radical: BigRational::zero(),
                radicand: 1,
            }
        } else if radicand == 1 {
            Self {
                rational: rational + radical,
                radical: BigRational::zero(),
                radicand: 1,
            }
        } else {
            Self {
                rational,
                radical,
                radicand,
            }
        }
    }
}

pub(super) fn positive_off_diagonal(distance: i128) -> QuadraticSurd {
    debug_assert!(distance.unsigned_abs() >= 2);
    // The tableau degree bounds the distance, so its square fits in u128.
    let squared = distance.unsigned_abs() * distance.unsigned_abs() - 1;
    let (radicand, root) = squarefree_decomposition(squared);
    QuadraticSurd::normalized(
        BigRational::zero(),
        BigRational::new(BigInt::from(root), BigInt::from(distance.unsigned_abs())),
        radicand,
    )
}

fn squarefree_decomposition(mut value: u128) -> (u128, u128) {
    let mut radicand = 1u128;
    let mut root = 1u128;
    let mut factor = 2u128;
    while factor <= value / factor {
        let mut exponent = 0u32;
        while value.is_multiple_of(factor) {
            value /= factor;
            exponent += 1;
        }
        if exponent > 0 {
            if exponent % 2 == 1 {
                radicand *= factor;
            }
            root *= factor.pow(exponent / 2);
        }
        factor += 1;
    }
    (radicand * value, root)
}
