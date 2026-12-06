//! Exact modular integer operations for positive arbitrary-precision moduli.

use num_bigint::BigInt;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

/// Maximum operand or residue magnitude in bits for modular operations.
pub const MAX_MODULAR_OPERAND_BITS: u64 = 8_192;

/// Maximum modulus magnitude in bits for modular operations.
pub const MAX_MODULAR_MODULUS_BITS: u64 = 8_192;

/// Maximum signed exponent magnitude in bits accepted by modular exponentiation.
pub const MAX_MODULAR_EXPONENT_BITS: u64 = 4_096;

/// Maximum combined modulus size returned by one CRT pair combination.
pub const MAX_CRT_COMBINED_MODULUS_BITS: u64 = 8_192;

/// Resource bounded by the modular arithmetic API.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModularArithmeticResource {
    /// Magnitude of a value or residue input.
    OperandBits,
    /// Magnitude of a positive modulus input.
    ModulusBits,
    /// Magnitude of a signed exponent.
    ExponentBits,
    /// Magnitude of the combined CRT modulus.
    CombinedModulusBits,
}

/// Errors from exact modular integer operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ModularArithmeticError {
    /// Modular operations require a strictly positive modulus.
    #[error("modulus must be strictly positive")]
    NonPositiveModulus,
    /// The value is not a unit modulo the supplied modulus.
    #[error("value is not invertible modulo the modulus (gcd is {gcd})")]
    NonInvertible {
        /// Greatest common divisor proving non-invertibility.
        gcd: BigInt,
    },
    /// The two congruences cannot be satisfied simultaneously.
    #[error("the congruences are incompatible modulo the gcd of their moduli")]
    InconsistentCongruences,
    /// An input or result exceeded a documented bit-size limit.
    #[error("modular {resource:?} size is {actual_bits} bits, above the {limit_bits}-bit limit")]
    ResourceLimitExceeded {
        /// The kind of size bound that was exceeded.
        resource: ModularArithmeticResource,
        /// Observed magnitude in bits.
        actual_bits: u64,
        /// Maximum accepted magnitude in bits.
        limit_bits: u64,
    },
}

/// A canonical solution to a pair of integer congruences.
///
/// The represented solutions are exactly residue modulo modulus. The
/// residue is in the range 0 <= residue < modulus.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CrtSolution {
    /// Least nonnegative representative of the combined congruence class.
    pub residue: BigInt,
    /// Least common multiple of the input moduli.
    pub modulus: BigInt,
}

/// Returns the least nonnegative residue of value modulo a positive modulus.
pub fn modular_remainder(
    value: &BigInt,
    modulus: &BigInt,
) -> Result<BigInt, ModularArithmeticError> {
    check_bits(
        value,
        ModularArithmeticResource::OperandBits,
        MAX_MODULAR_OPERAND_BITS,
    )?;
    validate_modulus(modulus)?;
    Ok(euclidean_remainder(value, modulus))
}

/// Returns the canonical symmetric representative modulo a positive modulus.
///
/// The result lies in the interval (-modulus / 2, modulus / 2], with the
/// positive representative chosen at the tie for even moduli.
pub fn symmetric_residue(
    value: &BigInt,
    modulus: &BigInt,
) -> Result<BigInt, ModularArithmeticError> {
    let residue = modular_remainder(value, modulus)?;
    if residue > modulus / 2 {
        Ok(residue - modulus)
    } else {
        Ok(residue)
    }
}

/// Returns the multiplicative inverse of value modulo modulus when it exists.
///
/// An inverse exists exactly when gcd(value, modulus) is one. Modulus one is
/// accepted as the trivial congruence class, whose canonical inverse is zero.
pub fn modular_inverse(value: &BigInt, modulus: &BigInt) -> Result<BigInt, ModularArithmeticError> {
    check_bits(
        value,
        ModularArithmeticResource::OperandBits,
        MAX_MODULAR_OPERAND_BITS,
    )?;
    validate_modulus(modulus)?;
    let residue = euclidean_remainder(value, modulus);
    let (gcd, coefficient) = extended_gcd(&residue, modulus);
    if gcd != BigInt::one() {
        return Err(ModularArithmeticError::NonInvertible { gcd });
    }
    Ok(euclidean_remainder(&coefficient, modulus))
}

/// Computes base raised to a signed exponent modulo a positive modulus.
///
/// Negative exponents are defined only when base is invertible modulo modulus.
/// Exponentiation uses repeated squaring and reduces after every multiplication.
pub fn modular_pow(
    base: &BigInt,
    exponent: &BigInt,
    modulus: &BigInt,
) -> Result<BigInt, ModularArithmeticError> {
    check_bits(
        base,
        ModularArithmeticResource::OperandBits,
        MAX_MODULAR_OPERAND_BITS,
    )?;
    check_bits(
        exponent,
        ModularArithmeticResource::ExponentBits,
        MAX_MODULAR_EXPONENT_BITS,
    )?;
    validate_modulus(modulus)?;

    let negative_exponent = exponent.is_negative();
    let mut power = if negative_exponent {
        modular_inverse(base, modulus)?
    } else {
        euclidean_remainder(base, modulus)
    };
    let mut remaining = exponent.abs();
    let mut result = euclidean_remainder(&BigInt::one(), modulus);
    let two = BigInt::from(2_u8);

    while !remaining.is_zero() {
        if &remaining % &two == BigInt::one() {
            result = euclidean_remainder(&(&result * &power), modulus);
        }
        remaining >>= 1_usize;
        if !remaining.is_zero() {
            power = euclidean_remainder(&(&power * &power), modulus);
        }
    }
    Ok(result)
}

/// Combines x = left_residue (mod left_modulus) and
/// x = right_residue (mod right_modulus), including non-coprime moduli.
///
/// The congruences are compatible exactly when their residue difference is
/// divisible by gcd(left_modulus, right_modulus). When compatible, the result
/// is unique modulo the least common multiple of the two moduli.
pub fn chinese_remainder_pair(
    left_residue: &BigInt,
    left_modulus: &BigInt,
    right_residue: &BigInt,
    right_modulus: &BigInt,
) -> Result<CrtSolution, ModularArithmeticError> {
    check_bits(
        left_residue,
        ModularArithmeticResource::OperandBits,
        MAX_MODULAR_OPERAND_BITS,
    )?;
    check_bits(
        right_residue,
        ModularArithmeticResource::OperandBits,
        MAX_MODULAR_OPERAND_BITS,
    )?;
    validate_modulus(left_modulus)?;
    validate_modulus(right_modulus)?;

    let left = euclidean_remainder(left_residue, left_modulus);
    let right = euclidean_remainder(right_residue, right_modulus);
    let gcd = positive_gcd(left_modulus, right_modulus);
    let difference = right - &left;
    if &difference % &gcd != BigInt::zero() {
        return Err(ModularArithmeticError::InconsistentCongruences);
    }

    let reduced_left_modulus = left_modulus / &gcd;
    let reduced_right_modulus = right_modulus / &gcd;
    let combined_modulus = &reduced_left_modulus * right_modulus;
    check_bits(
        &combined_modulus,
        ModularArithmeticResource::CombinedModulusBits,
        MAX_CRT_COMBINED_MODULUS_BITS,
    )?;

    let multiplier = if reduced_right_modulus.is_one() {
        BigInt::zero()
    } else {
        let quotient = difference / &gcd;
        let inverse = modular_inverse(&reduced_left_modulus, &reduced_right_modulus)?;
        euclidean_remainder(&(quotient * inverse), &reduced_right_modulus)
    };
    let residue = euclidean_remainder(&(&left + left_modulus * multiplier), &combined_modulus);

    Ok(CrtSolution {
        residue,
        modulus: combined_modulus,
    })
}

fn validate_modulus(modulus: &BigInt) -> Result<(), ModularArithmeticError> {
    if modulus <= &BigInt::zero() {
        return Err(ModularArithmeticError::NonPositiveModulus);
    }
    check_bits(
        modulus,
        ModularArithmeticResource::ModulusBits,
        MAX_MODULAR_MODULUS_BITS,
    )
}

fn check_bits(
    value: &BigInt,
    resource: ModularArithmeticResource,
    limit_bits: u64,
) -> Result<(), ModularArithmeticError> {
    let actual_bits = value.bits();
    if actual_bits > limit_bits {
        return Err(ModularArithmeticError::ResourceLimitExceeded {
            resource,
            actual_bits,
            limit_bits,
        });
    }
    Ok(())
}

fn euclidean_remainder(value: &BigInt, modulus: &BigInt) -> BigInt {
    let remainder = value % modulus;
    if remainder < BigInt::zero() {
        remainder + modulus
    } else {
        remainder
    }
}

fn positive_gcd(left: &BigInt, right: &BigInt) -> BigInt {
    let mut left = left.clone();
    let mut right = right.clone();
    while !right.is_zero() {
        let remainder = &left % &right;
        left = right;
        right = remainder;
    }
    left
}

fn extended_gcd(left: &BigInt, right: &BigInt) -> (BigInt, BigInt) {
    let mut old_remainder = left.clone();
    let mut remainder = right.clone();
    let mut old_coefficient = BigInt::one();
    let mut coefficient = BigInt::zero();

    while !remainder.is_zero() {
        let quotient = &old_remainder / &remainder;
        let next_remainder = old_remainder - &quotient * &remainder;
        old_remainder = remainder;
        remainder = next_remainder;
        let next_coefficient = old_coefficient - quotient * &coefficient;
        old_coefficient = coefficient;
        coefficient = next_coefficient;
    }
    (old_remainder, old_coefficient)
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_traits::{One, Zero};

    use super::{
        CrtSolution, MAX_CRT_COMBINED_MODULUS_BITS, MAX_MODULAR_EXPONENT_BITS,
        MAX_MODULAR_MODULUS_BITS, MAX_MODULAR_OPERAND_BITS, ModularArithmeticError,
        ModularArithmeticResource, chinese_remainder_pair, modular_inverse, modular_pow,
        modular_remainder, symmetric_residue,
    };

    fn integer(value: i64) -> BigInt {
        BigInt::from(value)
    }

    #[test]
    fn residues_use_nonnegative_and_symmetric_canonical_ranges() {
        assert_eq!(
            modular_remainder(&integer(-14), &integer(5)),
            Ok(integer(1))
        );
        assert_eq!(
            symmetric_residue(&integer(-6), &integer(10)),
            Ok(integer(4))
        );
        assert_eq!(symmetric_residue(&integer(5), &integer(10)), Ok(integer(5)));
        assert_eq!(
            symmetric_residue(&integer(6), &integer(10)),
            Ok(integer(-4))
        );
        assert_eq!(
            symmetric_residue(&integer(-2), &integer(1)),
            Ok(BigInt::zero())
        );
        assert_eq!(
            modular_remainder(&integer(1), &BigInt::zero()),
            Err(ModularArithmeticError::NonPositiveModulus)
        );
        assert_eq!(
            modular_remainder(&integer(1), &integer(-5)),
            Err(ModularArithmeticError::NonPositiveModulus)
        );
    }

    #[test]
    fn modular_inverse_checks_units_and_handles_signed_values() {
        assert_eq!(modular_inverse(&integer(3), &integer(11)), Ok(integer(4)));
        assert_eq!(modular_inverse(&integer(-3), &integer(11)), Ok(integer(7)));
        assert_eq!(modular_inverse(&integer(2), &integer(9)), Ok(integer(5)));
        assert_eq!(
            modular_inverse(&integer(25), &integer(1)),
            Ok(BigInt::zero())
        );
        assert_eq!(
            modular_inverse(&integer(6), &integer(15)),
            Err(ModularArithmeticError::NonInvertible { gcd: integer(3) })
        );
        assert_eq!(
            modular_inverse(&BigInt::zero(), &integer(7)),
            Err(ModularArithmeticError::NonInvertible { gcd: integer(7) })
        );
    }

    #[test]
    fn modular_power_supports_signed_exponents_and_checks_nonunits() {
        assert_eq!(
            modular_pow(&integer(4), &integer(13), &integer(497)),
            Ok(integer(445))
        );
        assert_eq!(
            modular_pow(&integer(3), &integer(-1), &integer(11)),
            Ok(integer(4))
        );
        assert_eq!(
            modular_pow(&integer(3), &integer(-2), &integer(11)),
            Ok(integer(5))
        );
        assert_eq!(
            modular_pow(&integer(2), &integer(-1), &integer(9)),
            Ok(integer(5))
        );
        assert_eq!(
            modular_pow(&integer(0), &integer(0), &integer(7)),
            Ok(BigInt::one())
        );
        assert_eq!(
            modular_pow(&integer(0), &integer(0), &integer(1)),
            Ok(BigInt::zero())
        );
        assert_eq!(
            modular_pow(&integer(2), &integer(-1), &integer(4)),
            Err(ModularArithmeticError::NonInvertible { gcd: integer(2) })
        );
    }

    #[test]
    fn crt_combines_compatible_non_coprime_and_coprime_moduli() {
        assert_eq!(
            chinese_remainder_pair(&integer(2), &integer(6), &integer(8), &integer(9)),
            Ok(CrtSolution {
                residue: integer(8),
                modulus: integer(18),
            })
        );
        assert_eq!(
            chinese_remainder_pair(&integer(2), &integer(3), &integer(3), &integer(5)),
            Ok(CrtSolution {
                residue: integer(8),
                modulus: integer(15),
            })
        );
        assert_eq!(
            chinese_remainder_pair(&integer(-4), &integer(6), &integer(8), &integer(9)),
            Ok(CrtSolution {
                residue: integer(8),
                modulus: integer(18),
            })
        );
        assert_eq!(
            chinese_remainder_pair(&integer(13), &integer(1), &integer(3), &integer(5)),
            Ok(CrtSolution {
                residue: integer(3),
                modulus: integer(5),
            })
        );
        assert_eq!(
            chinese_remainder_pair(&integer(1), &integer(6), &integer(2), &integer(9)),
            Err(ModularArithmeticError::InconsistentCongruences)
        );
    }

    #[test]
    fn crt_matches_brute_force_for_small_signed_residues() {
        for left_modulus in 1_i64..=12 {
            for right_modulus in 1_i64..=12 {
                let gcd = small_gcd(left_modulus, right_modulus);
                let combined_modulus = left_modulus / gcd * right_modulus;
                for left_residue in -3_i64..=3 {
                    for right_residue in -3_i64..=3 {
                        let expected = (0..combined_modulus).find(|candidate| {
                            (*candidate - left_residue) % left_modulus == 0
                                && (*candidate - right_residue) % right_modulus == 0
                        });
                        let actual = chinese_remainder_pair(
                            &integer(left_residue),
                            &integer(left_modulus),
                            &integer(right_residue),
                            &integer(right_modulus),
                        );

                        match expected {
                            Some(residue) => assert_eq!(
                                actual,
                                Ok(CrtSolution {
                                    residue: integer(residue),
                                    modulus: integer(combined_modulus),
                                }),
                                "left={left_residue} mod {left_modulus}, right={right_residue} mod {right_modulus}"
                            ),
                            None => assert_eq!(
                                actual,
                                Err(ModularArithmeticError::InconsistentCongruences),
                                "left={left_residue} mod {left_modulus}, right={right_residue} mod {right_modulus}"
                            ),
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn explicit_bit_limits_reject_oversized_operands_and_exponents() {
        let oversized_operand = BigInt::one() << (MAX_MODULAR_OPERAND_BITS as usize);
        assert!(matches!(
            modular_remainder(&oversized_operand, &integer(7)),
            Err(ModularArithmeticError::ResourceLimitExceeded {
                resource: ModularArithmeticResource::OperandBits,
                ..
            })
        ));

        let oversized_exponent = BigInt::one() << (MAX_MODULAR_EXPONENT_BITS as usize);
        assert!(matches!(
            modular_pow(&integer(2), &oversized_exponent, &integer(7)),
            Err(ModularArithmeticError::ResourceLimitExceeded {
                resource: ModularArithmeticResource::ExponentBits,
                ..
            })
        ));

        let oversized_modulus = BigInt::one() << (MAX_MODULAR_MODULUS_BITS as usize);
        assert!(matches!(
            modular_remainder(&BigInt::zero(), &oversized_modulus),
            Err(ModularArithmeticError::ResourceLimitExceeded {
                resource: ModularArithmeticResource::ModulusBits,
                ..
            })
        ));

        let half_limit_power = BigInt::one() << (MAX_MODULAR_MODULUS_BITS as usize - 1);
        let adjacent_modulus = &half_limit_power + BigInt::one();
        assert!(matches!(
            chinese_remainder_pair(
                &BigInt::zero(),
                &half_limit_power,
                &BigInt::zero(),
                &adjacent_modulus,
            ),
            Err(ModularArithmeticError::ResourceLimitExceeded {
                resource: ModularArithmeticResource::CombinedModulusBits,
                ..
            })
        ));
        assert_eq!(MAX_CRT_COMBINED_MODULUS_BITS, MAX_MODULAR_MODULUS_BITS);
    }

    fn small_gcd(mut left: i64, mut right: i64) -> i64 {
        while right != 0 {
            let remainder = left % right;
            left = right;
            right = remainder;
        }
        left
    }
}
