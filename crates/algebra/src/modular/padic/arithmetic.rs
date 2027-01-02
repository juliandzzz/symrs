//! Absolute precision arithmetic for a probe at λ = p.

use num_bigint::{BigInt, Sign};
use num_traits::{One, Zero};
use symrs_core::check_cancelled;

use crate::MAX_MODULAR_MODULUS_BITS;
use crate::modular::{BlackBoxEvalError, Zp64};

/// The truncated p-adic integers `Z / p^h Z`. Residues are canonical `BigInt`s.
/// Factor powers of λ out of divisors before evaluation: a nonunit at a
/// particular specialization is a pole, not evidence of a Laurent order.
#[derive(Clone, Debug)]
pub struct PadicRing {
    field: Zp64,
    digits: usize,
    modulus: BigInt,
}

/// A probe of `λ^order * residue + O(λ^(order+h))` at λ = p.
/// A zero low digit does not change `order` or the absolute precision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PadicSample {
    pub order: i64,
    pub residue: BigInt,
}

impl PadicRing {
    /// Constructs the ring for `digits > 0` within the modular bit range.
    pub fn new(field: Zp64, digits: usize) -> Result<Self, BlackBoxEvalError> {
        check_cancelled()?;
        let prime = field.characteristic();
        let bits = u64::from(prime.ilog2() + 1);
        let width = u64::try_from(digits).map_err(|_| BlackBoxEvalError::InvalidOutput)?;
        if digits == 0 || width > MAX_MODULAR_MODULUS_BITS / bits {
            return Err(BlackBoxEvalError::InvalidOutput);
        }
        let modulus = num_traits::pow(BigInt::from(prime), digits);
        Ok(Self {
            field,
            digits,
            modulus,
        })
    }

    /// Value of the expansion parameter λ at this probe.
    #[must_use]
    pub const fn prime(&self) -> u64 {
        self.field.characteristic()
    }

    /// Truncation modulus `p^h`.
    #[must_use]
    pub const fn modulus(&self) -> &BigInt {
        &self.modulus
    }

    #[must_use]
    pub fn reduce(&self, value: &BigInt) -> BigInt {
        let mut residue = value % &self.modulus;
        if residue.sign() == Sign::Minus {
            residue += &self.modulus;
        }
        residue
    }

    #[must_use]
    pub fn add(&self, lhs: &BigInt, rhs: &BigInt) -> BigInt {
        self.reduce(&(lhs + rhs))
    }

    #[must_use]
    pub fn sub(&self, lhs: &BigInt, rhs: &BigInt) -> BigInt {
        self.reduce(&(lhs - rhs))
    }

    #[must_use]
    pub fn mul(&self, lhs: &BigInt, rhs: &BigInt) -> BigInt {
        self.reduce(&(lhs * rhs))
    }

    /// Invert a unit by Newton lifting from a single machine-word digit.
    pub fn inverse(&self, value: &BigInt) -> Result<BigInt, BlackBoxEvalError> {
        let first = self
            .field
            .inv(self.field.reduce_bigint(value))
            .ok_or(BlackBoxEvalError::Pole)?;
        let mut inverse = BigInt::from(first);
        let mut correct = 1usize;
        while correct < self.digits {
            check_cancelled()?;
            // 1 - a x(2 - a x) = (1 - a x)^2.
            inverse = self.mul(&inverse, &(2 - self.mul(value, &inverse)));
            correct = correct.saturating_mul(2);
        }
        Ok(inverse)
    }

    /// Divide by a unit without losing precision. Nonunits give `Pole`.
    pub fn div(&self, lhs: &BigInt, rhs: &BigInt) -> Result<BigInt, BlackBoxEvalError> {
        Ok(self.mul(lhs, &self.inverse(rhs)?))
    }

    /// Probe `λ^order * numerator / denominator` with the pole factored out.
    pub fn sample(
        &self,
        order: i64,
        numerator: &BigInt,
        denominator: &BigInt,
    ) -> Result<PadicSample, BlackBoxEvalError> {
        Ok(PadicSample {
            order,
            residue: self.div(numerator, denominator)?,
        })
    }

    pub(super) fn align(
        &self,
        sample: PadicSample,
        start: i64,
    ) -> Result<BigInt, BlackBoxEvalError> {
        if sample.order < start
            || sample.residue.sign() == Sign::Minus
            || sample.residue >= self.modulus
        {
            return Err(BlackBoxEvalError::InvalidOutput);
        }
        let offset = sample.order.abs_diff(start);
        if offset == 0 {
            return Ok(sample.residue);
        }
        match usize::try_from(offset) {
            Ok(shift) if shift < self.digits => Ok(self.mul(
                &sample.residue,
                &num_traits::pow(BigInt::from(self.prime()), shift),
            )),
            _ => Ok(BigInt::zero()),
        }
    }

    pub(super) fn power(&self, x: u64, mut exponent: u32) -> BigInt {
        let mut base = BigInt::from(x);
        let mut result = BigInt::one();
        while exponent > 0 {
            if exponent & 1 == 1 {
                result = self.mul(&result, &base);
            }
            exponent >>= 1;
            if exponent != 0 {
                base = self.mul(&base, &base);
            }
        }
        result
    }
}
