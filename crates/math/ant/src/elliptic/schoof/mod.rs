//! Bounded exact Schoof counting for short Weierstrass curves over prime fields.

mod division_polynomials;
mod torsion;

use num_bigint::BigInt;
use num_traits::ToPrimitive;
use symrs_algebra::modular::crt_bigint;
use symrs_algebra::modular::finite_field::{
    FiniteFieldError, FiniteFieldPolynomial as Poly, PrimeField,
};
use symrs_algebra::modular::modular_arithmetic::symmetric_residue;

use crate::{AntError, Result};

use division_polynomials::odd_division_polynomial;
use torsion::{trace_parity, trace_residue};

const MAX_AUXILIARY_PRIME: u8 = 13;
const AUXILIARY_PRIMES: [u8; 6] = [2, 3, 5, 7, 11, MAX_AUXILIARY_PRIME];

/// Bounds the auxiliary primes used to reconstruct the trace.
#[derive(Clone, Copy, Debug)]
pub struct SchoofLimits {
    max_auxiliary_prime: u8,
}

impl Default for SchoofLimits {
    fn default() -> Self {
        Self {
            max_auxiliary_prime: MAX_AUXILIARY_PRIME,
        }
    }
}

impl SchoofLimits {
    /// Sets the largest allowed auxiliary prime; caps above 13 are unsupported.
    #[must_use]
    pub const fn with_max_auxiliary_prime(mut self, max: u8) -> Self {
        self.max_auxiliary_prime = max;
        self
    }
}

/// A nonsingular curve `y² = x³ + ax + b` over a prime field of characteristic greater than 3.
#[derive(Clone, Copy, Debug)]
pub struct SchoofCurve {
    field: PrimeField,
    a: u64,
    b: u64,
}

impl SchoofCurve {
    /// Constructs a curve, reducing the unsigned coefficient representatives modulo `prime`.
    ///
    /// # Errors
    /// Rejects a nonprime modulus, unsupported characteristic, or singular equation.
    pub fn new(prime: u64, a: u64, b: u64) -> Result<Self> {
        let field = PrimeField::new(prime).map_err(field_error)?;
        if prime <= 3 {
            return Err(AntError::Unsupported(
                "short Schoof curves require characteristic greater than 3",
            ));
        }
        let a = field.normalize(a);
        let b = field.normalize(b);
        let discriminant_factor = field.add(
            field.multiply(4, field.pow(a, 3)),
            field.multiply(27, field.pow(b, 2)),
        );
        if discriminant_factor == 0 {
            return Err(AntError::InvalidInput(
                "singular short Weierstrass equation",
            ));
        }
        Ok(Self { field, a, b })
    }

    /// Computes the exact Frobenius trace `p + 1 - #E(F_p)` by Schoof’s algorithm.
    ///
    /// # Errors
    /// Returns [`AntError::ResourceLimit`] if the cap exceeds 13 or the permitted auxiliary
    /// primes do not span the Hasse interval. Returns [`AntError::Arithmetic`] on an
    /// arithmetic inconsistency.
    pub fn frobenius_trace(&self, limits: SchoofLimits) -> Result<i128> {
        let p = self.field.characteristic();
        // Taking the integer square root of 4p gives the exact integral Hasse bound.
        let bound = (4 * u128::from(p)).isqrt() as i128;
        let primes = reconstruction_primes(p, bound, limits)?;
        let rhs =
            Poly::from_coefficients(self.field, &[self.b, self.a, 0, 1]).map_err(field_error)?;
        let mut congruences = Vec::with_capacity(primes.len());
        for ell in primes {
            let residue = if ell == 2 {
                trace_parity(&rhs).map_err(field_error)?
            } else {
                let modulus =
                    odd_division_polynomial(self.a, self.b, &rhs, ell).map_err(field_error)?;
                trace_residue(self.a, &rhs, modulus, ell).map_err(field_error)?
            };
            congruences.push((BigInt::from(residue), BigInt::from(ell)));
        }
        let (residue, modulus) =
            crt_bigint(&congruences).ok_or(AntError::Arithmetic("Schoof CRT merge"))?;
        let trace = symmetric_residue(&residue, &modulus)
            .map_err(|_| AntError::Arithmetic("Schoof centered CRT representative"))?
            .to_i128()
            .filter(|t| (-bound..=bound).contains(t))
            .ok_or(AntError::Arithmetic(
                "Schoof trace outside the Hasse interval",
            ))?;
        Ok(trace)
    }

    /// Counts all points over the prime field, including the point at infinity.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::frobenius_trace`].
    pub fn count_points(&self, limits: SchoofLimits) -> Result<u128> {
        let trace = self.frobenius_trace(limits)?;
        u128::try_from(i128::from(self.field.characteristic()) + 1 - trace)
            .map_err(|_| AntError::Arithmetic("negative Schoof point count"))
    }
}

fn reconstruction_primes(p: u64, bound: i128, limits: SchoofLimits) -> Result<Vec<u8>> {
    if limits.max_auxiliary_prime > MAX_AUXILIARY_PRIME {
        return Err(AntError::ResourceLimit("Schoof auxiliary primes above 13"));
    }
    let mut primes = Vec::with_capacity(AUXILIARY_PRIMES.len());
    let mut span = 1;
    for ell in AUXILIARY_PRIMES
        .into_iter()
        .take_while(|&ell| ell <= limits.max_auxiliary_prime)
    {
        if p == u64::from(ell) {
            continue;
        }
        primes.push(ell);
        span *= i128::from(ell);
        if span > 2 * bound {
            return Ok(primes);
        }
    }
    Err(AntError::ResourceLimit(
        "Schoof CRT span does not cover the Hasse interval",
    ))
}

fn field_error(error: FiniteFieldError) -> AntError {
    match error {
        FiniteFieldError::InvalidModulus { modulus } => AntError::NotPrime(modulus),
        FiniteFieldError::UnsupportedModulus { .. } => {
            AntError::ResourceLimit("Schoof prime-field characteristic")
        }
        FiniteFieldError::PolynomialDegreeLimit { .. } => {
            AntError::ResourceLimit("Schoof finite-field polynomial degree")
        }
        FiniteFieldError::InvariantViolation(message) => AntError::Arithmetic(message),
        _ => AntError::Arithmetic("Schoof finite-field polynomial operation"),
    }
}

#[cfg(test)]
mod tests;
