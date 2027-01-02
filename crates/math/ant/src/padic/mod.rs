//! Certified finite-precision arithmetic and lifting over the p-adic numbers.

mod hensel;
mod newton;
mod series;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::modular::finite_field::{FiniteFieldError, PrimeField};
use symrs_algebra::ntheory::mod_inverse;

pub use newton::{NewtonPolygon, NewtonSegment};

use crate::{AntError, Result};

/// Work limits for constructing approximations and lifting polynomials.
#[derive(Clone, Copy, Debug)]
pub struct PadicLimits {
    max_digits: u32,
    max_degree: usize,
    max_coefficient_bits: u64,
}

impl Default for PadicLimits {
    fn default() -> Self {
        Self {
            max_digits: 256,
            max_degree: 64,
            max_coefficient_bits: 16_384,
        }
    }
}

impl PadicLimits {
    /// Sets the maximum number of digits in a construction or a lifting modulus.
    #[must_use]
    pub const fn with_max_digits(mut self, max_digits: u32) -> Self {
        self.max_digits = max_digits;
        self
    }

    /// Sets the maximum polynomial degree; Hensel factor lifting also has a kernel bound.
    #[must_use]
    pub const fn with_max_degree(mut self, max_degree: usize) -> Self {
        self.max_degree = max_degree;
        self
    }

    /// Sets the maximum bit length of each integer input.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, max_coefficient_bits: u64) -> Self {
        self.max_coefficient_bits = max_coefficient_bits;
        self
    }
}

/// A p-adic field with a deterministically checked prime and construction limits.
#[derive(Clone, Copy, Debug)]
pub struct PadicField {
    residue_field: PrimeField,
    limits: PadicLimits,
}

impl PadicField {
    /// Checks the prime and uses the default work limits.
    ///
    /// # Errors
    ///
    /// Rejects composites and primes beyond the algebra residue-field kernel bound.
    pub fn new(prime: u64) -> Result<Self> {
        Self::with_limits(prime, PadicLimits::default())
    }

    /// Checks the prime and applies the supplied work limits.
    ///
    /// # Errors
    ///
    /// Rejects composites and primes beyond the algebra residue-field kernel bound.
    pub fn with_limits(prime: u64, limits: PadicLimits) -> Result<Self> {
        Ok(Self {
            residue_field: PrimeField::new(prime).map_err(residue_error)?,
            limits,
        })
    }

    /// Returns the field prime.
    #[must_use]
    pub const fn prime(self) -> u64 {
        self.residue_field.characteristic()
    }

    /// Constructs the ball `p^offset * residue + O(p^(offset + digits))`.
    ///
    /// A zero residue denotes a ball, not exact zero. A nonunit may leave fewer
    /// than `digits` significant digits after normalization.
    ///
    /// # Errors
    ///
    /// Fails if an input exceeds the work limits or the absolute precision overflows.
    pub fn residue_ball(self, residue: &BigInt, offset: i64, digits: u32) -> Result<Padic> {
        self.check_digits(digits)?;
        self.check_integer(residue)?;
        Padic::from_scaled(self.prime(), residue.clone(), offset, digits)
    }

    /// Rounds an exact rational to `digits` significant p-adic digits.
    ///
    /// The precision exponent for a nonzero rational of valuation `v` is
    /// `v + digits`; with zero digits only the lower valuation bound survives.
    /// An exactly zero rational is retained as exact zero.
    ///
    /// # Errors
    ///
    /// Fails if an input exceeds the work limits or an exponent overflows.
    pub fn approximate_rational(self, value: &BigRational, digits: u32) -> Result<Padic> {
        self.check_digits(digits)?;
        self.check_integer(value.numer())?;
        self.check_integer(value.denom())?;
        if value.is_zero() {
            return Ok(Padic {
                prime: self.prime(),
                finite: None,
            });
        }
        let prime = BigInt::from(self.prime());
        let (num_val, numerator) = remove_prime(value.numer().clone(), &prime);
        let (den_val, denominator) = remove_prime(value.denom().clone(), &prime);
        let offset = exponent(i128::from(num_val) - i128::from(den_val))?;
        let inverse = unit_inverse(&denominator, &prime.pow(digits));
        Padic::from_scaled(self.prime(), numerator * inverse, offset, digits)
    }

    fn check_digits(self, digits: u32) -> Result<()> {
        if digits > self.limits.max_digits {
            return Err(AntError::ResourceLimit("p-adic digit limit"));
        }
        Ok(())
    }

    fn check_integer(self, value: &BigInt) -> Result<()> {
        if value.bits() > self.limits.max_coefficient_bits {
            return Err(AntError::ResourceLimit("p-adic integer bit limit"));
        }
        Ok(())
    }

    fn polynomial(self, coefficients: &[BigInt]) -> Result<&[BigInt]> {
        if coefficients.len().saturating_sub(1) > self.limits.max_degree {
            return Err(AntError::ResourceLimit("p-adic polynomial degree limit"));
        }
        for value in coefficients {
            self.check_integer(value)?;
        }
        let degree = coefficients
            .iter()
            .rposition(|value| !value.is_zero())
            .ok_or(AntError::InvalidInput("zero p-adic polynomial"))?;
        Ok(&coefficients[..=degree])
    }
}

/// The valuation information justified by a p-adic approximation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PadicValuation {
    /// All elements of the ball have this valuation.
    Exact(i64),
    /// Only a lower bound is known; zero is among the possible values.
    AtLeast(i64),
    /// The value is known to be exactly zero.
    Infinity,
}

/// Exact zero or a finite p-adic ball. Equality compares balls, not underlying values.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Padic {
    prime: u64,
    finite: Option<FiniteBall>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct FiniteBall {
    offset: i64,
    precision: i64,
    unit: BigInt,
}

impl Padic {
    /// Returns the field prime.
    #[must_use]
    pub const fn prime(&self) -> u64 {
        self.prime
    }

    /// Returns the absolute precision exponent `N` in `O(p^N)`, or `None` for exact zero.
    #[must_use]
    pub fn precision(&self) -> Option<i64> {
        self.finite.as_ref().map(|ball| ball.precision)
    }

    /// Distinguishes a certified valuation from an unresolved zero residue and exact zero.
    #[must_use]
    pub fn valuation(&self) -> PadicValuation {
        match &self.finite {
            None => PadicValuation::Infinity,
            Some(ball) if ball.unit.is_zero() => PadicValuation::AtLeast(ball.precision),
            Some(ball) => PadicValuation::Exact(ball.offset),
        }
    }

    /// Returns the canonical unit in `[1, p^(N-v))` when valuation `v` is known.
    #[must_use]
    pub fn unit_residue(&self) -> Option<&BigInt> {
        self.finite
            .as_ref()
            .map(|ball| &ball.unit)
            .filter(|unit| !unit.is_zero())
    }

    /// Drops information to the specified absolute precision.
    ///
    /// # Errors
    ///
    /// Rejects attempts to increase an existing finite precision.
    pub fn truncate(&self, precision: i64) -> Result<Self> {
        match &self.finite {
            Some(ball) if precision > ball.precision => {
                Err(AntError::InvalidInput("cannot increase p-adic precision"))
            }
            Some(ball) if precision > ball.offset => Self::from_scaled(
                self.prime,
                ball.unit.clone(),
                ball.offset,
                digits_between(ball.offset, precision),
            ),
            _ => Self::from_scaled(self.prime, BigInt::ZERO, precision, 0),
        }
    }

    /// Adds two independently specified balls.
    ///
    /// # Errors
    ///
    /// Rejects operands with different primes.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.combine(rhs, false)
    }

    /// Subtracts two independently specified balls; cancellation need not be exact zero.
    ///
    /// # Errors
    ///
    /// Rejects operands with different primes.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.combine(rhs, true)
    }

    /// Multiplies two balls, propagating the absolute precision using their valuations.
    ///
    /// # Errors
    ///
    /// Rejects different primes and exponents that overflow.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.check_prime(rhs)?;
        let (Some(a), Some(b)) = (&self.finite, &rhs.finite) else {
            return Ok(Self {
                prime: self.prime,
                finite: None,
            });
        };
        let offset = exponent(i128::from(a.offset) + i128::from(b.offset))?;
        Self::from_scaled(
            self.prime,
            &a.unit * &b.unit,
            offset,
            a.digits().min(b.digits()),
        )
    }

    /// Inverts a ball whose valuation is certified.
    ///
    /// # Errors
    ///
    /// Rejects exact zero, an unresolved denominator, and exponents that overflow.
    pub fn inverse(&self) -> Result<Self> {
        let ball = self.nonzero()?;
        let offset = exponent(-i128::from(ball.offset))?;
        let modulus = BigInt::from(self.prime).pow(ball.digits());
        Self::from_scaled(
            self.prime,
            unit_inverse(&ball.unit, &modulus),
            offset,
            ball.digits(),
        )
    }

    /// Divides by a ball whose valuation is certified.
    ///
    /// # Errors
    ///
    /// Rejects different primes, exact or unresolved zero denominators, and exponent overflow.
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        self.check_prime(rhs)?;
        let b = rhs.nonzero()?;
        let Some(a) = &self.finite else {
            return Ok(self.clone());
        };
        let offset = exponent(i128::from(a.offset) - i128::from(b.offset))?;
        let digits = a.digits().min(b.digits());
        let modulus = BigInt::from(self.prime).pow(digits);
        Self::from_scaled(
            self.prime,
            &a.unit * unit_inverse(&b.unit, &modulus),
            offset,
            digits,
        )
    }

    fn combine(&self, rhs: &Self, subtract: bool) -> Result<Self> {
        self.check_prime(rhs)?;
        let Some(b) = &rhs.finite else {
            return Ok(self.clone());
        };
        let Some(a) = &self.finite else {
            return if subtract {
                Self::from_scaled(self.prime, -&b.unit, b.offset, b.digits())
            } else {
                Ok(rhs.clone())
            };
        };
        let offset = a.offset.min(b.offset);
        let precision = a.precision.min(b.precision);
        let prime = BigInt::from(self.prime);
        let left = a.align(&prime, offset, precision);
        let right = b.align(&prime, offset, precision);
        let sum = if subtract { left - right } else { left + right };
        Self::from_scaled(self.prime, sum, offset, digits_between(offset, precision))
    }

    fn nonzero(&self) -> Result<&FiniteBall> {
        match &self.finite {
            None => Err(AntError::Arithmetic("division by exact p-adic zero")),
            Some(ball) if ball.unit.is_zero() => Err(AntError::InvalidInput(
                "insufficient precision to invert a p-adic zero residue",
            )),
            Some(ball) => Ok(ball),
        }
    }

    fn check_prime(&self, rhs: &Self) -> Result<()> {
        if self.prime != rhs.prime {
            return Err(AntError::InvalidInput("p-adic field primes differ"));
        }
        Ok(())
    }

    fn from_scaled(prime: u64, value: BigInt, offset: i64, digits: u32) -> Result<Self> {
        let precision = exponent(i128::from(offset) + i128::from(digits))?;
        let prime_big = BigInt::from(prime);
        // For p >= 2, a nonnegative value below 2^digits already lies in [0, p^digits).
        let residue = if !value.is_negative() && value.bits() <= u64::from(digits) {
            value
        } else {
            canonical(value, &prime_big.pow(digits))
        };
        let finite = if residue.is_zero() {
            FiniteBall {
                offset: precision,
                precision,
                unit: residue,
            }
        } else {
            let (shift, unit) = remove_prime(residue, &prime_big);
            // The shift is less than `digits` because the canonical residue is nonzero.
            FiniteBall {
                offset: offset + i64::try_from(shift).expect("shift fits in u32"),
                precision,
                unit,
            }
        };
        Ok(Self {
            prime,
            finite: Some(finite),
        })
    }
}

impl FiniteBall {
    fn digits(&self) -> u32 {
        digits_between(self.offset, self.precision)
    }

    fn align(&self, prime: &BigInt, offset: i64, precision: i64) -> BigInt {
        if self.offset >= precision {
            return BigInt::ZERO;
        }
        &self.unit * prime.pow(digits_between(offset, self.offset))
    }
}

fn digits_between(offset: i64, precision: i64) -> u32 {
    u32::try_from(precision - offset).expect("precision interval is bounded by the stored digits")
}

fn exponent(value: i128) -> Result<i64> {
    i64::try_from(value).map_err(|_| AntError::ResourceLimit("p-adic exponent range"))
}

fn canonical(value: BigInt, modulus: &BigInt) -> BigInt {
    let remainder = value % modulus;
    if remainder.is_negative() {
        remainder + modulus
    } else {
        remainder
    }
}

fn remove_prime(mut nonzero: BigInt, prime: &BigInt) -> (u64, BigInt) {
    debug_assert!(!nonzero.is_zero());
    let mut valuation = 0;
    while (&nonzero % prime).is_zero() {
        nonzero /= prime;
        valuation += 1;
    }
    (valuation, nonzero)
}

fn unit_inverse(unit: &BigInt, modulus: &BigInt) -> BigInt {
    mod_inverse(unit, modulus).expect("p-adic unit is coprime to a power of p")
}

fn residue_error(error: FiniteFieldError) -> AntError {
    match error {
        FiniteFieldError::Cancelled(reason) => AntError::Cancelled(reason),
        FiniteFieldError::InvalidModulus { modulus } => AntError::NotPrime(modulus),
        FiniteFieldError::UnsupportedModulus { .. } => {
            AntError::Unsupported("p-adic residue-field prime exceeds kernel bound")
        }
        FiniteFieldError::PolynomialDegreeLimit { .. } => {
            AntError::ResourceLimit("p-adic residue polynomial degree exceeds kernel bound")
        }
        _ => AntError::Arithmetic("p-adic residue-field polynomial operation failed"),
    }
}

#[cfg(test)]
mod tests;
