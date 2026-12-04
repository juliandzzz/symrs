//! Powers, square roots, and convergent scalar p-adic series.

use num_bigint::BigInt;
use num_traits::{One, Zero};
use symrs_algebra::ntheory::sqrt_mod;

use super::hensel::lift_convergent_root;
use super::{Padic, exponent, remove_prime, unit_inverse};
use crate::{AntError, Result};

const MAX_REQUESTED_DIGITS: u32 = 4096;

impl Padic {
    /// Raises this ball to an integer power, retaining at most `digits` significant digits.
    /// The zero-th power of any input is 1, rounded to the requested digits.
    ///
    /// # Errors
    ///
    /// Rejects negative powers of balls containing zero, exponent overflow, and
    /// requests above the 4096-digit work bound.
    pub fn pow(&self, power: i64, digits: u32) -> Result<Self> {
        check_requested_digits(digits)?;
        if power == 0 {
            return Self::from_scaled(self.prime, BigInt::one(), 0, digits);
        }
        if power < 0 {
            self.nonzero()?;
        }
        let Some(ball) = &self.finite else {
            return Ok(self.clone());
        };
        let offset = exponent(i128::from(ball.offset) * i128::from(power))?;
        if ball.unit.is_zero() {
            return Self::from_scaled(self.prime, BigInt::ZERO, offset, 0);
        }
        let prime = BigInt::from(self.prime);
        let power_magnitude = BigInt::from(power.unsigned_abs());
        let (gain, _) = remove_prime(power_magnitude.clone(), &prime);
        let available = u64::from(ball.digits())
            + gain
            + u64::from(self.prime == 2 && ball.digits() == 1 && gain > 0);
        let digits =
            u32::try_from(u64::from(digits).min(available)).expect("bounded by requested digits");
        let modulus = prime.pow(digits);
        let unit = ball.unit.modpow(&power_magnitude, &modulus);
        let unit = if power < 0 {
            unit_inverse(&unit, &modulus)
        } else {
            unit
        };
        Self::from_scaled(self.prime, unit, offset, digits)
    }

    /// Returns one square-root branch at the precision justified by this ball.
    /// Odd primes use the smaller unit root modulo `p`. At `p=2` the unit
    /// root is `1 mod 4` and one relative digit is lost.
    ///
    /// # Errors
    ///
    /// Rejects certified nonsquares (including odd valuations) and inputs whose
    /// precision does not establish a square-root branch.
    pub fn sqrt(&self) -> Result<Self> {
        let Some(ball) = &self.finite else {
            return Ok(self.clone());
        };
        if ball.unit.is_zero() {
            return Err(AntError::InvalidInput(
                "insufficient precision to decide p-adic square root",
            ));
        }
        if ball.offset % 2 != 0 {
            return Err(AntError::InvalidInput(
                "odd p-adic valuation has no square root",
            ));
        }
        let prime = BigInt::from(self.prime);
        let digits = ball.digits();
        let (seed, order) = if self.prime == 2 {
            if digits < 3 {
                return Err(AntError::InvalidInput(
                    "2-adic square root requires three unit digits",
                ));
            }
            if (&ball.unit % 8_u32) != BigInt::one() {
                return Err(AntError::InvalidInput(
                    "2-adic square-root unit must be 1 modulo 8",
                ));
            }
            (BigInt::one(), 1)
        } else {
            let seed = sqrt_mod(ball.unit.magnitude(), prime.magnitude()).ok_or(
                AntError::InvalidInput("p-adic unit has no square root modulo p"),
            )?;
            (BigInt::from(seed), 0)
        };
        let polynomial = [-&ball.unit, BigInt::ZERO, BigInt::one()];
        let digits = digits - order;
        let root = lift_convergent_root(&polynomial, &seed, &prime, digits, order);
        Self::from_scaled(self.prime, root, ball.offset / 2, digits)
    }

    /// Evaluates the p-adic exponential to absolute precision `digits`.
    /// The whole input ball must lie in the convergence domain
    /// `v_p(x) > 1/(p-1)`, and finite input precision cannot be increased.
    ///
    /// # Errors
    ///
    /// Rejects nonconvergent or insufficiently known inputs and requests above
    /// the 4096-digit work bound.
    pub fn exp(&self, digits: u32) -> Result<Self> {
        check_requested_digits(digits)?;
        let Some(ball) = &self.finite else {
            return Self::from_scaled(self.prime, BigInt::one(), 0, digits);
        };
        let minimum = if self.prime == 2 { 2 } else { 1 };
        if ball.offset < minimum {
            return Err(AntError::InvalidInput(
                "p-adic exponential requires v_p(x) > 1/(p-1)",
            ));
        }
        if i64::from(digits) > ball.precision {
            return Err(AntError::InvalidInput(
                "insufficient precision for p-adic exponential",
            ));
        }
        let value = if ball.offset >= i64::from(digits) {
            BigInt::one()
        } else {
            exp_series(&ball.unit, ball.offset, self.prime, digits)
        };
        Self::from_scaled(self.prime, value, 0, digits)
    }

    /// Evaluates the p-adic logarithm on the ball `v_p(x-1) > 0`.
    /// At `p=2` the sign is removed before evaluating on `1 + 4 Z_2`;
    /// an input known only to be odd gives `O(2^2)`.
    ///
    /// # Errors
    ///
    /// Rejects inputs that are not certified to lie in the convergence domain.
    pub fn log(&self) -> Result<Self> {
        let Some(ball) = self
            .finite
            .as_ref()
            .filter(|ball| ball.offset == 0 && !ball.unit.is_zero())
        else {
            return Err(AntError::InvalidInput(
                "p-adic logarithm requires a known unit congruent to 1 modulo p",
            ));
        };
        let prime = BigInt::from(self.prime);
        if (&ball.unit % &prime) != BigInt::one() {
            return Err(AntError::InvalidInput(
                "p-adic logarithm requires v_p(x-1) > 0",
            ));
        }
        let digits = ball.digits();
        if self.prime == 2 && digits == 1 {
            return Self::from_scaled(self.prime, BigInt::ZERO, 2, 0);
        }
        let normalized = if self.prime == 2 && (&ball.unit % 4_u32) != BigInt::one() {
            -&ball.unit - 1_u32
        } else {
            &ball.unit - 1_u32
        };
        let value = if normalized.is_zero() {
            BigInt::ZERO
        } else {
            let (order, unit) = remove_prime(normalized, &prime);
            log_series(&unit, order, self.prime, digits)
        };
        Self::from_scaled(self.prime, value, 0, digits)
    }
}

fn check_requested_digits(digits: u32) -> Result<()> {
    if digits > MAX_REQUESTED_DIGITS {
        return Err(AntError::ResourceLimit(
            "p-adic scalar function digit limit",
        ));
    }
    Ok(())
}

fn exp_series(unit: &BigInt, order: i64, p: u64, digits: u32) -> BigInt {
    let prime = BigInt::from(p);
    let modulus = prime.pow(digits);
    // v_p(n!) <= n/(p-1), so all terms from this index onward vanish modulo p^digits.
    let slope_scale = i128::from(p - 1);
    let slope = i128::from(order) * slope_scale - 1;
    let stop = (i128::from(digits) * slope_scale + slope - 1) / slope;
    let stop = u64::try_from(stop).expect("first omitted index is at most twice the digit count");
    let mut term_unit = BigInt::one();
    let mut term_order = 0_i128;
    let mut sum = BigInt::one();
    for index in 1..stop {
        let (denominator_order, denominator_unit) = remove_prime(BigInt::from(index), &prime);
        term_unit = term_unit * unit * unit_inverse(&denominator_unit, &modulus) % &modulus;
        term_order += i128::from(order) - i128::from(denominator_order);
        if term_order < i128::from(digits) {
            let shift =
                u32::try_from(term_order).expect("convergent exponential has integral terms");
            sum = (sum + &term_unit * prime.pow(shift)) % &modulus;
        }
    }
    sum
}

fn log_series(unit: &BigInt, order: u64, p: u64, digits: u32) -> BigInt {
    let prime = BigInt::from(p);
    let modulus = prime.pow(digits);
    let mut power = BigInt::one();
    let mut sum = BigInt::ZERO;
    for index in 1_u64.. {
        let numerator_order = u128::from(index) * u128::from(order);
        // The lower bound n*v_p(x-1) - floor(log_p n) never decreases.
        if numerator_order - u128::from(index.ilog(p)) >= u128::from(digits) {
            break;
        }
        power = power * unit % &modulus;
        let (denominator_order, denominator_unit) = remove_prime(BigInt::from(index), &prime);
        let term_order = numerator_order - u128::from(denominator_order);
        if term_order < u128::from(digits) {
            let shift = u32::try_from(term_order).expect("term is below the digit limit");
            let term = &power * unit_inverse(&denominator_unit, &modulus) * prime.pow(shift);
            sum = if index % 2 == 0 {
                sum - term
            } else {
                sum + term
            } % &modulus;
        }
    }
    sum
}

#[cfg(test)]
mod tests;
