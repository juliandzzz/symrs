//! Certified hypergeometric sums and complete elliptic integrals.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};

use super::dyadic::GUARD_BITS;
use super::dyadic::working_precision;
use super::{ComplexBall, Error, RealBall, Result, max_precision, min_precision};

mod elliptic;
mod hypergeometric;

impl ComplexBall {
    /// Entire error function `2z/√π · ₁F₁(1/2; 3/2; −z²)`.
    pub fn erf(&self) -> Result<Self> {
        self.error_series(self.square().neg())
    }

    /// Complementary error function `1 − erf(z)`.
    pub fn erfc(&self) -> Result<Self> {
        Ok(Self::one(self.precision()).sub(&self.erf()?))
    }

    /// Imaginary error function `−i erf(i z)`.
    pub fn erfi(&self) -> Result<Self> {
        self.error_series(self.square())
    }

    fn error_series(&self, argument: Self) -> Result<Self> {
        let p = self.precision();
        let half = Self::one(p).divided_by(2)?;
        let three_halves = half.translated(1);
        let series = argument.hypergeometric_pfq(&[half], &[three_halves])?;
        self.add(self)
            .mul(&series)
            .div(&Self::from_real(RealBall::pi(p)?.sqrt()?))
    }

    /// Encloses the Bessel function `J_order(self)` of the first kind.
    ///
    /// Integer orders are entire in `self`, with `J_{-n} = (-1)^n J_n`.
    /// Other orders use the principal logarithm (argument in `(-π, π]`).
    ///
    /// # Errors
    /// Returns an error on cancellation, arithmetic overflow, or if the
    /// power, gamma factor or hypergeometric denominator cannot be certified.
    /// Boxes containing zero require an integer order, apart from the exact
    /// value `J_order(0) = 0` for orders with strictly positive real part.
    pub fn bessel_j(&self, order: &Self) -> Result<Self> {
        symrs_core::check_cancelled()?;
        let p = max_precision(self.precision(), order.precision());
        let integer = order.exact_integer();
        if self.is_zero() && (integer.is_some() || order.real().is_strictly_positive()) {
            return Ok(if order.is_zero() {
                Self::one(p)
            } else {
                Self::zero(p)
            });
        }
        // The absolute sum for integer orders is bounded by exp(|z|).
        // Guard also against cancellation for non-dyadic z rounded below.
        let size = self.abs().upper().ceil().to_integer();
        let growth = size.to_u32().map_or(0, |n| 2 * u64::from(n));
        let work = working_precision(p, growth, &BigRational::one());
        let half_z = self.lifted(work).divided_by(2)?;
        let (factor, lower) = if let Some(n) = integer {
            let magnitude = n.magnitude().to_u32().ok_or(Error::Limit("Bessel order"))?;
            let lower = Self::from_real(RealBall::from_integer(n.abs() + 1, work));
            let factorial = lower.gamma()?;
            let mut factor = half_z.checked_pow_u32(magnitude)?.div(&factorial)?;
            if n.is_negative() && !magnitude.is_multiple_of(2) {
                factor = factor.neg();
            }
            (factor, lower)
        } else {
            let nu = order.lifted(work);
            let lower = nu.translated(1);
            let power = nu.mul(&half_z.ln()?).exp()?;
            (power.div(&lower.gamma()?)?, lower)
        };
        let series = half_z.square().neg().hypergeometric_pfq(&[], &[lower])?;
        Ok(factor.mul(&series).rounded(p))
    }

    pub(super) fn exact_integer(&self) -> Option<&BigInt> {
        if !self.is_real() {
            return None;
        }
        self.real().exact_integer()
    }
}

#[cfg(test)]
mod tests;
