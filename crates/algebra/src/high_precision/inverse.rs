//! Principal real inverses at the stored binary scale.

use num_bigint::BigInt;
use num_traits::One;

use super::{GUARD_BITS, HighPrecisionError, HighPrecisionReal, rounded_integer_sqrt};

impl HighPrecisionReal {
    /// Principal inverse sine in `[-π/2, π/2]`.
    ///
    /// # Errors
    /// Rejects inputs outside `[-1, 1]` and propagates cancellation.
    pub fn asin(&self) -> Result<Self, HighPrecisionError> {
        let (x, complement) = self.unit_circle()?;
        x.atan2(&complement)?.at_bits(self.precision)
    }

    /// Principal inverse cosine in `[0, π]`.
    ///
    /// # Errors
    /// Rejects inputs outside `[-1, 1]` and propagates cancellation.
    pub fn acos(&self) -> Result<Self, HighPrecisionError> {
        let (x, complement) = self.unit_circle()?;
        complement.atan2(&x)?.at_bits(self.precision)
    }

    /// Principal inverse tangent in `(-π/2, π/2)`.
    ///
    /// # Errors
    /// Propagates cancellation of the angle series.
    pub fn atan(&self) -> Result<Self, HighPrecisionError> {
        self.atan2(&Self::one_at(self.precision))
    }

    /// Polar angle of `(x, self)` in `(-π, π]`.
    ///
    /// # Errors
    /// Rejects the origin and mismatched precisions, and propagates cancellation.
    pub fn atan2(&self, x: &Self) -> Result<Self, HighPrecisionError> {
        self.ensure_same_precision(x)?;
        if self.is_zero() && x.is_zero() {
            return Err(HighPrecisionError::Domain("ArcTan(0, 0) is undefined"));
        }
        // Reduce to the first octant before dividing, even for an almost vertical ray.
        let bits = self.precision + GUARD_BITS;
        let swap = self.significand.magnitude() > x.significand.magnitude();
        let (lo, hi) = if swap { (x, self) } else { (self, x) };
        let t = lo
            .abs()
            .at_bits(bits)?
            .checked_div(&hi.abs().at_bits(bits)?)?;
        let mut angle = t.first_octant_atan()?;
        if swap || x.is_negative() {
            let pi = Self::pi_at(bits)?;
            if swap {
                angle = pi.checked_div_integer(2)?.checked_sub(&angle)?;
            }
            if x.is_negative() {
                angle = pi.checked_sub(&angle)?;
            }
        }
        if self.is_negative() {
            angle = angle.negated();
        }
        angle.at_bits(self.precision)
    }

    /// Inverse hyperbolic sine, odd on the real axis.
    ///
    /// # Errors
    /// Propagates cancellation of the logarithm series.
    pub fn asinh(&self) -> Result<Self, HighPrecisionError> {
        let magnitude = self.abs().log_plus_root(BigInt::one())?;
        Ok(if self.is_negative() {
            magnitude.negated()
        } else {
            magnitude
        })
    }

    /// Nonnegative inverse hyperbolic cosine.
    ///
    /// # Errors
    /// Rejects inputs below one and propagates cancellation.
    pub fn acosh(&self) -> Result<Self, HighPrecisionError> {
        if self.significand < BigInt::one() << self.precision {
            return Err(HighPrecisionError::Domain("acosh requires x >= 1"));
        }
        self.log_plus_root(-BigInt::one())
    }

    /// Real inverse hyperbolic tangent.
    ///
    /// # Errors
    /// Rejects inputs outside `(-1, 1)` and propagates cancellation.
    pub fn atanh(&self) -> Result<Self, HighPrecisionError> {
        let x = self.at_bits(self.precision + GUARD_BITS)?;
        let one = Self::one_at(x.precision);
        if x.significand.magnitude() >= one.significand.magnitude() {
            return Err(HighPrecisionError::Domain("atanh requires |x| < 1"));
        }
        one.checked_add(&x)?
            .ln()?
            .checked_sub(&one.checked_sub(&x)?.ln()?)?
            .checked_div_integer(2)?
            .at_bits(self.precision)
    }

    /// Hyperbolic tangent without overflow in the saturated tails.
    ///
    /// # Errors
    /// Propagates cancellation or failure of the exponential series.
    pub fn tanh(&self) -> Result<Self, HighPrecisionError> {
        let bits = self.precision + GUARD_BITS;
        let one = Self::one_at(bits);
        let x = self.abs().at_bits(bits)?;
        // 1 - tanh(x) < 2 exp(-2x) < half an ulp once 2x >= p+2.
        let magnitude = if x.significand >= BigInt::from(self.precision + 2) << (bits - 1) {
            one
        } else {
            let decay = x.checked_add(&x)?.negated().exp()?;
            one.checked_sub(&decay)?
                .checked_div(&one.checked_add(&decay)?)?
        };
        let magnitude = magnitude.at_bits(self.precision)?;
        Ok(if self.is_negative() {
            magnitude.negated()
        } else {
            magnitude
        })
    }

    // The half-angle identity bounds the series argument by sqrt(2)-1.
    fn first_octant_atan(&self) -> Result<Self, HighPrecisionError> {
        let one = Self::one_at(self.precision);
        let root = one.checked_add(&self.checked_mul(self)?)?.sqrt()?;
        let half = self.checked_div(&one.checked_add(&root)?)?;
        let angle = half.odd_series(&half.checked_mul(&half)?.negated())?;
        angle.checked_add(&angle)
    }

    fn unit_circle(&self) -> Result<(Self, Self), HighPrecisionError> {
        let x = self.at_bits(self.precision + GUARD_BITS)?;
        // Form 1-x² exactly: rounding it before sqrt loses bits near ±1.
        let square = (BigInt::one() << (2 * x.precision)) - &x.significand * &x.significand;
        let radicand = square.to_biguint().ok_or(HighPrecisionError::Domain(
            "inverse sine and cosine require |x| <= 1",
        ))?;
        let complement = Self::from_raw(rounded_integer_sqrt(radicand)?.into(), x.precision)?;
        Ok((x, complement))
    }

    fn log_plus_root(&self, sign: BigInt) -> Result<Self, HighPrecisionError> {
        let bits = self.precision + GUARD_BITS;
        let x = &self.significand << GUARD_BITS;
        let square = &x * &x + (sign << (2 * bits));
        let root = rounded_integer_sqrt(square.magnitude().clone())?;
        // Scale the sum down before converting: x + sqrt(x² ± 1) may overflow.
        let half = Self::from_raw((x + BigInt::from(root)) >> 1, bits)?;
        half.ln()?
            .checked_add(&Self::ln_two_at(bits)?)?
            .at_bits(self.precision)
    }
}
