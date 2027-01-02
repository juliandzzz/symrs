//! Log Γ and its derivatives by recurrence and a differentiated Stirling series.

use num_bigint::BigInt;
use num_traits::{One, Signed, Zero};

use super::{GUARD_BITS, HighPrecisionError, HighPrecisionReal, round_quotient, scaled_bernoulli};

impl HighPrecisionReal {
    /// Real gamma, including its alternating sign between negative poles.
    ///
    /// # Errors
    /// Rejects nonpositive integers, overflow and cancelled computations.
    pub fn gamma(&self) -> Result<Self, HighPrecisionError> {
        let floor = &self.significand >> self.precision;
        if self.significand == &floor << self.precision {
            return self.integer_gamma(&floor);
        }
        let magnitude = self.with_growth_guard(|x| x.gamma_derivative(0)?.exp())?;
        Ok(if self.is_negative() && floor.bit(0) {
            magnitude.negated()
        } else {
            magnitude
        })
    }

    /// Natural logarithm of the absolute value of gamma.
    ///
    /// # Errors
    /// Rejects nonpositive integers, overflow and cancelled computations.
    pub fn ln_abs_gamma(&self) -> Result<Self, HighPrecisionError> {
        self.with_growth_guard(|x| x.gamma_derivative(0))
    }

    /// Logarithmic derivative of gamma.
    ///
    /// # Errors
    /// Rejects nonpositive integers, overflow and cancelled computations.
    pub fn digamma(&self) -> Result<Self, HighPrecisionError> {
        self.polygamma(0)
    }

    /// The `order`th derivative of digamma.
    ///
    /// # Errors
    /// Rejects nonpositive integers, overflow and cancelled computations.
    pub fn polygamma(&self, order: u32) -> Result<Self, HighPrecisionError> {
        // A u32 order can amplify log and power errors by up to 32 bits.
        let bits = self.precision + u32::BITS - order.leading_zeros();
        self.at_bits(bits)?
            .gamma_derivative(u64::from(order) + 1)?
            .at_bits(self.precision)
    }

    fn integer_gamma(&self, n: &BigInt) -> Result<Self, HighPrecisionError> {
        if !n.is_positive() {
            return Err(HighPrecisionError::Domain("gamma pole"));
        }
        let mut factorial = BigInt::one();
        let mut factor = 2u32;
        while &BigInt::from(factor) < n {
            symrs_core::check_cancelled()?;
            factorial *= factor;
            if factorial.bits() > super::MAX_NUMERIC_MAGNITUDE_BITS {
                return Err(HighPrecisionError::MagnitudeOverflow);
            }
            factor = factor
                .checked_add(1)
                .ok_or(HighPrecisionError::MagnitudeOverflow)?;
        }
        Self::from_integer(&factorial, self.precision())
    }

    // Reserve fractional bits for the integer part of a potentially large result.
    fn with_growth_guard(
        &self,
        evaluate: impl Fn(&Self) -> Result<Self, HighPrecisionError>,
    ) -> Result<Self, HighPrecisionError> {
        let bits = self.precision + GUARD_BITS;
        let mut result = evaluate(&self.at_bits(bits)?)?;
        let growth = result.significand.bits().saturating_sub(u64::from(bits));
        if growth > u64::from(GUARD_BITS / 2) {
            let extra = u32::try_from(growth).map_err(|_| HighPrecisionError::MagnitudeOverflow)?;
            result = evaluate(&self.at_bits(bits + extra)?)?;
        }
        result.at_bits(self.precision)
    }

    // Shift across the negative axis in one step. With t = frac(x),
    // Γ(x) = ±Γ(t)Γ(1-t)/Γ(1-x); differentiating ln|Γ| alternates the sign.
    fn gamma_derivative(&self, derivative: u64) -> Result<Self, HighPrecisionError> {
        symrs_core::check_cancelled()?;
        let positive = |x: &Self| match derivative {
            0 => x.positive_log_gamma(),
            1 => x.positive_digamma(),
            d => x.with_growth_guard(|z| z.positive_polygamma(d - 1)),
        };
        if self.is_positive() {
            return positive(self);
        }
        let t = Self::from_raw(
            &self.significand - ((&self.significand >> self.precision) << self.precision),
            self.precision,
        )?;
        if t.is_zero() {
            return Err(HighPrecisionError::Domain("gamma pole"));
        }
        let one = Self::one_at(self.precision);
        let complement = one.checked_sub(&t)?;
        let tail = positive(&one.checked_sub(self)?)?;
        if derivative.is_multiple_of(2) {
            positive(&t)?
                .checked_add(&positive(&complement)?)?
                .checked_sub(&tail)
        } else if t == complement {
            Ok(tail)
        } else {
            positive(&t)?
                .checked_sub(&positive(&complement)?)?
                .checked_add(&tail)
        }
    }

    fn positive_log_gamma(&self) -> Result<Self, HighPrecisionError> {
        let (y, log_product) = self.shift_log_gamma()?;
        y.stirling_main_term()?
            .checked_add(&y.stirling_correction(0)?)?
            .checked_sub(&log_product)
    }

    fn shift_log_gamma(&self) -> Result<(Self, Self), HighPrecisionError> {
        let bits = self.precision;
        let one = Self::one_at(bits);
        let mut y = self.clone();
        let mut product = one.clone();
        let mut exponent = BigInt::zero();
        let shift = self.stirling_start(0);
        // Accumulate the recurrence product with a separate binary exponent,
        // taking a single logarithm instead of one logarithm per shift.
        while y.significand < shift {
            symrs_core::check_cancelled()?;
            let (mantissa, scale) = product.checked_mul(&y)?.normalize_binary()?;
            product = mantissa;
            exponent += scale;
            y = y.checked_add(&one)?;
        }
        let log_product = product.ln_normalized()?.add_log_scale(&exponent)?;
        Ok((y, log_product))
    }

    fn stirling_main_term(&self) -> Result<Self, HighPrecisionError> {
        let half = Self::one_at(self.precision).checked_div_integer(2)?;
        let log_sqrt_tau = Self::pi_at(self.precision)?
            .checked_mul_integer(&2.into())?
            .ln()?
            .checked_div_integer(2)?;
        self.checked_sub(&half)?
            .checked_mul(&self.ln()?)?
            .checked_sub(self)?
            .checked_add(&log_sqrt_tau)
    }

    fn positive_digamma(&self) -> Result<Self, HighPrecisionError> {
        let mut y = self.at_bits(self.precision + GUARD_BITS)?;
        let shift = y.stirling_start(1);
        let one = Self::one_at(y.precision);
        let mut sum = Self::zero(y.precision());
        while y.significand < shift {
            symrs_core::check_cancelled()?;
            sum = sum.checked_add(&one.checked_div(&y)?)?;
            y = y.checked_add(&one)?;
        }
        let correction = one
            .checked_div_integer(2)?
            .checked_add(&y.stirling_correction(1)?)?;
        y.ln()?
            .checked_sub(&correction.checked_div(&y)?)?
            .checked_sub(&sum)?
            .at_bits(self.precision)
    }

    fn positive_polygamma(&self, order: u64) -> Result<Self, HighPrecisionError> {
        let derivative = order + 1;
        // Normalize the Hurwitz sum in log space. Neither n! nor x^(n+1)
        // needs to fit the numeric range, even when n is near u32::MAX.
        let log_factorial =
            Self::from_integer(&derivative.into(), self.precision())?.positive_log_gamma()?;
        let shift = self.stirling_start(derivative);
        let (y, mut sum) = self.hurwitz_prefix(derivative, &log_factorial, &shift)?;
        // If a term vanished before the shift, the remaining tail is at most
        // term * (1 + y/n). Otherwise use the asymptotic tail at y.
        if y.significand >= shift {
            sum = sum.checked_add(&y.hurwitz_tail(order, &log_factorial)?)?;
        }
        Ok(if order.is_multiple_of(2) {
            sum.negated()
        } else {
            sum
        })
    }

    fn hurwitz_prefix(
        &self,
        derivative: u64,
        log_factorial: &Self,
        shift: &BigInt,
    ) -> Result<(Self, Self), HighPrecisionError> {
        let mut y = self.clone();
        let mut sum = Self::zero(self.precision());
        if &y.significand >= shift {
            return Ok((y, sum));
        }
        let one = Self::one_at(self.precision);
        let mut term = y.hurwitz_scale(log_factorial, derivative)?;
        while &y.significand < shift && !term.is_zero() {
            symrs_core::check_cancelled()?;
            sum = sum.checked_add(&term)?;
            let next = y.checked_add(&one)?;
            let ratio = y.checked_div(&next)?.pow_unsigned(derivative)?;
            term = term.checked_mul(&ratio)?;
            y = next;
        }
        Ok((y, sum))
    }

    fn hurwitz_tail(&self, order: u64, log_factorial: &Self) -> Result<Self, HighPrecisionError> {
        let one = Self::one_at(self.precision);
        let scale = self.hurwitz_scale(log_factorial, order)?;
        if scale.is_zero() {
            return Ok(scale);
        }
        let fraction = one
            .checked_div_integer(2)?
            .checked_add(&self.stirling_correction(order + 1)?)?
            .checked_div(self)?;
        let integral = one.checked_div(&Self::from_integer(&order.into(), self.precision())?)?;
        scale.checked_mul(&integral.checked_add(&fraction)?)
    }

    fn hurwitz_scale(&self, log_factorial: &Self, power: u64) -> Result<Self, HighPrecisionError> {
        log_factorial
            .checked_sub(&self.ln()?.checked_mul_integer(&power.into())?)?
            .exp()
    }

    // With m = ceil(p/3), y >= m + d/2 makes each rising factor divided by
    // y at most 2. Since |B_2m|/(2m)! <= 4/(2π)^(2m), the first omitted
    // Stirling term bounds the real-axis remainder by O(3^(-2m)) < O(2^-p).
    fn stirling_start(&self, derivative: u64) -> BigInt {
        (BigInt::from(self.precision.div_ceil(3)) << self.precision)
            + (BigInt::from(derivative) << (self.precision - 1))
    }

    fn stirling_correction(&self, derivative: u64) -> Result<Self, HighPrecisionError> {
        let count = usize::try_from(self.precision.div_ceil(3))
            .map_err(|_| HighPrecisionError::MagnitudeOverflow)?;
        let step = Self::one_at(self.precision)
            .checked_div(self)?
            .checked_div_integer(4)?;
        let mut product = step.checked_mul_integer(&derivative.max(1).into())?;
        let mut factor = step.checked_mul_integer(&derivative.into())?;
        let mut sum = Self::zero(self.precision());
        for (index, coefficient) in scaled_bernoulli(count)?.enumerate() {
            symrs_core::check_cancelled()?;
            if index != 0 {
                for _ in 0..2 {
                    factor = factor.checked_add(&step)?;
                    product = product.checked_mul(&factor)?;
                }
            }
            if product.is_zero() {
                break;
            }
            let (num, den) = coefficient.into_raw();
            let term = round_quotient(num * &product.significand, den);
            sum = sum.checked_add(&Self::from_raw(term, self.precision)?)?;
        }
        Ok(sum)
    }
}
