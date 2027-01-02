//! Stirling on the right half-plane, with branch-aware reflection on the left.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::super::dyadic::{unit, working_precision};
use super::super::zeta::bernoulli_weights;
use super::{ComplexBall, RealBall, Result};
use crate::ball::Error;

impl ComplexBall {
    /// Encloses Γ(z), rejecting rectangles containing any nonpositive integer.
    /// Positive integers use exact factorials; real intervals stay real.
    pub fn gamma(&self) -> Result<Self> {
        symrs_core::check_cancelled()?;
        if self.is_real() && self.is_exact() && self.real().midpoint().is_integer() {
            let n = self.real().midpoint().numer();
            if !n.is_positive() {
                return Err(Error::Domain("gamma pole"));
            }
            let end = n.to_usize().ok_or(Error::Limit("gamma factorial index"))?;
            let bits = end.ilog2() as usize + 1;
            end.checked_mul(bits)
                .ok_or(Error::Limit("gamma factorial size"))?;
            let factorial = factorial_product(1, end)?;
            return Ok(Self::from_real(RealBall::from_integer(
                factorial,
                self.precision(),
            )));
        }
        self.gamma_image(Image::Gamma)
    }

    /// Encloses the analytic log Γ, real on (0, ∞), not the principal log of Γ.
    /// On the negative real axis use the upper lip (imaginary part π floor(x));
    /// boxes approaching from below include both boundary values. Rejects poles.
    pub fn ln_gamma(&self) -> Result<Self> {
        symrs_core::check_cancelled()?;
        self.gamma_image(Image::Log)
    }
}

#[derive(Clone, Copy)]
enum Image {
    Gamma,
    Log,
}

impl ComplexBall {
    fn gamma_image(&self, image: Image) -> Result<Self> {
        let (lo, hi) = self.real().elementary_endpoints()?;
        self.imaginary().elementary_endpoints()?;
        let horizontal = if !lo.is_negative() {
            lo.clone()
        } else if lo.ceil() <= hi {
            BigRational::zero()
        } else {
            (&lo - lo.floor()).min(hi.ceil() - &hi)
        };
        let gap = horizontal.max(self.imaginary().abs().lower());
        if gap.is_zero() {
            return Err(Error::Domain("gamma pole"));
        }
        // Reserve absolute bits for the linear Stirling factor and, for Γ,
        // growth near a pole or along the positive real axis.
        let magnitude = |x: BigRational| x.numer().bits().saturating_sub(x.denom().bits());
        let mut growth =
            magnitude(self.real().abs().upper()).max(magnitude(self.imaginary().abs().upper()));
        if matches!(image, Image::Gamma) {
            growth += gap.denom().bits().saturating_sub(gap.numer().bits());
            if let Some(n) = hi.ceil().to_integer().to_u32().filter(|&n| n > 1) {
                growth += u64::from(n) * u64::from(n.ilog2() + 1);
            }
        }
        let p = self.precision();
        let work = working_precision(p, growth, &gap);
        let z = self.lifted(work);
        let value = if !lo.is_negative() {
            z.right_image(image)?
        } else if hi <= BigRational::one() {
            z.reflected_image(image)?
        } else {
            // Both half-plane expansions are valid on the imaginary axis.
            let half =
                |a, b| Self::new(RealBall::ordered_bounds(a, b, work), z.imaginary().clone());
            let left = half(lo, BigRational::zero()).reflected_image(image)?;
            left.hull(&half(BigRational::zero(), hi).right_image(image)?)
        };
        Ok(value.rounded(p))
    }

    fn right_image(&self, image: Image) -> Result<Self> {
        let log = self.right_log_gamma()?;
        match image {
            Image::Gamma => log.exp(),
            Image::Log => Ok(log),
        }
    }

    fn reflected_image(&self, image: Image) -> Result<Self> {
        let p = self.precision();
        let pi = RealBall::pi(p)?;
        let reflected = self.neg().translated(1).right_log_gamma()?;
        let strip = self.real().lower().floor().to_integer();
        let reduced = self.translated(-&strip);
        let log_sine = if self.imaginary().contains_zero() {
            // Pole exclusion puts the entire box inside one open vertical strip,
            // where sin(π(z-k)) has positive real part.
            reduced.mul(&Self::from_real(pi.clone())).sin()?.ln()?
        } else if self.imaginary().is_strictly_negative() {
            reduced.conjugate().upper_log_sine(&pi)?.conjugate()
        } else {
            reduced.upper_log_sine(&pi)?
        };
        let base = Self::from_real(pi.ln()?).sub(&reflected).sub(&log_sine);
        match image {
            Image::Gamma => {
                // Keep (-1)^k exact, even if the input straddles the log cut.
                let value = base.exp()?;
                Ok(if strip.bit(0) { value.neg() } else { value })
            }
            Image::Log => {
                let shift = pi.mul_int(strip);
                let winding = if self.imaginary().is_strictly_negative() {
                    shift.neg()
                } else if self.imaginary().lower().is_negative() {
                    shift.hull(&shift.neg())
                } else {
                    shift
                };
                Ok(Self::new(
                    base.real().clone(),
                    base.imaginary().add(&winding),
                ))
            }
        }
    }

    // For Im u > 0, log sin(πu) = iπ(1/2-u) - log 2 + log(1-exp(2πiu)).
    // The correction stays on the right half-plane even across strip boundaries.
    fn upper_log_sine(&self, pi: &RealBall) -> Result<Self> {
        let p = self.precision();
        let phase = Self::new(self.imaginary().neg(), self.real().clone());
        let exp = phase.mul(&Self::from_real(pi.mul_int(2))).exp()?;
        let correction = exp.neg().translated(1).ln()?;
        let linear = Self::new(
            self.imaginary().clone(),
            RealBall::one(p).div_int(2)?.sub(self.real()),
        );
        Ok(linear
            .mul(&Self::from_real(pi.clone()))
            .add(&correction)
            .sub(&Self::from_real(RealBall::from_integer(2, p).ln()?)))
    }

    fn right_log_gamma(&self) -> Result<Self> {
        let p = self.precision();
        let m = p
            .bits()
            .checked_add(2)
            .ok_or(Error::Limit("Stirling order"))?
            .div_ceil(5);
        let shift = (BigRational::from_integer(m.into()) - self.real().lower())
            .max(BigRational::zero())
            .ceil()
            .to_integer()
            .to_u32()
            .ok_or(Error::Limit("Stirling shift"))?;
        let mut result = self.translated(shift).stirling(m)?;
        // Group recurrence factors while their product has positive real part.
        // The next argument is in [-π/2,π/2], so no winding is lost.
        let mut product = Self::one(p);
        for k in 0..shift {
            symrs_core::check_cancelled()?;
            let factor = self.translated(k);
            let next = product.mul(&factor);
            if next.contains_zero() {
                result = result.sub(&product.ln()?);
                product = factor;
            } else {
                product = next;
            }
            if !product.real().is_strictly_positive() {
                result = result.sub(&product.ln()?);
                product = Self::one(p);
            }
        }
        Ok(result.sub(&product.ln()?))
    }

    // After m terms the remainder is -∫ B_{2m}({t}) / [2m (w+t)^{2m}] dt.
    // For Re w ≥ m, its modulus is ≤ 4(2m-2)! / ((2π)^{2m} m^{2m-1}).
    // AM-GM gives (2m-2)! ≤ m^{2m-2}, hence a bound of 4/32^m.
    fn stirling(&self, m: u32) -> Result<Self> {
        let p = self.precision();
        let half = Self::one(p).divided_by(2)?;
        let constant = Self::from_real(RealBall::pi(p)?.mul_int(2).ln()?.div_int(2)?);
        let mut sum = self.sub(&half).mul(&self.ln()?).sub(self).add(&constant);
        // The shared coefficients include 4^(2j-1)/(2j)!. Maintain the
        // remaining (2j-2)!/(4w)^(2j-1) by contractive multiplications.
        let mut factor = self.recip()?.divided_by(4)?;
        let step = factor.square();
        for (j, weight) in bernoulli_weights(m as usize)?.enumerate() {
            symrs_core::check_cancelled()?;
            if j != 0 {
                let scale = BigInt::from(2 * j) * (2 * j - 1);
                factor = factor.mul(&step.mul(&Self::from_real(RealBall::from_integer(scale, p))));
            }
            sum = sum.add(&factor.mul(&Self::from_real(RealBall::from_rational(&weight, p))));
        }
        Ok(sum.with_tail(&unit(p), self.is_real()))
    }
}

// A balanced product keeps both operands comparable as the integers grow.
fn factorial_product(start: usize, end: usize) -> Result<BigInt> {
    symrs_core::check_cancelled()?;
    match end - start {
        0 => Ok(BigInt::one()),
        1 => Ok(BigInt::from(start)),
        len => {
            let middle = start + len / 2;
            Ok(factorial_product(start, middle)? * factorial_product(middle, end)?)
        }
    }
}
