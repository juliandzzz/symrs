//! Gauss–Landen iteration on the principal branch, using the parameter m.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;

use super::{ComplexBall, Error, RealBall, Result, working_precision};
use crate::ball::dyadic::unit;

impl ComplexBall {
    /// Complete elliptic integral `K(m)` of the first kind (`m`, not `√m`).
    ///
    /// # Errors
    /// Rejects rectangles meeting `[1, +∞)`. Reports cancellation or an
    /// enclosure too wide to certify the AGM iteration.
    pub fn elliptic_k(&self) -> Result<Self> {
        symrs_core::check_cancelled()?;
        if self.is_real() && !self.is_exact() {
            // K is increasing on the real interval below the cut.
            let [lo, hi] = self.real_endpoints();
            return Ok(lo.elliptic_k()?.hull(&hi.elliptic_k()?));
        }
        Ok(self.elliptic_agm()?.0)
    }

    /// Complete elliptic integral `E(m)` of the second kind (`m`, not `√m`).
    ///
    /// # Errors
    /// Rejects rectangles meeting `[1, +∞)` except for real inputs with
    /// upper endpoint 1. Reports cancellation or uncertified AGM steps.
    pub fn elliptic_e(&self) -> Result<Self> {
        symrs_core::check_cancelled()?;
        if self.is_real() && !self.is_exact() {
            // E is decreasing up to its finite value at m = 1.
            let [lo, hi] = self.real_endpoints();
            return Ok(lo.elliptic_e()?.hull(&hi.elliptic_e()?));
        }
        if self.is_real() && self.real().midpoint().is_one() {
            return Ok(Self::one(self.precision()));
        }
        Ok(self.elliptic_agm()?.1)
    }

    fn real_endpoints(&self) -> [Self; 2] {
        [self.real().lower(), self.real().upper()]
            .map(|x| Self::from_real(RealBall::from_rational(&x, self.precision())))
    }

    fn elliptic_agm(&self) -> Result<(Self, Self)> {
        if self.imaginary().contains_zero() && self.real().upper() >= BigRational::one() {
            return Err(Error::Domain("elliptic parameter meets the branch cut"));
        }
        let p = self.precision();
        // Rounding near the logarithmic singularity is amplified by 1/|1-m|.
        let gap = (BigRational::one() - self.real().upper())
            .max(self.real().lower() - BigRational::one())
            .max(self.imaginary().abs().lower());
        let work = working_precision(p, 0, &gap);
        let one = Self::one(work);
        let unit = unit(p);
        let mut m = self.lifted(work);
        let mut radius = m.abs().upper();
        let mut mean = one.clone();
        let mut weight = one.clone();
        let mut correction = one.clone();

        // Normalize each AGM pair to (1,b). With a=(1+b)/2 and
        // m′=((1-b)/(1+b))², K(m)=K(m′)/a and
        // E(m)=(1-m/2)K(m)+2a(E(m′)-K(m′)). Thus mean=∏a and
        // E₀=correction·K₀+weight·(E(m)-K(m)), weight=2ⁿ·mean.
        while radius > unit {
            symrs_core::check_cancelled()?;
            let b = m.neg().translated(1).sqrt();
            let sum = one.add(&b);
            let next = one.sub(&b).div(&sum)?.square();
            let next_radius = next.abs().upper();
            if next_radius >= radius || next_radius >= BigRational::one() {
                // A wide rectangle may stop contracting. Use the current
                // series bound only when it already proves convergence.
                if radius >= BigRational::one() {
                    return Err(Error::NoCertificate);
                }
                break;
            }
            correction = correction.sub(&weight.mul(&mean).mul(&m).divided_by(2)?);
            mean = mean.mul(&sum).divided_by(2)?;
            weight = weight.mul(&sum);
            m = next;
            radius = next_radius;
        }

        // The nonconstant coefficients of 2K/π and 2(K-E)/π are ≤ 1:
        // c_j = (binom(2j,j)/4^j)² ≤ 1/4 and c_j·2j/(2j-1) ≤ 1/2.
        let bound = &radius * BigInt::from(2) / (BigRational::one() - &radius);
        let tail = Self::zero(work).with_tail(&bound, self.is_real());
        let k = Self::pi(work)?.divided_by(2)?.add(&tail).div(&mean)?;
        let e = correction.mul(&k).add(&weight.mul(&tail));
        Ok((k.rounded(p), e.rounded(p)))
    }
}
