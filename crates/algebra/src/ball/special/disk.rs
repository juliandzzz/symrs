//! Balanced evaluation of power series with coefficients bounded by n^b.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};

use super::super::dyadic::unit;
use super::{ComplexBall, RealBall, Result};
use crate::ball::Error;

impl ComplexBall {
    pub(super) fn disk_series(
        &self,
        b: u32,
        real: bool,
        mut coefficient: impl FnMut(usize) -> Result<Self>,
    ) -> Result<Self> {
        let p = self.precision();
        let gap = BigRational::one() - self.norm_squared().upper();
        if !gap.is_positive() {
            return Err(Error::Domain("power series requires |z| < 1"));
        }
        // δ ≤ 1-|z|, hence |z|ⁿ ≤ 2^(-δn). For N = 2^l and n ≥ N,
        // log₂(n) ≤ (l+1)n/N. Reserve at least δ/2 in the exponent for
        // geometric decay, whose sum is ≤ 4/δ, and the rest for precision.
        let delta = (BigRational::one() - self.abs().upper()).max(gap / BigInt::from(2));
        let target =
            u64::from(p.bits()) + 3 + delta.denom().bits().saturating_sub(delta.numer().bits());

        let mut n = 1usize;
        loop {
            symrs_core::check_cancelled()?;
            let growth = u64::from(b) * u64::from(n.ilog2() + 1);
            if delta.numer() * n >= delta.denom() * (growth + growth.max(target)) {
                break;
            }
            n = n
                .checked_mul(2)
                .ok_or(Error::Limit("polylogarithm series length"))?;
        }
        // Repeated squaring of a wide rectangle can lose |z| < 1 and grow
        // doubly exponentially. Every true power remains in the unit disk.
        let range = RealBall::ordered_bounds(-BigRational::one(), BigRational::one(), p);
        let square = Self::new(range.clone(), range);
        let mut powers = Vec::with_capacity(n.ilog2() as usize);
        let mut next = self.clone();
        for _ in 0..n.ilog2() {
            let power = next
                .square()
                .intersect(&square)
                .ok_or(Error::NoCertificate)?;
            powers.push(next);
            next = power;
        }
        let sum = Self::disk_block(&powers, 1, &mut coefficient)?.mul(self);
        Ok(sum.with_tail(&unit(p), real))
    }

    // Balanced Horner avoids a linear chain of dependent rectangular products
    // and streams coefficients in order for the nested harmonic sums.
    fn disk_block(
        powers: &[Self],
        start: usize,
        coefficient: &mut impl FnMut(usize) -> Result<Self>,
    ) -> Result<Self> {
        let Some((step, rest)) = powers.split_last() else {
            symrs_core::check_cancelled()?;
            return coefficient(start);
        };
        let left = Self::disk_block(rest, start, coefficient)?;
        let right = Self::disk_block(rest, start + (1usize << rest.len()), coefficient)?;
        Ok(left.add(&right.mul(step)))
    }
}
