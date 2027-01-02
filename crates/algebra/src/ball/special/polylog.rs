//! Integer-order continuation by Jonquière expansion and inversion.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use super::super::dyadic::{unit, working_precision};
use super::super::zeta::bernoulli_weights;
use super::{BinaryPrecision, ComplexBall, RealBall, Result};
use crate::ball::{Error, max_precision};

impl ComplexBall {
    /// Principal Liₙ(z), with the lower lip on the real cut z > 1.
    /// Nonpositive orders are rational functions. Positive orders use
    /// the disk series, log expansion around one or inversion. Boxes too
    /// wide for one expansion and boxes containing a singularity are rejected.
    pub fn polylog(&self, order: i32) -> Result<Self> {
        symrs_core::check_cancelled()?;
        let p = self.precision();
        if self.is_zero() {
            return Ok(self.clone());
        }
        if order == 1 {
            return Ok(self.neg().translated(1).ln()?.neg());
        }
        if order > 1 && self == &Self::one(p) {
            return Ok(Self::from_real(RealBall::from_integer(order, p).zeta()?));
        }
        let offset = self.translated(-1);
        if offset.contains_zero() {
            return Err(Error::Domain(
                "polylogarithm box meets the branch point or pole at one",
            ));
        }
        let gap = offset
            .real()
            .abs()
            .lower()
            .max(offset.imaginary().abs().lower());
        let work = working_precision(p, 0, &gap);
        let z = self.lifted(work);
        let value = if order <= 0 {
            z.rational_polylog(order.unsigned_abs())?
        } else {
            z.positive_polylog(order.unsigned_abs())?
        };
        Ok(value.rounded(p))
    }

    /// Li_s(z) for complex order s on the open unit disk. At z = 1,
    /// requires Re s > 1. Exact integer orders also use [`Self::polylog`].
    pub fn polylog_complex(&self, order: &Self) -> Result<Self> {
        symrs_core::check_cancelled()?;
        let p = max_precision(self.precision(), order.precision());
        if self.is_zero() {
            return Ok(Self::zero(p));
        }
        if order.is_real()
            && let Some(n) = order.real().exact_integer().and_then(ToPrimitive::to_i32)
        {
            return self.lifted(p).polylog(n);
        }
        if self == &Self::one(self.precision()) && order.real().lower() > BigRational::one() {
            return order.lifted(p).zeta();
        }
        let growth = (-order.real().lower())
            .max(BigRational::zero())
            .ceil()
            .to_integer()
            .to_u32()
            .ok_or(Error::Limit("polylogarithm coefficient growth"))?;
        let work = working_precision(p, 0, &BigRational::one());
        let s = order.lifted(work);
        let value =
            self.lifted(work)
                .disk_series(growth, self.is_real() && order.is_real(), |k| {
                    let log = RealBall::from_integer(k, work).ln()?;
                    s.mul(&Self::from_real(log.neg())).exp()
                })?;
        Ok(value.rounded(p))
    }

    fn rational_polylog(&self, degree: u32) -> Result<Self> {
        let p = self.precision();
        if degree > 0 && degree.is_multiple_of(2) && self == &Self::one(p).neg() {
            return Ok(Self::zero(p));
        }
        // In u=z/(1-z), z d/dz becomes u(1+u)d/du. Coefficients in a row
        // of width d+1 are bounded by (d+1)^(d+1); check its bit size before
        // constructing the triangle, then grow just the one live row.
        let width = degree as usize + 1;
        let size = Error::Limit("polylogarithm coefficient storage");
        width
            .checked_mul(width)
            .and_then(|n| n.checked_mul(width.ilog2() as usize + 1))
            .ok_or_else(|| size.clone())?;
        let u = self.div(&self.neg().translated(1))?;
        let mut row = vec![BigInt::one()];
        row.try_reserve_exact(width - 1).map_err(|_| size)?;
        for _ in 0..degree {
            symrs_core::check_cancelled()?;
            row.push(BigInt::zero());
            for i in (1..row.len()).rev() {
                row[i] = &row[i] * (i + 1) + &row[i - 1] * i;
            }
        }
        let mut value = Self::zero(p);
        for c in row.into_iter().rev() {
            symrs_core::check_cancelled()?;
            value = value.translated(c).mul(&u);
        }
        Ok(value)
    }

    fn positive_polylog(&self, n: u32) -> Result<Self> {
        let p = self.precision();
        let norm = self.norm_squared();
        if norm.upper() <= BigRational::one() {
            // ζ(n)-1 ≤ 2^-n (1+2/(n-1)).
            if u64::from(n) >= u64::from(p.bits()) + 2 {
                return Ok(self.with_tail(&unit(p), self.is_real()));
            }
            if norm.upper() <= BigRational::new(1.into(), 4.into())
                || (self.contains_zero() && norm.upper() < BigRational::one())
            {
                return self.multiple_polylog(&[n]);
            }
            if self == &Self::one(p).neg() {
                return Ok(Self::from_real(negative_eta(n, p)?));
            }
        } else {
            let log = self.neg().ln()?;
            // Compare inversion with its infinite parity exponential sum. Up
            // to degree n/2, |1-η(n-k)| ≤ 2^(-n/2); above it the exponential
            // tail is ≤ 2^(-n/2) exp(2|log|). The reciprocal costs ≤ ζ(n)-1.
            let bound = BigInt::from(p.bits()) + 4 + log.abs().upper().ceil().to_integer() * 4;
            if BigInt::from(n / 2) >= bound {
                return Ok(self.with_tail(
                    &unit(p),
                    self.is_real() && self.real().is_strictly_negative(),
                ));
            }
            if norm.lower() >= BigRational::from_integer(4.into()) {
                let inv = self.recip()?;
                let inner = inv.multiple_polylog(&[n])?;
                return Self::inversion(&log, n, inner);
            }
        }
        self.log_expansion(n)
    }

    // Li_n(z) + (-1)^n Li_n(1/z) is a polynomial in L = Log(-z).
    // In the exponential basis L^k/k! its coefficients are -2η(n-k)
    // for even n-k>0, -1 for k=n, and zero otherwise.
    fn inversion(log: &Self, n: u32, inner: Self) -> Result<Self> {
        let p = log.precision();
        let mut value = Self::one(p).neg();
        for k in (0..n).rev() {
            symrs_core::check_cancelled()?;
            value = value.mul(log).divided_by(k + 1)?;
            if (n - k).is_multiple_of(2) {
                value = value.add(&Self::from_real(negative_eta(n - k, p)?.mul_int(2)));
            }
        }
        Ok(if n.is_multiple_of(2) {
            value.sub(&inner)
        } else {
            value.add(&inner)
        })
    }

    // Li_n(exp μ) = Σ ζ(n-k) μ^k/k!, replacing the pole at k=n-1 by
    // H_{n-1}-Log(-μ). Evaluate the nonnegative zeta orders by Horner.
    fn log_expansion(&self, n: u32) -> Result<Self> {
        let p = self.precision();
        let mu = self.ln()?;
        if mu.norm_squared().upper() > BigRational::from_integer(16.into()) {
            return Err(Error::NoCertificate);
        }
        let mut value = Self::bernoulli_tail(&mu, n)?;
        let mut harmonic = RealBall::zero(p);
        for k in 1..n {
            symrs_core::check_cancelled()?;
            harmonic = harmonic.add(&RealBall::one(p).div_int(k)?);
        }
        let special = Self::from_real(harmonic).sub(&mu.neg().ln()?);
        value = value.mul(&mu).divided_by(n)?.add(&special);
        for k in (0..n - 1).rev() {
            symrs_core::check_cancelled()?;
            let zeta = RealBall::from_integer(n - k, p).zeta()?;
            value = value
                .mul(&mu)
                .divided_by(k + 1)?
                .add(&Self::from_real(zeta));
        }
        if self.is_real() && self.real().upper() < BigRational::one() {
            Ok(Self::from_real(value.real().clone()))
        } else {
            Ok(value)
        }
    }

    // Factor out μ^n/n!. The remaining coefficients at (μ/4)^(2j-1)
    // are -4^(2j-1) B_{2j}/(2j)! / binom(n+2j-1,n). Their absolute
    // values are ≤ (4/6)^(2j) < 2^-j, so p terms suffice for |μ| ≤ 4.
    fn bernoulli_tail(mu: &Self, n: u32) -> Result<Self> {
        let p = mu.precision();
        let mut sum = Self::one(p).neg().divided_by(2)?;
        let x = mu.divided_by(4)?;
        let step = x.square();
        let mut power = x.divided_by(n + 1)?;
        for (j, weight) in bernoulli_weights(p.bits() as usize)?.enumerate() {
            symrs_core::check_cancelled()?;
            if j != 0 {
                let k = BigInt::from(j) * 2u32;
                let d = &k + n;
                let ratio = BigRational::new(&k * (&k + 1), &d * (&d + 1));
                power = power
                    .mul(&step)
                    .mul(&Self::from_real(RealBall::from_rational(&ratio, p)));
            }
            sum = sum.sub(&power.mul(&Self::from_real(RealBall::from_rational(&weight, p))));
        }
        Ok(sum.with_tail(&unit(p), mu.is_real()))
    }
}

fn negative_eta(n: u32, p: BinaryPrecision) -> Result<RealBall> {
    let zeta = RealBall::from_integer(n, p).zeta()?;
    let correction = BigRational::new(BigInt::one(), BigInt::one() << (n - 1));
    Ok(zeta.mul(&RealBall::from_rational(&(correction - BigInt::one()), p)))
}
