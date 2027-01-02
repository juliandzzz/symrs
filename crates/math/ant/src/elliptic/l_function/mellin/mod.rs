//! Certified Mellin integrals using Taylor panels on [1, ∞).

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use symrs_algebra::ball::RealBall;
use symrs_core::check_cancelled;

use super::fourier::term_count;
use crate::{AntError, Result};

const SERIES_SIZE: AntError = AntError::ResourceLimit("elliptic Mellin series size");
const TAIL_PRECISION: AntError = AntError::ResourceLimit("elliptic Mellin tail precision");

pub(super) struct Mellin {
    rate: RealBall,
    exponent: RealBall,
    derivatives: usize,
    tol: RealBall,
    panels: Vec<RealBall>,
    tail: RealBall,
    len: usize,
}

impl Mellin {
    pub(super) fn new(
        rate: &RealBall,
        s: &BigRational,
        derivatives: usize,
        tol: &RealBall,
    ) -> Result<Self> {
        let precision = rate.precision();
        let exponent = s - BigInt::from(1);
        let (num, den) = (exponent.numer().abs(), exponent.denom());
        check_cancelled()?;
        let d = num
            .div_ceil(den)
            .to_usize()
            .and_then(|n| n.checked_add(derivatives))
            .ok_or(SERIES_SIZE)?;
        let one = RealBall::one(precision);
        let ratio = rate.neg().exp()?;
        let c = RealBall::from_integer(2, precision).div(&one.sub(&ratio).checked_pow_u32(2)?)?;
        let mut end = one.clone();
        let mut panels = Vec::new();
        let target = tol.mul(rate).lower();
        let threshold = BigRational::from_integer(BigInt::from(d) * 2);
        loop {
            check_cancelled()?;
            let x = rate.mul(&end);
            if x.lower() > threshold {
                // If end^d reaches the grid denominator, even the smallest positive
                // exponential upper bound cannot certify this tail.
                if d >= usize::try_from(precision.bits()).map_err(|_| SERIES_SIZE)?
                    && end.lower() >= BigRational::from_integer(2.into())
                {
                    return Err(TAIL_PRECISION);
                }
                let decay = x.neg().exp()?;
                let bound = c.mul(&end.checked_pow_usize(d)?).mul(&decay).mul_int(2);
                if bound.upper() < target {
                    break;
                }
                if decay.contains_zero() {
                    return Err(TAIL_PRECISION);
                }
            }
            panels.push(end.clone());
            end = end.mul_int(3).div_int(2)?;
        }
        let q = rate.mul_int(-3).div_int(4)?.exp()?;
        let cauchy = RealBall::from_integer(2, precision).div(&one.sub(&q).checked_pow_u32(2)?)?;
        let bound = cauchy
            .mul(&end.mul_int(4).checked_pow_usize(d)?)
            .mul(&end)
            .mul_int(2);
        let bits = bound.div(tol)?.upper().ceil().to_integer().bits();
        let len = usize::try_from(bits.max(1))
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or(SERIES_SIZE)?;
        let tail_power = d.checked_add(1).ok_or(SERIES_SIZE)?;
        let tail = tol.div(&end.checked_pow_usize(tail_power)?)?;
        if !tail.is_strictly_positive() {
            return Err(TAIL_PRECISION);
        }
        Ok(Self {
            rate: rate.clone(),
            exponent: RealBall::from_rational(&exponent, precision),
            derivatives,
            tol: tol.clone(),
            panels,
            tail,
            len,
        })
    }

    pub(super) fn terms(&self, cap: usize) -> Result<usize> {
        term_count(&self.rate.neg().exp()?, &self.tail, cap)
    }

    pub(super) fn integrate(&self, coefficients: &[i128], finite: bool) -> Result<Vec<RealBall>> {
        let precision = self.rate.precision();
        let mut sums =
            vec![RealBall::zero(precision); self.derivatives.checked_add(1).ok_or(SERIES_SIZE)?];
        for a in &self.panels {
            check_cancelled()?;
            let h = a.div_int(4)?;
            let centre = a.add(&h);
            let n = if finite {
                coefficients.len()
            } else {
                term_count(
                    &self.rate.mul(a).neg().exp()?,
                    &self.tail,
                    coefficients.len(),
                )?
            };
            let theta = self.theta(&centre, &h, &coefficients[..n])?;
            let mut weight = self.power_series(&centre)?;
            let logarithm = if self.derivatives == 0 {
                Vec::new()
            } else {
                self.log_series(&centre)?
            };
            for (j, out) in sums.iter_mut().enumerate() {
                let integrand = RealBall::convolve_truncated(&theta, &weight, self.len, precision)?;
                let mut integral = RealBall::zero(precision);
                // On [-1,1] the odd Taylor terms integrate to zero.
                for (k, term) in integrand.iter().enumerate().step_by(2) {
                    integral = integral.add(&term.mul_int(2).div_int(k + 1)?);
                }
                *out = out.add(&h.mul(&integral));
                if j != self.derivatives {
                    weight =
                        RealBall::convolve_truncated(&weight, &logarithm, self.len, precision)?;
                    for term in &mut weight {
                        *term = term.div_int(j + 1)?;
                    }
                }
            }
        }
        // Infinite t tail, discarded Fourier terms, and the geometric Cauchy tail.
        Ok(sums
            .into_iter()
            .map(|sum| sum.widen(&self.tol.mul_int(3)))
            .collect())
    }

    fn theta(
        &self,
        centre: &RealBall,
        h: &RealBall,
        coefficients: &[i128],
    ) -> Result<Vec<RealBall>> {
        let precision = self.rate.precision();
        let q = self.rate.mul(centre).neg().exp()?;
        let step = self.rate.mul(h).neg();
        let mut power = RealBall::one(precision);
        let terms = coefficients.iter().enumerate().map(|(i, &a_n)| {
            power = power.mul(&q);
            (power.mul_int(a_n), step.mul_int(i + 1))
        });
        Ok(RealBall::exponential_sum_series(
            terms, self.len, precision,
        )?)
    }

    fn power_series(&self, centre: &RealBall) -> Result<Vec<RealBall>> {
        if self.exponent.is_exact_zero() {
            return Ok(vec![RealBall::one(centre.precision())]);
        }
        let mut term = centre.ln()?.mul(&self.exponent).exp()?;
        let mut out = vec![term.clone()];
        for j in 0..self.len - 1 {
            check_cancelled()?;
            term = term
                .mul(
                    &self
                        .exponent
                        .sub(&RealBall::from_integer(j, centre.precision())),
                )
                .div_int((j + 1).checked_mul(5).ok_or(SERIES_SIZE)?)?;
            out.push(term.clone());
        }
        Ok(out)
    }

    fn log_series(&self, centre: &RealBall) -> Result<Vec<RealBall>> {
        let mut out = vec![centre.ln()?];
        let mut power = RealBall::from_integer(-1, centre.precision());
        for j in 1..self.len {
            check_cancelled()?;
            power = power.neg().div_int(5)?;
            out.push(power.div_int(j)?);
        }
        Ok(out)
    }
}

pub(super) fn gamma(s: &BigRational, order: usize, tol: &RealBall) -> Result<Vec<RealBall>> {
    let precision = tol.precision();
    let one = RealBall::one(precision);
    let mellin = Mellin::new(&one, s, order, tol)?;
    let s = RealBall::from_rational(s, precision);
    let mut result = mellin.integrate(&[1], true)?;
    let mut term = one;
    let mut j = BigInt::from(0);
    loop {
        check_cancelled()?;
        if term.abs().mul_int(2).upper() < tol.lower() {
            return Ok(result.into_iter().map(|c| c.widen(tol)).collect());
        }
        let inverse = s
            .add(&RealBall::from_integer(j.clone(), precision))
            .recip()?;
        let mut current = term.mul(&inverse);
        for c in &mut result {
            *c = c.add(&current);
            current = current.mul(&inverse).neg();
        }
        j += 1;
        term = term.neg().div_int(j.clone())?;
    }
}
