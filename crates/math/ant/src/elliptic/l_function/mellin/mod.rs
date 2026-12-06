//! Certified Mellin integrals using Taylor panels on [1, ∞).

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

use super::super::enclosure::Ball;
use super::fourier::term_count;
use crate::{AntError, Result};

pub(super) struct Mellin {
    rate: Ball,
    exponent: Ball,
    derivatives: usize,
    tol: Ball,
    panels: Vec<Ball>,
    tail: Ball,
    degree: usize,
}

impl Mellin {
    pub(super) fn new(
        rate: &Ball,
        s: &BigRational,
        derivatives: usize,
        tol: &Ball,
    ) -> Result<Self> {
        let precision = rate.precision();
        let exponent = s - BigInt::from(1);
        let (num, den) = (exponent.numer().abs(), exponent.denom());
        let d = num.div_ceil(den).to_usize().expect("bounded exponent") + derivatives;
        let one = Ball::integer(1, precision);
        let ratio = rate.neg().exp_negative();
        let c = Ball::integer(2, precision).div(&one.sub(&ratio).pow(2))?;
        let mut end = one.clone();
        let mut panels = Vec::new();
        while !Ball::integer(2 * d, precision).below(&rate.mul(&end))
            || !c
                .mul(&end.pow(d))
                .mul(&rate.mul(&end).neg().exp_negative())
                .mul_int(2)
                .below(&tol.mul(rate))
        {
            panels.push(end.clone());
            end = end.mul_int(3).div_int(2);
            if panels.len() > 96 {
                return Err(AntError::ResourceLimit("elliptic L-function Mellin panels"));
            }
        }
        let cauchy = Ball::integer(2, precision)
            .div(&one.sub(&rate.mul_int(-3).div_int(4).exp_negative()).pow(2))?;
        let bound = cauchy.mul(&end.mul_int(4).pow(d)).mul(&end).mul_int(2);
        let (_, upper) = bound.div(tol)?.endpoints();
        let degree = (upper.ceil().to_integer().bits() as usize).max(1);
        let tail = tol.div(&end.pow(d + 1))?;
        Ok(Self {
            rate: rate.clone(),
            exponent: Ball::rational(&exponent, precision),
            derivatives,
            tol: tol.clone(),
            panels,
            tail,
            degree,
        })
    }

    pub(super) fn terms(&self, cap: usize) -> Result<usize> {
        term_count(&self.rate.neg().exp_negative(), &self.tail, cap)
    }

    pub(super) fn integrate(&self, coefficients: &[i128], finite: bool) -> Result<Vec<Ball>> {
        let mut sums = vec![Ball::integer(0, self.rate.precision()); self.derivatives + 1];
        for a in &self.panels {
            let h = a.div_int(4);
            let centre = a.add(&h);
            let n = if finite {
                coefficients.len()
            } else {
                term_count(
                    &self.rate.mul(a).neg().exp_negative(),
                    &self.tail,
                    coefficients.len(),
                )?
            };
            let theta = self.theta(&centre, &h, &coefficients[..n]);
            let mut weight = self.power_series(&centre)?;
            let logarithm = self.log_series(&centre)?;
            for (j, out) in sums.iter_mut().enumerate() {
                let integral = integrate_polynomials(&theta, &weight, self.degree);
                *out = out.add(&h.mul(&integral));
                if j != self.derivatives {
                    weight = multiply_polynomials(&weight, &logarithm, self.degree);
                    for term in &mut weight {
                        *term = term.div_int(j + 1);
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

    fn theta(&self, centre: &Ball, h: &Ball, coefficients: &[i128]) -> Vec<Ball> {
        let mut sum = vec![Ball::integer(0, self.rate.precision()); self.degree + 1];
        let q = self.rate.mul(centre).neg().exp_negative();
        let step = self.rate.mul(h).neg();
        let mut power = q.clone();
        for (i, &a_n) in coefficients.iter().enumerate() {
            if a_n != 0 {
                let mut term = power.mul_int(a_n);
                let factor = step.mul_int(i + 1);
                for (j, out) in sum.iter_mut().enumerate() {
                    *out = out.add(&term);
                    term = term.mul(&factor).div_int(j + 1);
                }
            }
            power = power.mul(&q);
        }
        sum
    }

    fn power_series(&self, centre: &Ball) -> Result<Vec<Ball>> {
        let mut term = centre.ln()?.mul(&self.exponent).exp()?;
        let mut out = vec![term.clone()];
        for j in 0..self.degree {
            term = term
                .mul(&self.exponent.sub(&Ball::integer(j, centre.precision())))
                .div_int(5 * (j + 1));
            out.push(term.clone());
        }
        Ok(out)
    }

    fn log_series(&self, centre: &Ball) -> Result<Vec<Ball>> {
        let mut out = vec![centre.ln()?];
        let mut power = Ball::integer(-1, centre.precision());
        for j in 1..=self.degree {
            power = power.neg().div_int(5);
            out.push(power.div_int(j));
        }
        Ok(out)
    }
}

pub(super) fn gamma(s: &BigRational, order: usize, tol: &Ball) -> Result<Vec<Ball>> {
    let precision = tol.precision();
    let one = Ball::integer(1, precision);
    let mellin = Mellin::new(&one, s, order, tol)?;
    let s = Ball::rational(s, precision);
    let mut result = mellin.integrate(&[1], true)?;
    let mut term = one.clone();
    for j in 0.. {
        if term.abs().mul_int(2).below(tol) {
            return Ok(result.into_iter().map(|c| c.widen(tol)).collect());
        }
        let inverse = one.div(&s.add(&Ball::integer(j, precision)))?;
        let mut current = term.mul(&inverse);
        for c in &mut result {
            *c = c.add(&current);
            current = current.mul(&inverse).neg();
        }
        term = term.neg().div_int(j + 1);
    }
    unreachable!()
}

fn integrate_polynomials(left: &[Ball], right: &[Ball], degree: usize) -> Ball {
    let mut out = Ball::integer(0, left[0].precision());
    for j in (0..=degree).step_by(2) {
        out = out.add(&coefficient(left, right, j).mul_int(2).div_int(j + 1));
    }
    out
}

pub(super) fn multiply_polynomials(left: &[Ball], right: &[Ball], degree: usize) -> Vec<Ball> {
    (0..=degree).map(|j| coefficient(left, right, j)).collect()
}

pub(super) fn coefficient(left: &[Ball], right: &[Ball], j: usize) -> Ball {
    left[..=j]
        .iter()
        .zip(right[..=j].iter().rev())
        .fold(Ball::integer(0, left[0].precision()), |sum, (a, b)| {
            sum.add(&a.mul(b))
        })
}
