//! Certified real elliptic L-values and central Taylor coefficients.

mod bsd;
pub use bsd::BsdReport;
mod fourier;
mod mellin;
mod period;

use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};

use super::{
    KodairaSymbol, LocalReduction, MinimalModel, RationalPoint, WeierstrassCurve, enclosure::Ball,
};
use crate::{AntError, Result};
use fourier::{dirichlet_coefficients, evaluate_fourier, term_count, verified_root_number};
use mellin::{Mellin, gamma, multiply_polynomials};

/// Bounds the absolute enclosure error, Fourier sum length, and derivative order.
#[derive(Clone, Copy, Debug)]
pub struct LFunctionLimits {
    working_bits: u32,
    max_terms: usize,
    max_derivative_order: usize,
}

impl Default for LFunctionLimits {
    fn default() -> Self {
        Self {
            working_bits: 56,
            max_terms: 16_384,
            max_derivative_order: 4,
        }
    }
}

impl LFunctionLimits {
    #[must_use]
    pub const fn with_working_bits(mut self, bits: u32) -> Self {
        self.working_bits = bits;
        self
    }

    #[must_use]
    pub const fn with_max_terms(mut self, terms: usize) -> Self {
        self.max_terms = terms;
        self
    }

    #[must_use]
    pub const fn with_max_derivative_order(mut self, order: usize) -> Self {
        self.max_derivative_order = order;
        self
    }

    fn precision(self) -> Result<BinaryPrecision> {
        if !(16..=512).contains(&self.working_bits)
            || !(1..=100_000).contains(&self.max_terms)
            || self.max_derivative_order > 16
        {
            return Err(AntError::InvalidInput(
                "L-function limits require 16–512 bits, 1–100000 terms and order at most 16",
            ));
        }
        Ok(BinaryPrecision::new(4 * self.working_bits + 96)?)
    }
}

/// A fixed-point approximation with an exact absolute error bound.
#[derive(Clone, Debug)]
pub struct LFunctionResult {
    pub value: HighPrecisionReal,
    pub error_bound: BigRational,
}

impl LFunctionResult {
    fn enclose(ball: &Ball, limits: LFunctionLimits) -> Result<Self> {
        let value = ball.midpoint(BinaryPrecision::new(limits.working_bits + 4)?)?;
        let q = value.to_rational();
        let (lo, hi) = ball.endpoints();
        let error_bound = (&q - lo).max(hi - &q);
        if error_bound > dyadic(limits.working_bits) {
            return Err(AntError::ResourceLimit(
                "elliptic L-function enclosure width",
            ));
        }
        Ok(Self { value, error_bound })
    }
}

/// The first resolved central derivative and preceding vanishing information.
#[derive(Clone, Debug)]
pub struct AnalyticRankReport {
    /// First derivative proved nonzero, if all lower derivatives are proved zero.
    pub rank: Option<usize>,
    /// First derivative proved nonzero, even if a lower derivative is unresolved.
    pub estimated_rank: Option<usize>,
    pub root_number: i8,
    /// Indexed by derivative order, not divided by factorial.
    pub derivatives: Vec<LFunctionResult>,
}

/// Analytic computations for rational elliptic curves.
pub trait EllipticLFunctionExt: super::sealed::Curve {
    /// Exact Fourier coefficients `[a_1, ..., a_max_n]` of the associated newform.
    fn dirichlet_coefficients(&self, max_n: usize, limits: LFunctionLimits) -> Result<Vec<i128>> {
        limits.precision()?;
        if max_n == 0 {
            return Ok(Vec::new());
        }
        if max_n > limits.max_terms {
            return Err(AntError::ResourceLimit(
                "elliptic L-function coefficient cutoff",
            ));
        }
        MinimalModel::new(self.as_curve())?.exact_coefficients(max_n)
    }

    /// Encloses the analytically continued L-function at real `s` in `[-16, 16]`.
    fn l_value(&self, s: &BigRational, limits: LFunctionLimits) -> Result<LFunctionResult> {
        if s.abs() > BigRational::from_integer(BigInt::from(16)) {
            return Err(AntError::ResourceLimit("elliptic L-function real argument"));
        }
        MinimalModel::new(self.as_curve())?
            .analytic_curve(limits)?
            .value(s)
    }

    /// Encloses `L^(order)(E, 1)`, without dividing by the factorial.
    fn l_derivative_at_one(
        &self,
        order: usize,
        limits: LFunctionLimits,
    ) -> Result<LFunctionResult> {
        if order > limits.max_derivative_order {
            return Err(AntError::ResourceLimit(
                "elliptic L-function derivative order",
            ));
        }
        let data = MinimalModel::new(self.as_curve())?.analytic_curve(limits)?;
        let value = if order == 0 {
            data.centre()?
        } else {
            data.central_series(order)?.1[order].mul_int(factorial(order))
        };
        LFunctionResult::enclose(&value, limits)
    }

    /// Classifies central derivatives without identifying numerical near-zero with exact zero.
    fn analytic_rank(&self, limits: LFunctionLimits) -> Result<AnalyticRankReport> {
        Ok(MinimalModel::new(self.as_curve())?
            .analytic_curve(limits)?
            .rank()?
            .0)
    }

    /// Computes the BSD inputs, and compares the leading term to the supplied free basis.
    /// Passing `None` omits the regulator except in rank zero.
    fn bsd_invariants(
        &self,
        generators: Option<&[RationalPoint]>,
        limits: LFunctionLimits,
    ) -> Result<BsdReport> {
        let model = MinimalModel::new(self.as_curve())?;
        let regulator =
            generators.map(|points| (points.len(), |precision| model.regulator(points, precision)));
        model.analytic_curve(limits)?.compare_bsd(regulator)
    }
}

impl EllipticLFunctionExt for WeierstrassCurve {}

struct AnalyticCurve {
    curve: WeierstrassCurve,
    bad: BTreeMap<u64, LocalReduction>,
    rate: Ball,
    tolerance: Ball,
    root_number: i8,
    limits: LFunctionLimits,
}

impl AnalyticCurve {
    fn new(
        curve: WeierstrassCurve,
        bad: BTreeMap<u64, LocalReduction>,
        limits: LFunctionLimits,
    ) -> Result<Self> {
        let precision = limits.precision()?;
        let conductor: BigUint = bad
            .iter()
            .map(|(&p, local)| BigUint::from(p).pow(local.conductor_exponent as u32))
            .product();
        let rate = Ball::pi(precision)
            .mul_int(2)
            .div(&Ball::integer(conductor, precision).sqrt()?)?;
        let tolerance = Ball::rational(&dyadic(limits.working_bits + 64), precision);
        let mut data = Self {
            curve,
            bad,
            rate,
            tolerance,
            root_number: 1,
            limits,
        };
        data.root_number = verified_root_number(
            &data.curve,
            &data.bad,
            &data.rate,
            &data.tolerance,
            limits.max_terms,
        )?;
        Ok(data)
    }

    fn value(&self, s: &BigRational) -> Result<LFunctionResult> {
        let value = if s.is_one() {
            self.centre()?
        } else if s.is_integer() && !s.is_positive() {
            Ball::integer(0, self.rate.precision())
        } else {
            self.evaluate(s)?
        };
        LFunctionResult::enclose(&value, self.limits)
    }

    fn coefficients(&self, n: usize) -> Result<Vec<i128>> {
        dirichlet_coefficients(&self.curve, &self.bad, n)
    }

    fn centre(&self) -> Result<Ball> {
        let q = self.rate.neg().exp_negative();
        let zero = Ball::integer(0, q.precision());
        if self.root_number == -1 {
            return Ok(zero);
        }
        let n = term_count(&q, &self.tolerance, self.limits.max_terms)?;
        let value = evaluate_fourier(&q, &self.coefficients(n)?, true)
            .widen(&self.tolerance)
            .mul_int(2);
        if value.contains_zero()
            && self
                .bad
                .values()
                .all(|r| matches!(r.kodaira, KodairaSymbol::I(_)))
        {
            // Semistable Manin constant = 1 for the optimal quotient; a cyclic
            // rational isogeny has degree at most 163. A rational cusp image
            // has order at most 16, and the real period sums both components.
            let period = period::real_period(&self.curve, self.rate.precision())?;
            if value.abs().mul_int(2 * 16 * 163).below(&period) {
                return Ok(zero);
            }
        }
        Ok(value)
    }

    fn central_series(&self, order: usize) -> Result<(Vec<Ball>, Vec<Ball>)> {
        let centre = BigRational::one();
        let m = Mellin::new(&self.rate, &centre, order, &self.tolerance)?;
        let n = m.terms(self.limits.max_terms)?;
        let mut completed = m.integrate(&self.coefficients(n)?[1..], false)?;
        for (j, c) in completed.iter_mut().enumerate() {
            let sign = if j % 2 == 0 {
                self.root_number
            } else {
                -self.root_number
            };
            *c = if sign == -1 {
                Ball::integer(0, self.rate.precision())
            } else {
                c.mul_int(2)
            };
        }
        if self.root_number == 1 && self.centre()?.sign() == Some(Ordering::Equal) {
            completed[0] = Ball::integer(0, self.rate.precision());
        }
        let gamma = gamma(&centre, order, &self.tolerance)?;
        let mut power = vec![self.rate.clone()];
        let log = self.rate.ln()?;
        for j in 1..=order {
            power.push(power[j - 1].mul(&log).div_int(j));
        }
        let mut ordinary = multiply_polynomials(&completed, &power, order);
        for j in 0..=order {
            let prev = ordinary[..j]
                .iter()
                .zip(gamma[1..j + 1].iter().rev())
                .fold(Ball::integer(0, self.rate.precision()), |sum, (a, b)| {
                    sum.add(&a.mul(b))
                });
            ordinary[j] = ordinary[j].sub(&prev);
        }
        Ok((completed, ordinary))
    }

    fn evaluate(&self, s: &BigRational) -> Result<Ball> {
        let reflected = BigRational::from_integer(BigInt::from(2)) - s;
        let forward = Mellin::new(&self.rate, s, 0, &self.tolerance)?;
        let reverse = Mellin::new(&self.rate, &reflected, 0, &self.tolerance)?;
        let n = forward
            .terms(self.limits.max_terms)?
            .max(reverse.terms(self.limits.max_terms)?);
        let coefficients = self.coefficients(n)?;
        let mut value = forward.integrate(&coefficients[1..], false)?[0]
            .add(&reverse.integrate(&coefficients[1..], false)?[0].mul_int(self.root_number));
        let sb = Ball::rational(s, self.rate.precision());
        value = value.mul(&self.rate.ln()?.mul(&sb).exp()?);
        let mut shifted = s.clone();
        while shifted < BigRational::one() {
            value = value.mul(&Ball::rational(&shifted, self.rate.precision()));
            shifted += BigInt::one();
        }
        while shifted >= BigRational::from_integer(BigInt::from(2)) {
            shifted -= BigInt::one();
            value = value.div(&Ball::rational(&shifted, self.rate.precision()))?;
        }
        value.div(&gamma(&shifted, 0, &self.tolerance)?[0])
    }

    fn rank(&self) -> Result<(AnalyticRankReport, Option<Ball>)> {
        let central = self.centre()?;
        let mut zero = central.sign() == Some(Ordering::Equal);
        let precision = self.rate.precision();
        let first = LFunctionResult::enclose(&central, self.limits)?;
        let mut report = AnalyticRankReport {
            rank: None,
            estimated_rank: None,
            root_number: self.root_number,
            derivatives: vec![first],
        };
        if !central.contains_zero() {
            report.rank = Some(0);
            report.estimated_rank = Some(0);
            return Ok((report, Some(central)));
        }
        if self.limits.max_derivative_order == 0 {
            return Ok((report, None));
        }
        let (completed, ordinary) = self.central_series(self.limits.max_derivative_order)?;
        for j in 1..=self.limits.max_derivative_order {
            let exact = zero && completed[j].sign() == Some(Ordering::Equal);
            let derivative = if exact {
                Ball::integer(0, precision)
            } else {
                ordinary[j].mul_int(factorial(j))
            };
            report
                .derivatives
                .push(LFunctionResult::enclose(&derivative, self.limits)?);
            if !derivative.contains_zero() {
                report.estimated_rank = Some(j);
                if zero {
                    report.rank = Some(j);
                }
                return Ok((report, zero.then(|| ordinary[j].clone())));
            }
            zero = exact;
        }
        Ok((report, None))
    }
}

impl MinimalModel {
    fn analytic_curve(&self, limits: LFunctionLimits) -> Result<AnalyticCurve> {
        let bad = self.bad_reductions()?.into_iter().collect();
        AnalyticCurve::new(self.curve().clone(), bad, limits)
    }

    fn exact_coefficients(&self, max_n: usize) -> Result<Vec<i128>> {
        let bad = self.bad_reductions()?.into_iter().collect();
        Ok(dirichlet_coefficients(self.curve(), &bad, max_n)?[1..].to_vec())
    }
}

fn factorial(n: usize) -> BigInt {
    (1..=n).map(BigInt::from).product()
}

fn dyadic(bits: u32) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::one() << bits)
}
