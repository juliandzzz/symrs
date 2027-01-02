//! Certified real elliptic L-values and central Taylor coefficients.

mod bsd;
pub use bsd::BsdReport;
mod fourier;
mod mellin;
mod period;

use std::collections::BTreeMap;
use symrs_algebra::ball::RealBall;
use symrs_core::check_cancelled;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};

use super::{KodairaSymbol, LocalReduction, MinimalModel, RationalPoint, WeierstrassCurve};
use crate::{AntError, Result};
use fourier::{dirichlet_coefficients, evaluate_fourier, term_count, verified_root_number};
use mellin::{Mellin, gamma};

/// Bounds the absolute enclosure error, Fourier sum length, and derivative order.
#[derive(Clone, Copy, Debug)]
pub struct LFunctionLimits {
    working_bits: u32,
    max_terms: usize,
    max_derivative_order: usize,
}

impl Default for LFunctionLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl LFunctionLimits {
    /// Target 56 bits by default, without a Fourier or derivative cutoff.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            working_bits: 56,
            max_terms: usize::MAX,
            max_derivative_order: usize::MAX,
        }
    }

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
        if self.working_bits == 0 {
            return Err(AntError::InvalidInput(
                "L-function precision must be positive",
            ));
        }
        let bits = self
            .working_bits
            .checked_mul(4)
            .and_then(|n| n.checked_add(96))
            .ok_or(AntError::ResourceLimit("elliptic L-function precision"))?;
        Ok(BinaryPrecision::new(bits)?)
    }
}

/// A fixed-point approximation with an exact absolute error bound.
#[derive(Clone, Debug)]
pub struct LFunctionResult {
    pub value: HighPrecisionReal,
    pub error_bound: BigRational,
}

impl LFunctionResult {
    /// Restores the certified interval, including the final reporting error.
    pub fn enclosure(&self) -> Result<symrs_algebra::ball::ComplexBall> {
        Ok(RealBall::from_midpoint_radius(
            self.value.to_rational(),
            self.error_bound.clone(),
            self.value.precision(),
        )?
        .into())
    }

    fn report(ball: &RealBall, limits: LFunctionLimits) -> Result<Self> {
        let (value, error_bound) = super::enclosure::reported_value(ball, limits.working_bits)?;
        Ok(Self { value, error_bound })
    }

    fn enclose(ball: &RealBall, limits: LFunctionLimits) -> Result<Self> {
        let result = Self::report(ball, limits)?;
        if result.error_bound > dyadic(limits.working_bits) {
            return Err(AntError::ResourceLimit(
                "elliptic L-function enclosure width",
            ));
        }
        Ok(result)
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

    /// Encloses the analytically continued L-function at real `s`.
    fn l_value(&self, s: &BigRational, limits: LFunctionLimits) -> Result<LFunctionResult> {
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
    rate: RealBall,
    tolerance: RealBall,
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
        check_cancelled()?;
        let mut conductor = BigUint::one();
        for (&p, local) in &bad {
            let exponent = u32::try_from(local.conductor_exponent)
                .map_err(|_| AntError::ResourceLimit("elliptic conductor exponent"))?;
            conductor *= BigUint::from(p).pow(exponent);
        }
        let rate = RealBall::pi(precision)?
            .mul_int(2)
            .div(&RealBall::from_integer(conductor, precision).sqrt()?)?;
        let tolerance = RealBall::from_rational(&dyadic(limits.working_bits + 64), precision);
        let root_number = verified_root_number(&curve, &bad, &rate, &tolerance, limits.max_terms)?;
        Ok(Self {
            curve,
            bad,
            rate,
            tolerance,
            root_number,
            limits,
        })
    }

    fn value(&self, s: &BigRational) -> Result<LFunctionResult> {
        let value = if s.is_one() {
            self.centre()?
        } else if s.is_integer() && !s.is_positive() {
            RealBall::zero(self.rate.precision())
        } else {
            self.evaluate(s)?
        };
        LFunctionResult::enclose(&value, self.limits)
    }

    fn coefficients(&self, n: usize) -> Result<Vec<i128>> {
        dirichlet_coefficients(&self.curve, &self.bad, n)
    }

    fn centre(&self) -> Result<RealBall> {
        let q = self.rate.neg().exp()?;
        let zero = RealBall::zero(q.precision());
        if self.root_number == -1 {
            return Ok(zero);
        }
        let n = term_count(&q, &self.tolerance, self.limits.max_terms)?;
        let value = evaluate_fourier(&q, &self.coefficients(n)?, true)?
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
            if value.abs().mul_int(2 * 16 * 163).upper() < period.lower() {
                return Ok(zero);
            }
        }
        Ok(value)
    }

    fn central_series(&self, order: usize) -> Result<(Vec<RealBall>, Vec<RealBall>)> {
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
                RealBall::zero(self.rate.precision())
            } else {
                c.mul_int(2)
            };
        }
        if self.root_number == 1 && self.centre()?.is_exact_zero() {
            completed[0] = RealBall::zero(self.rate.precision());
        }
        let mut gamma = gamma(&centre, order, &self.tolerance)?;
        gamma[1..].reverse();
        let mut power = vec![self.rate.clone()];
        let log = self.rate.ln()?;
        for j in 1..=order {
            check_cancelled()?;
            power.push(power[j - 1].mul(&log).div_int(j)?);
        }
        let precision = self.rate.precision();
        let mut ordinary =
            RealBall::convolve_truncated(&completed, &power, completed.len(), precision)?;
        // Divide by Γ(1+t), whose constant term is exactly one.
        for j in 1..=order {
            check_cancelled()?;
            let prev = RealBall::dot(&ordinary[..j], &gamma[gamma.len() - j..], precision)?;
            ordinary[j] = ordinary[j].sub(&prev);
        }
        Ok((completed, ordinary))
    }

    fn evaluate(&self, s: &BigRational) -> Result<RealBall> {
        let reflected = BigRational::from_integer(BigInt::from(2)) - s;
        let forward = Mellin::new(&self.rate, s, 0, &self.tolerance)?;
        let reverse = Mellin::new(&self.rate, &reflected, 0, &self.tolerance)?;
        let n = forward
            .terms(self.limits.max_terms)?
            .max(reverse.terms(self.limits.max_terms)?);
        let coefficients = self.coefficients(n)?;
        let mut value = forward.integrate(&coefficients[1..], false)?[0]
            .add(&reverse.integrate(&coefficients[1..], false)?[0].mul_int(self.root_number));
        let sb = RealBall::from_rational(s, self.rate.precision());
        value = value.mul(&self.rate.ln()?.mul(&sb).exp()?);
        let mut shifted = s.clone();
        while shifted < BigRational::one() {
            check_cancelled()?;
            value = value.mul(&RealBall::from_rational(&shifted, self.rate.precision()));
            shifted += BigInt::one();
        }
        while shifted >= BigRational::from_integer(BigInt::from(2)) {
            check_cancelled()?;
            shifted -= BigInt::one();
            value = value.div(&RealBall::from_rational(&shifted, self.rate.precision()))?;
        }
        Ok(value.div(&gamma(&shifted, 0, &self.tolerance)?[0])?)
    }

    fn rank(&self) -> Result<(AnalyticRankReport, Option<RealBall>)> {
        let central = self.centre()?;
        let mut zero = central.is_exact_zero();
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
        // Resolve only as many derivatives as needed; the default order is unbounded.
        let cap = self.limits.max_derivative_order;
        let mut order = if self.root_number == -1 { 1_usize } else { 2 };
        let mut factorial = BigInt::one();
        while report.derivatives.len() <= cap {
            check_cancelled()?;
            order = order.min(cap);
            let (completed, ordinary) = self.central_series(order)?;
            for j in report.derivatives.len()..=order {
                factorial *= j;
                let exact = zero && completed[j].is_exact_zero();
                let derivative = if exact {
                    RealBall::zero(precision)
                } else {
                    ordinary[j].mul_int(factorial.clone())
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
            order = order.checked_mul(2).unwrap_or(cap);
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
        let mut coefficients = dirichlet_coefficients(self.curve(), &bad, max_n)?;
        coefficients.remove(0);
        Ok(coefficients)
    }
}

fn factorial(n: usize) -> BigInt {
    (1..=n).map(BigInt::from).product()
}

fn dyadic(bits: u32) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::one() << bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::{CancellationToken, Cancelled, with_cancellation};

    #[test]
    fn reported_radius_includes_rounding_a_nondyadic_midpoint() {
        let limits = LFunctionLimits::unbounded();
        let ball = RealBall::from_midpoint_radius(
            BigRational::new(1.into(), 3.into()),
            dyadic(70),
            limits.precision().unwrap(),
        )
        .unwrap();
        let enclosure = LFunctionResult::enclose(&ball, limits).unwrap();
        let q = enclosure.value.to_rational();
        assert_eq!(
            enclosure.error_bound,
            (&q - ball.lower()).max(ball.upper() - &q)
        );
        assert!(enclosure.error_bound > *ball.radius());
    }

    #[test]
    fn fourier_cutoff_resolves_slow_decay_and_honors_cap() {
        let precision = BinaryPrecision::new(192).unwrap();
        let q = RealBall::from_rational(&BigRational::new(9999.into(), 10000.into()), precision);
        let tol = RealBall::from_rational(&dyadic(52), precision);
        let n = term_count(&q, &tol, usize::MAX).unwrap();
        assert_eq!(n, 685_925);
        assert_eq!(term_count(&q, &tol, n).unwrap(), n);
        assert!(matches!(
            term_count(&q, &tol, n - 1),
            Err(AntError::ResourceLimit(_))
        ));
        let token = CancellationToken::new();
        token.cancel();
        let result = with_cancellation(&token, || term_count(&q, &tol, usize::MAX));
        assert_eq!(result, Err(AntError::Cancelled(Cancelled::requested())));
    }

    #[test]
    fn excessive_precision_and_coefficient_count_fail_without_overflow() {
        let curve = WeierstrassCurve::from_integers([0, 0, 1, -1, 0]).unwrap();
        let limits = LFunctionLimits::unbounded();
        assert!(matches!(
            curve.dirichlet_coefficients(1, limits.with_working_bits(u32::MAX)),
            Err(AntError::ResourceLimit(_))
        ));
        assert!(matches!(
            curve.dirichlet_coefficients(usize::MAX, limits),
            Err(AntError::ResourceLimit(_))
        ));
    }
}
