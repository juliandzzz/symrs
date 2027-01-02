//! Binary64 evaluation of Goncharov hyperlogarithms on straight contours.
//!
//! A word `a1,...,an` denotes `G(a1,...,an; z)`. The contour is always the
//! straight segment from zero to `z`. Weights strictly inside that segment are
//! rejected; endpoint singularities are acceptable when the iterated integral
//! converges, as in `G(0,1;1) = -zeta(2)`. Mixed words use a coupled Taylor
//! series for all suffixes, with straight-line continuation and path reversal
//! for integrable endpoint singularities.
//!
//! The returned uncertainty includes an outward geometric series tail and
//! propagated rounding estimates. It is not a certified roundoff bound in
//! general (notably for transcendental primitives).

use rayon::prelude::*;
use std::f64::consts::{FRAC_PI_2, PI};
use symrs_algebra::ball::{self, RealBall};
use thiserror::Error;

const ZETA2: f64 = 1.644_934_066_848_226_4;
const ZETA3: f64 = 1.202_056_903_159_594_3;
const ZETA4: f64 = 1.082_323_233_711_138;
const BATCH_PARALLEL_THRESHOLD: usize = 64;

/// A minimal binary64 complex number used by the hyperlogarithm evaluator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    pub fn norm_sqr(self) -> f64 {
        self.re.mul_add(self.re, self.im * self.im)
    }

    pub fn recip(self) -> Self {
        let norm = self.norm_sqr();
        Self {
            re: self.re / norm,
            im: -self.im / norm,
        }
    }

    pub fn ln(self) -> Self {
        Self {
            re: self.abs().ln(),
            im: self.im.atan2(self.re),
        }
    }

    pub fn powi(self, exponent: u32) -> Self {
        let mut result = Self::ONE;
        let mut base = self;
        let mut power = exponent;
        while power > 0 {
            if power & 1 == 1 {
                result = result * base;
            }
            base = base * base;
            power >>= 1;
        }
        result
    }

    pub fn scale(self, factor: f64) -> Self {
        Self {
            re: self.re * factor,
            im: self.im * factor,
        }
    }
}

impl std::ops::Add for Complex64 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl std::ops::Sub for Complex64 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl std::ops::Neg for Complex64 {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl std::ops::Mul for Complex64 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re.mul_add(rhs.re, -(self.im * rhs.im)),
            im: self.re.mul_add(rhs.im, self.im * rhs.re),
        }
    }
}

impl std::ops::Div for Complex64 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let norm = rhs.norm_sqr();
        Self {
            re: self.re.mul_add(rhs.re, self.im * rhs.im) / norm,
            im: self.im.mul_add(rhs.re, -(self.re * rhs.im)) / norm,
        }
    }
}

impl std::ops::Mul<f64> for Complex64 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        self.scale(rhs)
    }
}

impl std::ops::Div<f64> for Complex64 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        self.scale(1.0 / rhs)
    }
}

impl std::ops::AddAssign for Complex64 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

trait Letter: Copy + PartialEq {
    fn complex(self) -> Complex64;
}

impl Letter for f64 {
    fn complex(self) -> Complex64 {
        Complex64::from_real(self)
    }
}

impl Letter for Complex64 {
    fn complex(self) -> Complex64 {
        self
    }
}

/// A numerical hyperlogarithm value and its adaptive uncertainty estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperlogEstimate {
    pub value: Complex64,
    pub uncertainty: f64,
}

impl HyperlogEstimate {
    const ONE: Self = Self {
        value: Complex64::ONE,
        uncertainty: 0.0,
    };

    pub fn is_finite(self) -> bool {
        self.value.is_finite() && self.uncertainty.is_finite()
    }
}

/// Failures of finite hyperlogarithm evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Error)]
pub enum HyperlogError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("a weight, point, or tolerance is not finite")]
    NonFinite,
    #[error("a nonempty hyperlogarithm is singular at its base point zero")]
    ZeroBasePoint,
    #[error("weight {weight:?} at index {index} lies strictly inside the integration contour")]
    InteriorPole { index: usize, weight: Complex64 },
    #[error("hyperlogarithm evaluation options are invalid")]
    InvalidOptions,
    #[error("quadrature did not converge after {levels} refinements")]
    NoConvergence { levels: u32 },
    #[error("an integrable endpoint singularity produced a nonfinite value")]
    Singularity,
    #[error("PolyLog order {0} is not implemented")]
    UnsupportedPolylog(u32),
    #[error("real evaluation point {0} is negative")]
    InvalidRealPoint(f64),
    #[error("{0}")]
    UnsupportedArgument(&'static str),
}

/// Controls adaptive refinement of the numerical evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperlogOptions {
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
    pub max_refinements: u32,
}

impl Default for HyperlogOptions {
    fn default() -> Self {
        Self {
            relative_tolerance: 1.0e-12,
            absolute_tolerance: 1.0e-13,
            max_refinements: 8,
        }
    }
}

impl HyperlogOptions {
    pub const fn new(
        relative_tolerance: f64,
        absolute_tolerance: f64,
        max_refinements: u32,
    ) -> Self {
        Self {
            relative_tolerance,
            absolute_tolerance,
            max_refinements,
        }
    }

    fn validate(self) -> Result<(), HyperlogError> {
        let tolerances_ok = self.relative_tolerance.is_finite()
            && self.absolute_tolerance.is_finite()
            && self.relative_tolerance >= 0.0
            && self.absolute_tolerance >= 0.0;
        if tolerances_ok && self.max_refinements > 0 {
            Ok(())
        } else {
            Err(HyperlogError::InvalidOptions)
        }
    }

    fn target(self, scale: f64) -> f64 {
        self.absolute_tolerance.max(self.relative_tolerance * scale)
    }
}

/// Evaluates `G(a1,...,an; point)` with default refinement options.
pub fn evaluate(weights: &[f64], point: Complex64) -> Result<HyperlogEstimate, HyperlogError> {
    evaluate_with(weights, point, HyperlogOptions::default())
}

pub fn evaluate_with(
    weights: &[f64],
    point: Complex64,
    options: HyperlogOptions,
) -> Result<HyperlogEstimate, HyperlogError> {
    symrs_core::check_cancelled()?;
    if weights.iter().any(|weight| !weight.is_finite()) || !point.is_finite() {
        return Err(HyperlogError::NonFinite);
    }
    options.validate()?;
    evaluate_lettered(weights, point, &options)
}

/// Evaluates `G(a1,...,an; point)` with complex letters.
pub fn evaluate_complex(
    weights: &[Complex64],
    point: Complex64,
) -> Result<HyperlogEstimate, HyperlogError> {
    symrs_core::check_cancelled()?;
    if weights.iter().any(|weight| !weight.is_finite()) || !point.is_finite() {
        return Err(HyperlogError::NonFinite);
    }
    evaluate_lettered(weights, point, &HyperlogOptions::default())
}

pub fn evaluate_real(weights: &[f64], point: f64) -> Result<HyperlogEstimate, HyperlogError> {
    if !point.is_finite() {
        return Err(HyperlogError::NonFinite);
    }
    if point < 0.0 {
        return Err(HyperlogError::InvalidRealPoint(point));
    }
    evaluate(weights, Complex64::from_real(point))
}

/// Evaluates one real-letter word at many points in input order, using Rayon above a threshold.
pub fn evaluate_points_parallel(
    weights: &[f64],
    points: &[Complex64],
) -> Vec<Result<HyperlogEstimate, HyperlogError>> {
    parallel_map(points, |point| evaluate(weights, *point))
}

fn parallel_map<F>(
    points: &[Complex64],
    evaluate_one: F,
) -> Vec<Result<HyperlogEstimate, HyperlogError>>
where
    F: Fn(&Complex64) -> Result<HyperlogEstimate, HyperlogError> + Sync + Send,
{
    if points.len() < BATCH_PARALLEL_THRESHOLD {
        points.iter().map(evaluate_one).collect()
    } else {
        let active = symrs_core::ActiveCancellation::snapshot();
        points
            .par_iter()
            .map(|point| active.enter(|| evaluate_one(point)))
            .collect()
    }
}

/// Evaluates the principal dilogarithm `Li2(point)`, taking the lower lip for real `point > 1`.
pub fn dilog(point: Complex64) -> Result<HyperlogEstimate, HyperlogError> {
    symrs_core::check_cancelled()?;
    if !point.is_finite() {
        return Err(HyperlogError::NonFinite);
    }
    let value = dilog_at(point, &HyperlogOptions::default())?;
    Ok(estimated(value, 64))
}

/// Evaluates the principal trilogarithm `Li3(point)`, taking the lower lip for real `point > 1`.
pub fn trilog(point: Complex64) -> Result<HyperlogEstimate, HyperlogError> {
    polylog(3, point)
}

/// Evaluates the principal polylogarithm for integer orders one through four.
/// For real `point > 1`, returns the limit from the lower half-plane.
pub fn polylog(order: u32, point: Complex64) -> Result<HyperlogEstimate, HyperlogError> {
    symrs_core::check_cancelled()?;
    if !point.is_finite() {
        return Err(HyperlogError::NonFinite);
    }
    match order {
        1 => {
            let argument = Complex64::ONE - point;
            if argument.norm_sqr() == 0.0 {
                return Err(HyperlogError::Singularity);
            }
            Ok(estimated(-argument.ln(), 8))
        }
        2 => dilog(point),
        3 | 4 => {
            let classical = if order == 3 {
                HigherPolylog::Tri
            } else {
                HigherPolylog::Tetra
            };
            let value = classical.evaluate(point, &HyperlogOptions::default())?;
            Ok(estimated(value, 96))
        }
        other => Err(HyperlogError::UnsupportedPolylog(other)),
    }
}

/// Evaluates the Riemann zeta function at real `s >= 0`, excluding the pole at one.
pub fn zeta_real(s: f64) -> Result<HyperlogEstimate, HyperlogError> {
    symrs_core::check_cancelled()?;
    if !s.is_finite() {
        return Err(HyperlogError::NonFinite);
    }
    if s < 0.0 {
        return Err(HyperlogError::UnsupportedArgument(
            "zeta_real requires s >= 0",
        ));
    }
    let value = RealBall::zeta_binary64(s).map_err(|error| match error {
        ball::Error::Cancelled(reason) => HyperlogError::Cancelled(reason),
        ball::Error::Domain(_) => HyperlogError::Singularity,
        ball::Error::Limit(resource) => HyperlogError::UnsupportedArgument(resource),
        _ => HyperlogError::UnsupportedArgument("could not round zeta to binary64"),
    })?;
    Ok(estimated(Complex64::from_real(value), 1))
}

fn evaluate_lettered<L: Letter>(
    weights: &[L],
    point: Complex64,
    options: &HyperlogOptions,
) -> Result<HyperlogEstimate, HyperlogError> {
    symrs_core::check_cancelled()?;
    if weights.is_empty() {
        return Ok(HyperlogEstimate::ONE);
    }
    if point == Complex64::ZERO {
        if weights
            .iter()
            .all(|weight| weight.complex() == Complex64::ZERO)
        {
            return Err(HyperlogError::ZeroBasePoint);
        }
        return Ok(HyperlogEstimate {
            value: Complex64::ZERO,
            uncertainty: 0.0,
        });
    }
    if let Some(index) = interior_pole(weights, point) {
        return Err(HyperlogError::InteriorPole {
            index,
            weight: weights[index].complex(),
        });
    }
    let estimate = if let Some(value) = analytic_word(weights, point, options)? {
        value
    } else {
        let letters: Vec<_> = weights.iter().map(|a| a.complex()).collect();
        integrate_word(&letters, point)?
    };
    if estimate.is_finite() {
        Ok(estimate)
    } else {
        Err(HyperlogError::Singularity)
    }
}

fn analytic_word<L: Letter>(
    weights: &[L],
    point: Complex64,
    options: &HyperlogOptions,
) -> Result<Option<HyperlogEstimate>, HyperlogError> {
    let length = weights.len();
    if weights
        .iter()
        .all(|weight| weight.complex() == Complex64::ZERO)
    {
        let mut value = HyperlogEstimate::ONE;
        let log = estimated(point.ln(), 1);
        for i in 1..=length {
            symrs_core::check_cancelled()?;
            value = value.times(log).over(i as f64);
        }
        return Ok(Some(value));
    }
    if let [zero, letter] = weights
        && zero.complex() == Complex64::ZERO
        && point.abs() >= letter.complex().abs()
    {
        let value = dilog_at(point / letter.complex(), options)?;
        return Ok(Some(estimated(-value, 96)));
    }
    Ok(None)
}

fn integrate_word(
    letters: &[Complex64],
    point: Complex64,
) -> Result<HyperlogEstimate, HyperlogError> {
    if letters[0] == point {
        // A pure logarithmic suffix vanishes exactly at one. Numerical
        // cancellation at a neighboring float must not regularize a pole.
        let suffix = &letters[1..];
        if suffix.iter().all(|&a| a == point)
            || (point != Complex64::ONE && suffix.iter().all(|&a| a == Complex64::ZERO))
        {
            return Err(HyperlogError::Singularity);
        }
    }
    // Approach nearby poles from the closer end, so no Taylor disk ever
    // has to reach a singular endpoint or resolve a tiny final gap.
    if !letters
        .iter()
        .any(|&a| (a - point).abs() <= 0.25 * point.abs())
    {
        return Ok(transport(letters, point, false)?[0][0]);
    }
    let middle = point * 0.5;
    if middle == Complex64::ZERO || middle == point {
        return Err(HyperlogError::Singularity);
    }
    let left = transport(letters, middle, false)?;
    let reversed: Vec<_> = letters.iter().rev().map(|&a| a - point).collect();
    let right = transport(&reversed, middle - point, true)?;
    // Chen concatenation. Reversing a prefix of length j gives (-1)^j.
    // Removing d leading endpoint letters gives the log^d/d! coefficient;
    // the integral exists exactly when all positive powers vanish.
    let mut result = HyperlogEstimate::ZERO;
    for (d, prefix) in right.iter().enumerate() {
        let mut sum = HyperlogEstimate::ZERO;
        for (&a, &b) in left[0][d..].iter().zip(prefix.iter().rev()).rev() {
            sum = a.times(b).minus(sum);
        }
        if d == 0 {
            result = sum;
        } else if sum.value.abs() > sum.uncertainty {
            return Err(HyperlogError::Singularity);
        }
    }
    Ok(result)
}

// At the origin only trailing zeros have a constant term: log(z)^t/t!.
// Layer d differentiates that polynomial d times, i.e. strips d zeros.
// After the first disk ordinary Taylor transport needs just the values.
fn transport(
    letters: &[Complex64],
    point: Complex64,
    keep_layers: bool,
) -> Result<Vec<Vec<HyperlogEstimate>>, HyperlogError> {
    let active = letters
        .iter()
        .rposition(|&a| a != Complex64::ZERO)
        .map_or(0, |i| i + 1);
    let zeros = letters.len() - active;
    let mut center = Complex64::ZERO;
    let mut layers = Vec::new();
    while center != point {
        symrs_core::check_cancelled()?;
        let start = center == Complex64::ZERO;
        let radius = letters
            .iter()
            .filter(|&&a| !start || a != Complex64::ZERO)
            .map(|&a| (a - center).abs())
            .fold(f64::INFINITY, f64::min);
        let gap = point - center;
        let end = if gap.abs() <= 0.625 * radius {
            point
        } else {
            center + gap * (0.5 * radius / gap.abs())
        };
        if center == end || !end.is_finite() {
            return Err(HyperlogError::Singularity);
        }
        let step = end - center;
        let kernels = letters
            .iter()
            .map(|&a| Kernel::new(step, a - center))
            .collect::<Result<Vec<_>, _>>()?;
        if start {
            let mut powers = vec![HyperlogEstimate::ONE];
            let log = estimated(end.ln(), 1);
            for i in 1..=zeros {
                symrs_core::check_cancelled()?;
                powers.push(powers[i - 1].times(log).over(i as f64));
            }
            layers = vec![vec![HyperlogEstimate::ZERO; active + 1]; zeros + 1];
            for (layer, &power) in layers.iter_mut().zip(powers.iter().rev()) {
                layer[active] = power;
            }
            advance(&kernels[..active], &mut layers)?;
            if !keep_layers {
                layers.truncate(1);
            }
            for (d, layer) in layers.iter_mut().enumerate() {
                layer.extend(powers[..zeros - d].iter().rev().copied());
            }
        } else {
            for layer in &mut layers {
                advance(&kernels[..layer.len() - 1], std::slice::from_mut(layer))?;
            }
        }
        center = end;
    }
    Ok(layers)
}

#[derive(Clone, Copy)]
struct Term {
    coefficient: HyperlogEstimate,
    derivative: HyperlogEstimate,
    tail: f64,
}

impl Default for Term {
    fn default() -> Self {
        Self {
            coefficient: HyperlogEstimate::ZERO,
            derivative: HyperlogEstimate::ZERO,
            tail: 0.0,
        }
    }
}

// Write u_k for the coefficient already multiplied by step^k and
// v_k = (k + d/dlog) u_k. Multiplying G' by (z-a) gives
// v_k = q (v_{k-1} - u_{k-1,next}), q = step/(a-center).
// A zero at the origin instead gives v_k = u_{k,next}. Thus each
// coefficient costs one sweep, without a convolution over earlier orders.
fn advance(kernels: &[Kernel], sums: &mut [Vec<HyperlogEstimate>]) -> Result<(), HyperlogError> {
    let n = kernels.len();
    let mut terms: Vec<Vec<_>> = sums
        .iter()
        .map(|layer| {
            layer
                .iter()
                .map(|&coefficient| Term {
                    coefficient,
                    ..Term::default()
                })
                .collect()
        })
        .collect();
    let mut k = 0.0;
    loop {
        symrs_core::check_cancelled()?;
        k += 1.0;
        let mut converged = true;
        for d in (0..terms.len()).rev() {
            symrs_core::check_cancelled()?;
            let (current, higher) = terms.split_at_mut(d + 1);
            let row = &mut current[d];
            let mut previous_next = std::mem::take(&mut row[n]).coefficient;
            for j in (0..n).rev() {
                let old = row[j];
                let next = row[j + 1];
                let (derivative, remainder) = kernels[j].apply(old.derivative, previous_next, next);
                let log = higher.first().map_or(Term::default(), |layer| layer[j]);
                let coefficient = derivative.minus(log.coefficient).over(k);
                let tail = ((remainder + log.tail).next_up() / (k + 1.0)).next_up();
                let sum = sums[d][j].plus(coefficient);
                if !sum.is_finite() || !tail.is_finite() {
                    return Err(HyperlogError::Singularity);
                }
                sums[d][j] = sum;
                row[j] = Term {
                    coefficient,
                    derivative,
                    tail,
                };
                previous_next = old.coefficient;
                // Below the subnormal rounding floor the outward majorant
                // can stagnate; include it in the returned radius either way.
                converged &= tail <= (f64::EPSILON * sum.bound()).max(128.0 * f64::from_bits(1));
            }
        }
        if converged {
            for (layer, terms) in sums.iter_mut().zip(terms) {
                for (sum, term) in layer.iter_mut().zip(terms) {
                    sum.uncertainty = (sum.uncertainty + term.tail).next_up();
                }
            }
            return Ok(());
        }
    }
}

enum Kernel {
    Origin,
    Regular {
        ratio: HyperlogEstimate,
        geometric: f64,
    },
}

impl Kernel {
    fn new(step: Complex64, pole: Complex64) -> Result<Self, HyperlogError> {
        if pole == Complex64::ZERO {
            return Ok(Self::Origin);
        }
        let ratio = if pole.im == 0.0 && step.im == 0.0 {
            HyperlogEstimate::rounded(Complex64::from_real(step.re / pole.re), 0.0, 4.0)
        } else {
            let scale = pole.re.abs().max(pole.im.abs());
            let normalized = |v: Complex64| Complex64::new(v.re / scale, v.im / scale);
            HyperlogEstimate::rounded(normalized(step) / normalized(pole), 0.0, 24.0)
        };
        let rho = ratio.bound();
        if !rho.is_finite() || rho >= 1.0 {
            return Err(HyperlogError::Singularity);
        }
        Ok(Self::Regular {
            ratio,
            geometric: (rho / (1.0 - rho).next_down()).next_up(),
        })
    }

    // Summing |v_m| <= rho (|v_{m-1}| + |u_{m-1,next}|) over
    // m > k bounds the derivative tail by rho/(1-rho) times the
    // current two terms and the already bounded next-suffix tail.
    fn apply(
        &self,
        previous: HyperlogEstimate,
        previous_next: HyperlogEstimate,
        next: Term,
    ) -> (HyperlogEstimate, f64) {
        match self {
            Self::Origin => (next.coefficient, next.tail),
            Self::Regular { ratio, geometric } => {
                let derivative = ratio.times(previous.minus(previous_next));
                let mass = ((derivative.bound() + next.coefficient.bound()).next_up() + next.tail)
                    .next_up();
                (derivative, (geometric * mass).next_up())
            }
        }
    }
}

impl HyperlogEstimate {
    const ZERO: Self = Self {
        value: Complex64::ZERO,
        uncertainty: 0.0,
    };

    // Use the submultiplicative 1-norm so radius propagation needs only
    // basic outward-rounded operations, including at the underflow limit.
    fn bound(self) -> f64 {
        ((self.value.re.abs() + self.value.im.abs()).next_up() + self.uncertainty).next_up()
    }

    fn rounded(value: Complex64, radius: f64, units: f64) -> Self {
        let scale = (value.re.abs() + value.im.abs()).next_up();
        let roundoff = (scale * f64::EPSILON).next_up() * units;
        Self {
            value,
            uncertainty: (radius + roundoff).next_up(),
        }
    }

    fn plus(self, rhs: Self) -> Self {
        Self::rounded(
            self.value + rhs.value,
            (self.uncertainty + rhs.uncertainty).next_up(),
            2.0,
        )
    }

    fn minus(self, rhs: Self) -> Self {
        self.plus(Self {
            value: -rhs.value,
            ..rhs
        })
    }

    fn times(self, rhs: Self) -> Self {
        let a = self.bound();
        let b = rhs.bound();
        let radius = ((a * rhs.uncertainty).next_up() + (b * self.uncertainty).next_up()).next_up();
        let roundoff = 4.0 * ((a * b).next_up() * f64::EPSILON).next_up();
        Self {
            value: self.value * rhs.value,
            uncertainty: (radius + roundoff).next_up(),
        }
    }

    fn over(self, k: f64) -> Self {
        let value = Complex64::new(self.value.re / k, self.value.im / k);
        Self::rounded(value, (self.uncertainty / k).next_up(), 2.0)
    }
}

fn interior_pole<L: Letter>(weights: &[L], point: Complex64) -> Option<usize> {
    if point.im == 0.0 {
        return weights.iter().position(|weight| {
            let letter = weight.complex();
            letter.im == 0.0 && letter.re > point.re.min(0.0) && letter.re < point.re.max(0.0)
        });
    }
    let point_norm = point.norm_sqr();
    if point_norm == 0.0 {
        return None;
    }
    weights.iter().position(|weight| {
        let letter = weight.complex();
        if letter.norm_sqr() == 0.0 || letter == point {
            return false;
        }
        let cross = letter.im * point.re - letter.re * point.im;
        let collinearity = 64.0 * f64::EPSILON * letter.abs() * point.abs();
        if cross.abs() > collinearity {
            return false;
        }
        let projection = (letter.re * point.re + letter.im * point.im) / point_norm;
        projection > 0.0 && projection < 1.0
    })
}

fn estimated(value: Complex64, operations: u32) -> HyperlogEstimate {
    HyperlogEstimate {
        value,
        uncertainty: 8.0
            * f64::EPSILON
            * f64::from(operations.max(1))
            * value.abs().max(f64::MIN_POSITIVE),
    }
}

#[cfg(test)]
fn factorial(length: usize) -> f64 {
    (2..=length).fold(1.0, |product, factor| product * factor as f64)
}

fn tanh_sinh<F>(integrand: &F, options: &HyperlogOptions) -> Result<HyperlogEstimate, HyperlogError>
where
    F: Fn(f64) -> Result<HyperlogEstimate, HyperlogError>,
{
    let mut previous_sum = None;
    let mut previous_uncertainty = 0.0;
    let mut h = 1.0;
    for level in 0..options.max_refinements {
        symrs_core::check_cancelled()?;
        h *= 0.5;
        let kmax = ((40.0 / FRAC_PI_2).asinh() / h).ceil() as i64;
        // Adjacent integer nodes must be distinct in binary64.
        if kmax >= 1_i64 << f64::MANTISSA_DIGITS {
            return Err(HyperlogError::NoConvergence { levels: level });
        }
        // The even nodes duplicate the preceding grid with half the weight.
        let mut sum = previous_sum.unwrap_or(Complex64::ZERO) * 0.5;
        let mut uncertainty = previous_uncertainty * 0.5;
        for index in -kmax..=kmax {
            if level != 0 && index % 2 == 0 {
                continue;
            }
            symrs_core::check_cancelled()?;
            let Some((s, weight)) = tanh_sinh_node(index, h) else {
                continue;
            };
            let estimate = integrand(s)?;
            let weighted = estimate.value * (h * weight);
            if !weighted.is_finite() {
                return Err(HyperlogError::Singularity);
            }
            sum += weighted;
            uncertainty += h * weight * estimate.uncertainty;
        }
        let difference = previous_sum.map_or(f64::INFINITY, |previous| (sum - previous).abs());
        let error = difference + uncertainty;
        if error <= options.target(sum.abs()) {
            return Ok(HyperlogEstimate {
                value: sum,
                uncertainty: error,
            });
        }
        previous_sum = Some(sum);
        previous_uncertainty = uncertainty;
    }
    Err(HyperlogError::NoConvergence {
        levels: options.max_refinements,
    })
}

fn tanh_sinh_node(index: i64, h: f64) -> Option<(f64, f64)> {
    let u = index as f64 * h;
    let v = FRAC_PI_2 * u.sinh();
    if !v.is_finite() || v >= 20.0 {
        return None;
    }
    let s = 0.5 * (1.0 + v.tanh());
    if !(s > 0.0 && s < 1.0) {
        return None;
    }
    let weight = 0.25 * PI * u.cosh() / (v.cosh() * v.cosh());
    if weight > 0.0 && weight.is_finite() {
        Some((s, weight))
    } else {
        None
    }
}

fn dilog_at(point: Complex64, options: &HyperlogOptions) -> Result<Complex64, HyperlogError> {
    if point.abs() > 1.0 {
        let logarithm = log_minus_polylog_argument(point);
        return Ok(-dilog_unit_disk(point.recip(), options)?
            - Complex64::from_real(ZETA2)
            - logarithm.powi(2) * 0.5);
    }
    dilog_unit_disk(point, options)
}

fn dilog_unit_disk(
    point: Complex64,
    options: &HyperlogOptions,
) -> Result<Complex64, HyperlogError> {
    if point.norm_sqr() == 0.0 {
        return Ok(Complex64::ZERO);
    }
    if point == Complex64::ONE {
        return Ok(Complex64::from_real(ZETA2));
    }
    if point.abs() <= 0.5 {
        return polylog_series(point, 2);
    }
    let one_minus = Complex64::ONE - point;
    if one_minus.abs() <= 0.5 {
        return Ok(Complex64::from_real(ZETA2)
            - point.ln() * one_minus.ln()
            - polylog_series(one_minus, 2)?);
    }
    dilog_quadrature(point, options)
}

fn dilog_quadrature(
    point: Complex64,
    options: &HyperlogOptions,
) -> Result<Complex64, HyperlogError> {
    let integrand = |s: f64| -> Result<HyperlogEstimate, HyperlogError> {
        let value = -(Complex64::ONE - point * s).ln() / s;
        if !value.is_finite() {
            return Err(HyperlogError::Singularity);
        }
        Ok(HyperlogEstimate {
            value,
            uncertainty: 16.0 * f64::EPSILON * value.abs(),
        })
    };
    Ok(tanh_sinh(&integrand, options)?.value)
}

fn log_minus_polylog_argument(point: Complex64) -> Complex64 {
    // The inversion identities take log(-x) = log(x) + iπ on the real cut,
    // irrespective of the incidental sign bit of a zero imaginary component.
    let negated = if point.im == 0.0 {
        Complex64::from_real(-point.re)
    } else {
        -point
    };
    negated.ln()
}

fn polylog_series(point: Complex64, order: i32) -> Result<Complex64, HyperlogError> {
    let mut term = Complex64::ONE;
    let mut sum = Complex64::ZERO;
    // Called only for |point| <= 1/2, so the tail decays geometrically.
    let mut index = 1.0_f64;
    loop {
        symrs_core::check_cancelled()?;
        term = term * point;
        let addend = term / index.powi(order);
        sum += addend;
        if addend.abs() <= 1.0e-17 * sum.abs().max(f64::MIN_POSITIVE) {
            return Ok(sum);
        }
        index += 1.0;
    }
}

#[derive(Clone, Copy)]
enum HigherPolylog {
    Tri,
    Tetra,
}

impl HigherPolylog {
    fn evaluate(
        self,
        point: Complex64,
        options: &HyperlogOptions,
    ) -> Result<Complex64, HyperlogError> {
        symrs_core::check_cancelled()?;
        if point == Complex64::ONE {
            return Ok(Complex64::from_real(match self {
                Self::Tri => ZETA3,
                Self::Tetra => ZETA4,
            }));
        }
        let radius = point.abs();
        if radius <= 0.5 {
            let order = match self {
                Self::Tri => 3,
                Self::Tetra => 4,
            };
            return polylog_series(point, order);
        }
        if radius > 1.0 {
            let inverse = self.evaluate(point.recip(), options)?;
            let logarithm = log_minus_polylog_argument(point);
            return Ok(match self {
                Self::Tri => inverse - logarithm * ZETA2 - logarithm.powi(3) / 6.0,
                Self::Tetra => {
                    -inverse
                        - Complex64::from_real(1.75 * ZETA4)
                        - logarithm.powi(2) * (ZETA2 / 2.0)
                        - logarithm.powi(4) / 24.0
                }
            });
        }
        let integrand = |s: f64| -> Result<HyperlogEstimate, HyperlogError> {
            let value = match self {
                Self::Tri => dilog_at(point * s, options)?,
                Self::Tetra => Self::Tri.evaluate(point * s, options)?,
            } / s;
            if !value.is_finite() {
                return Err(HyperlogError::Singularity);
            }
            Ok(estimated(value, 16))
        };
        Ok(tanh_sinh(&integrand, options)?.value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f64 = 1.0e-10;
    const CATALAN: f64 = 0.915_965_594_177_219;

    fn close(actual: Complex64, expected: Complex64) -> bool {
        (actual - expected).abs() <= TOLERANCE
    }

    fn value(weights: &[f64], point: Complex64) -> Complex64 {
        evaluate(weights, point)
            .expect("finite hyperlogarithm")
            .value
    }

    fn real_value(weights: &[f64], point: f64) -> Complex64 {
        evaluate_real(weights, point)
            .expect("finite real hyperlogarithm")
            .value
    }

    #[test]
    fn logarithm_and_all_zero_words() {
        let point = Complex64::new(0.3, -0.7);
        assert!(close(value(&[], point), Complex64::ONE));
        assert!(close(value(&[0.0], point), point.ln()));
        assert!(close(value(&[0.0, 0.0], point), point.ln().powi(2) * 0.5));
        assert!(close(
            value(&[2.0], point),
            (Complex64::ONE - point / 2.0).ln()
        ));
    }

    #[test]
    fn dilogarithm_constants() {
        assert!((real_value(&[0.0, 1.0], 1.0).re + ZETA2).abs() < TOLERANCE);
        assert!((real_value(&[1.0, 0.0], 1.0).re - ZETA2).abs() < TOLERANCE);
        let half = std::f64::consts::LN_2;
        let li2_half = std::f64::consts::PI * std::f64::consts::PI / 12.0 - 0.5 * half * half;
        assert!((real_value(&[0.0, 1.0], 0.5).re + li2_half).abs() < TOLERANCE);
        assert!((real_value(&[0.0, -1.0], 1.0).re - ZETA2 * 0.5).abs() < TOLERANCE);
        assert!(
            (dilog(Complex64::from_real(-1.0)).expect("Li2(-1)").value.re + ZETA2 * 0.5).abs()
                < TOLERANCE
        );
        let imaginary = value(&[0.0, 1.0], Complex64::new(0.0, 1.0));
        let expected = Complex64::new(std::f64::consts::PI * std::f64::consts::PI / 48.0, -CATALAN);
        assert!(close(imaginary, expected));
    }

    #[test]
    fn principal_polylog_uses_lower_lip_on_real_cut() {
        let expected = Complex64::new(PI.powi(2) / 4.0, -PI * std::f64::consts::LN_2);
        assert!(close(
            polylog(2, Complex64::from_real(2.0)).unwrap().value,
            expected
        ));
        assert_eq!(polylog(1, Complex64::ONE), Err(HyperlogError::Singularity));
        assert!(close(
            polylog(2, Complex64::ONE).unwrap().value,
            Complex64::from_real(ZETA2)
        ));
        for order in 1..=4 {
            for real in [1.25_f64, 2.0] {
                let value = |im| polylog(order, Complex64::new(real, im)).unwrap().value;
                let cut = value(0.0);
                let imaginary =
                    -PI * real.ln().powi(order as i32 - 1) / factorial((order - 1) as usize);
                assert!(close(cut, value(-0.0)));
                assert!((cut.im - imaginary).abs() < TOLERANCE);
                assert!(close(cut, value(-1.0e-12)));
                assert!(close(Complex64::new(cut.re, -cut.im), value(1.0e-12)));
            }
        }
    }

    #[test]
    fn tetralogarithm_series_quadrature_and_endpoints() {
        let value = |point: f64| polylog(4, Complex64::from_real(point)).unwrap().value;
        assert!(close(value(0.0), Complex64::ZERO));
        assert!((value(0.5).re - 0.517_479_061_673_899_4).abs() < TOLERANCE);
        assert!((value(0.75).re - 0.792_221_027_972_827_8).abs() < TOLERANCE);
        assert!((value(1.0).re - PI.powi(4) / 90.0).abs() < TOLERANCE);
        assert!((value(-1.0).re + 7.0 / 8.0 * ZETA4).abs() < TOLERANCE);
        let at_i = polylog(4, Complex64::new(0.0, 1.0)).unwrap().value;
        assert!(close(
            at_i,
            Complex64::new(-7.0 / 128.0 * ZETA4, 0.988_944_551_741_105_3)
        ));
        assert!(close(real_value(&[0.0, 0.0, 0.0, 1.0], 0.75), -value(0.75)));
        assert_eq!(
            polylog(5, Complex64::ONE),
            Err(HyperlogError::UnsupportedPolylog(5))
        );
    }

    #[test]
    fn trilogarithm_constants() {
        assert!((real_value(&[0.0, 0.0, 1.0], 1.0).re + ZETA3).abs() < TOLERANCE);
        assert!((real_value(&[0.0, 1.0, 1.0], 1.0).re - ZETA3).abs() < TOLERANCE);
        assert!((real_value(&[0.0, 0.0, -1.0], 1.0).re - 0.75 * ZETA3).abs() < TOLERANCE);
        let log_two = std::f64::consts::LN_2;
        let expected = -0.875 * ZETA3
            + std::f64::consts::PI * std::f64::consts::PI / 12.0 * log_two
            - log_two.powi(3) / 6.0;
        assert!((real_value(&[0.0, 0.0, 1.0], 0.5).re - expected).abs() < TOLERANCE);
    }

    #[test]
    fn zeta_real_handles_adjacent_inputs_on_both_sides_of_the_pole() {
        assert_eq!(zeta_real(1.0), Err(HyperlogError::Singularity));
        assert_eq!(zeta_real(f64::INFINITY), Err(HyperlogError::NonFinite));
        assert!(matches!(
            zeta_real(-1.0),
            Err(HyperlogError::UnsupportedArgument(_))
        ));
        for s in [1.0_f64.next_down(), 1.0_f64.next_up()] {
            let result = zeta_real(s).unwrap();
            assert!(result.is_finite());
            assert_eq!(
                result.value.re,
                (s - 1.0).recip() + std::f64::consts::EULER_GAMMA
            );
        }
    }

    #[test]
    fn zeta_real_matches_known_values() {
        assert!((zeta_real(2.0).expect("zeta(2)").value.re - ZETA2).abs() < TOLERANCE);
        assert!((zeta_real(3.0).expect("zeta(3)").value.re - ZETA3).abs() < TOLERANCE);
        assert!(
            (zeta_real(0.5).expect("zeta(1/2)").value.re + 1.460_354_508_809_586_8).abs()
                < TOLERANCE
        );
    }

    #[test]
    fn shuffle_identity_real_and_complex() {
        for point in [Complex64::from_real(0.4), Complex64::new(0.3, 0.2)] {
            let left = (Complex64::ONE - point / 2.0).ln() * (Complex64::ONE - point / 3.0).ln();
            let right = value(&[2.0, 3.0], point) + value(&[3.0, 2.0], point);
            assert!(close(left, right));
        }
        let a = Complex64::new(2.0, 1.0);
        let b = Complex64::new(3.0, -1.0);
        let point = Complex64::new(0.3, 0.2);
        let left = (Complex64::ONE - point / a).ln() * (Complex64::ONE - point / b).ln();
        let right = evaluate_complex(&[a, b], point)
            .expect("complex letters")
            .value
            + evaluate_complex(&[b, a], point)
                .expect("complex letters")
                .value;
        assert!(close(left, right));
    }

    fn check_word(word: &[Complex64], z: Complex64) {
        let eval = |w: &[Complex64], x| evaluate_complex(w, x).unwrap().value;
        let head = word[0];
        let suffix = &word[1..];
        let product = eval(&[head], z) * eval(suffix, z);
        let mut shuffle = Complex64::ZERO;
        for i in 0..word.len() {
            let mut insertion = suffix.to_vec();
            insertion.insert(i, head);
            shuffle += eval(&insertion, z);
        }
        let estimate = evaluate_complex(word, z).unwrap();
        assert!(estimate.value.abs() > 0.0 && estimate.uncertainty > 0.0);
        assert!(
            estimate.uncertainty < 1e-10 * estimate.value.abs(),
            "{word:?} {z:?}: {estimate:?}"
        );
        assert!(
            (product - shuffle).abs() < 5e-13 * product.abs(),
            "{word:?} {z:?}: {product:?} != {shuffle:?}"
        );

        let h = z.abs() * 1e-4;
        let delta = |step| {
            let dz = Complex64::from_real(step);
            eval(word, z + dz) - eval(word, z - dz)
        };
        let derivative = (delta(h) * 8.0 - delta(2.0 * h)) / (12.0 * h);
        let expected = eval(suffix, z) / (z - head);
        assert!(
            (derivative - expected).abs() < 5e-11 * expected.abs(),
            "{word:?} {z:?}: {derivative:?} != {expected:?}"
        );
    }

    #[test]
    fn mixed_suffix_series_obey_shuffle_and_differentiation() {
        let z = Complex64::from_real(0.25);
        let one_grid = HyperlogOptions::new(1e-12, 1e-13, 1);
        let mut logarithmic = [Complex64::ZERO; 10];
        logarithmic[0] = Complex64::from_real(2.0);
        logarithmic[1] = Complex64::from_real(-3.0);
        check_word(&logarithmic, z);
        for word in [
            &[2.0, -3.0, 2.0, -3.0][..],
            &[2.0, -3.0, 2.0, -3.0, 2.0, -3.0],
            &[2.0, 0.0, -3.0, 2.0],
            &[2.0, -3.0, 0.0],
            &[-3.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        ] {
            let complex = word
                .iter()
                .copied()
                .map(Complex64::from_real)
                .collect::<Vec<_>>();
            check_word(&complex, z);
            // A single quadrature grid cannot estimate a refinement error.
            assert_eq!(
                evaluate_with(word, z, one_grid).unwrap(),
                evaluate_complex(&complex, z).unwrap()
            );
        }
        let word = [
            Complex64::new(2.0, 1.0),
            Complex64::new(-3.0, -1.0),
            Complex64::new(2.0, -1.0),
        ];
        check_word(&word, Complex64::new(0.25, 0.1));
        check_word(&word, Complex64::new(3.0, 0.5));
        check_word(
            &[2.0, -3.0, 2.0, -3.0].map(Complex64::from_real),
            Complex64::from_real(1.75),
        );
        check_word(
            &[-0.5, 0.0, 3.0, -1.0, 0.0].map(Complex64::from_real),
            Complex64::from_real(1.25),
        );
    }

    #[test]
    fn long_alternating_words_and_zero_runs_share_each_taylor_order() {
        for weight in [8, 16, 32, 64] {
            let word = [2.0, -3.0]
                .into_iter()
                .cycle()
                .take(weight)
                .collect::<Vec<_>>();
            let z = 0.25;
            let result = evaluate_real(&word, z).unwrap();
            let mut leading = 1.0;
            for (i, &a) in word.iter().rev().enumerate() {
                leading *= -z / a / (i + 1) as f64;
            }
            // Each geometric kernel is bounded on [0,z] by its endpoint values.
            let ratio = result.value.re / leading;
            assert!(
                ratio
                    >= word
                        .iter()
                        .map(|a| (1.0 - z / a).recip().min(1.0))
                        .product::<f64>()
            );
            assert!(
                ratio
                    <= word
                        .iter()
                        .map(|a| (1.0 - z / a).recip().max(1.0))
                        .product::<f64>()
            );
            assert!(result.uncertainty < 1e-10 * result.value.abs());
            let mut zeros = vec![0.0; weight];
            zeros[weight - 1] = -1.0;
            // Li_w(-z) is alternating, bounded by the first omitted term.
            let expected = z - z * z / 2.0_f64.powf(weight as f64);
            let estimate = evaluate_real(&zeros, z).unwrap();
            assert!(
                (estimate.value.re - expected).abs()
                    <= estimate.uncertainty + z.powi(3) / 3.0_f64.powf(weight as f64)
            );
        }
    }

    #[test]
    fn endpoint_reversal_distinguishes_finite_limits_from_log_divergence() {
        for z in [1.0_f64.next_down(), 1.0_f64.next_up()] {
            assert_eq!(
                evaluate_real(&[z, 0.0, 0.0], z),
                Err(HyperlogError::Singularity)
            );
        }
        for (m, zeta) in [(1, ZETA2), (2, ZETA3), (3, ZETA4)] {
            let mut trailing = vec![0.0; m + 1];
            trailing[0] = 1.0;
            let mut repeated = vec![1.0; m + 1];
            repeated[0] = 0.0;
            let expected = if m % 2 == 0 { zeta } else { -zeta };
            for (word, value) in [(trailing, -expected), (repeated, expected)] {
                let estimate = evaluate_real(&word, 1.0).unwrap();
                assert!((estimate.value.re - value).abs() <= estimate.uncertainty);
            }
        }
        assert_eq!(
            evaluate_real(&[1.0, 1.0, 0.0], 1.0),
            Err(HyperlogError::Singularity)
        );
    }

    #[test]
    fn trailing_zeros_satisfy_shuffle() {
        let point = Complex64::from_real(0.6);
        let left = value(&[0.0, 1.0, 0.0], point);
        let right = value(&[0.0, 1.0], point) * point.ln() - value(&[0.0, 0.0, 1.0], point) * 2.0;
        assert!(close(left, right));
        let left = value(&[1.0, 0.0, 0.0], point);
        let right = (Complex64::ONE - point).ln() * point.ln().powi(2) * 0.5
            - value(&[0.0, 1.0, 0.0], point)
            - value(&[0.0, 0.0, 1.0], point);
        assert!(close(left, right));
    }

    #[test]
    fn interior_poles_fail_closed() {
        assert!(matches!(
            evaluate(&[1.0], Complex64::from_real(2.0)),
            Err(HyperlogError::InteriorPole { index: 0, .. })
        ));
        assert!(matches!(
            evaluate(&[0.5, 0.0], Complex64::from_real(1.0)),
            Err(HyperlogError::InteriorPole { index: 0, .. })
        ));
        assert!(matches!(
            evaluate(&[1.0, 0.0], Complex64::from_real(1.5)),
            Err(HyperlogError::InteriorPole { index: 0, .. })
        ));
        assert!(matches!(
            evaluate_complex(&[Complex64::new(0.5, 0.5)], Complex64::new(1.0, 1.0)),
            Err(HyperlogError::InteriorPole { index: 0, .. })
        ));
        assert!(close(
            evaluate(&[1.0], Complex64::ZERO)
                .expect("regular base point")
                .value,
            Complex64::ZERO
        ));
        assert!(matches!(
            evaluate(&[0.0], Complex64::ZERO),
            Err(HyperlogError::ZeroBasePoint)
        ));
        assert!(matches!(
            evaluate(&[1.0], Complex64::new(f64::NAN, 0.0)),
            Err(HyperlogError::NonFinite)
        ));
    }

    #[test]
    fn finite_endpoint_is_integrable_and_divergence_fails() {
        assert!((real_value(&[0.0, 1.0], 1.0).im).abs() < TOLERANCE);
        let options = HyperlogOptions::new(1.0e-12, 1.0e-13, 5);
        assert!(matches!(
            evaluate_with(&[1.0, 1.0], Complex64::from_real(1.0), options),
            Err(HyperlogError::NoConvergence { .. } | HyperlogError::Singularity)
        ));
    }

    #[test]
    fn tiny_real_words_enclose_independent_ball_primitives_in_both_batch_paths() {
        use num_rational::BigRational;
        use symrs_algebra::ball::RealBallSpecialFunctions;
        use symrs_algebra::high_precision::BinaryPrecision;

        let precision = BinaryPrecision::new(256).unwrap();
        let exact = |x| BigRational::from_float(x).unwrap();
        let integer = |n| RealBall::from_integer(n, precision);
        let primitive = |u: &RealBall| {
            let log = u.ln().unwrap();
            u.div_int(3)
                .unwrap()
                .ln()
                .unwrap()
                .mul(&u.sub(&integer(1)).ln().unwrap())
                .sub(&log.mul(&log).div_int(2).unwrap())
                .sub(&u.recip().unwrap().polylog(2).unwrap())
        };
        let base = primitive(&integer(3));
        for exponent in [-24, -36, -52, -80] {
            let z = 2.0_f64.powi(exponent);
            let x = RealBall::from_rational(&exact(z), precision);
            let two = primitive(&integer(3).add(&x)).sub(&base);
            let one = integer(1).add(&x.div_int(2).unwrap()).ln().unwrap();
            for (letters, reference) in [(&[-2.0, -3.0][..], two), (&[-2.0][..], one)] {
                for count in [1, BATCH_PARALLEL_THRESHOLD + 1] {
                    let points = vec![Complex64::from_real(z); count];
                    for result in evaluate_points_parallel(letters, &points) {
                        let estimate = result.unwrap();
                        assert_eq!(estimate.value.im, 0.0);
                        assert!(estimate.uncertainty < 1e-13 * estimate.value.re);
                        let mid = exact(estimate.value.re);
                        let radius = exact(estimate.uncertainty);
                        assert!(&mid - &radius <= reference.lower());
                        assert!(mid + radius >= reference.upper());
                    }
                }
            }
        }
    }

    #[test]
    fn separated_real_letters_retain_relative_accuracy_outside_the_local_disk() {
        let far = 2.0_f64.powi(60);
        let log_two = std::f64::consts::LN_2;
        for (weights, expected) in [
            ([-far, -1.0], 2.0 * log_two - 1.0),
            ([-1.0, -far], 1.0 - log_two),
        ] {
            let result = evaluate_real(&weights, 1.0).unwrap();
            assert!((far * result.value.re - expected).abs() <= far * result.uncertainty);
            assert!(far * result.uncertainty < 1e-11);
        }
        let subnormal = evaluate_real(&[-f64::MAX, -1.0e-20], 1.0e-17).unwrap();
        assert!(subnormal.uncertainty > 0.0);
        let a = 1.0_f64.next_up();
        let b = a.next_up();
        let ab = evaluate_real(&[a, b], 1.0).unwrap();
        let ba = evaluate_real(&[b, a], 1.0).unwrap();
        let product = ((a - 1.0) / a).ln() * ((b - 1.0) / b).ln();
        assert!((ab.value.re + ba.value.re - product).abs() < 1e-11 * product);
    }

    #[test]
    fn local_series_preserves_sign_scale_and_repeated_letters() {
        for z in [0.25, -0.5, 2.0_f64.powi(-60)] {
            for (a, b) in [(2.0, 3.0), (2.0, -3.0), (-2.0, -2.0)] {
                let point = Complex64::from_real(z);
                let ab = evaluate(&[a, b], point).unwrap();
                let ba = evaluate(&[b, a], point).unwrap();
                let product = (-z / a).ln_1p() * (-z / b).ln_1p();
                let error = (ab.value.re + ba.value.re - product).abs();
                assert!(error <= ab.uncertainty + ba.uncertainty);
                assert!(ab.uncertainty < 1e-13 * ab.value.re.abs());
            }
        }
        let z = 2.0_f64.powi(-600);
        let tiny = evaluate_real(&[-2.0], z).unwrap();
        assert!((tiny.value.re - z / 2.0).abs() <= tiny.uncertainty);
        assert!(matches!(
            evaluate_real(&[z / 2.0], z),
            Err(HyperlogError::InteriorPole { .. })
        ));
        let underflow = evaluate_real(&[-2.0, -3.0], z).unwrap();
        assert!(underflow.uncertainty > 0.0);
    }

    #[test]
    fn batch_preserves_order() {
        let points: Vec<Complex64> = (0..96)
            .map(|index| Complex64::from_real(0.05 + 0.009 * index as f64))
            .collect();
        let batch = evaluate_points_parallel(&[0.0, 1.0], &points);
        assert_eq!(batch.len(), points.len());
        for (estimate, point) in batch.into_iter().zip(&points) {
            let single = evaluate(&[0.0, 1.0], *point).expect("single evaluation");
            assert!(close(
                estimate.expect("batch evaluation").value,
                single.value
            ));
        }
    }

    #[test]
    fn mixed_batches_keep_each_estimate_and_error_in_order() {
        let sample = [0.25, 0.75, 0.4, f64::NAN, 0.0].map(Complex64::from_real);
        let weights = [0.5];
        let expected = sample.map(|point| evaluate(&weights, point));
        assert!(expected[0].unwrap().uncertainty > 0.0);
        assert!(matches!(
            expected[1],
            Err(HyperlogError::InteriorPole { .. })
        ));
        assert_eq!(expected[3], Err(HyperlogError::NonFinite));

        for count in [sample.len(), BATCH_PARALLEL_THRESHOLD + 1] {
            let points = sample.into_iter().cycle().take(count).collect::<Vec<_>>();
            let batch = evaluate_points_parallel(&weights, &points);
            assert_eq!(batch.len(), count);
            assert!(
                batch
                    .into_iter()
                    .eq(expected.into_iter().cycle().take(count))
            );
        }
    }

    #[test]
    fn large_refinement_budgets_are_honored_without_preallocating_grids() {
        let options = HyperlogOptions::new(1.0e-12, 1.0e-13, u32::MAX);
        let estimate = evaluate_with(&[0.0, 1.0, -2.0], Complex64::ONE, options).unwrap();
        assert!((estimate.value.re + 0.282_308_928_709_937).abs() < 1.0e-11);
        let strict = HyperlogOptions::new(0.0, 0.0, 15);
        assert!(matches!(
            tanh_sinh(&|_| Ok(estimated(Complex64::ONE, 1)), &strict),
            Err(HyperlogError::NoConvergence { levels: 15 })
        ));
        let single = HyperlogOptions::new(1.0e-12, 1.0e-13, 1);
        assert_eq!(
            evaluate_with(&[0.0, -1.0], Complex64::ONE, single),
            Err(HyperlogError::NoConvergence { levels: 1 })
        );
    }

    #[test]
    fn cancellation_during_refinement_stops_before_the_next_node() {
        let token = symrs_core::CancellationToken::new();
        let result = symrs_core::with_cancellation(&token, || {
            tanh_sinh(
                &|_| {
                    token.cancel();
                    Ok(HyperlogEstimate::ONE)
                },
                &HyperlogOptions::default(),
            )
        });
        assert!(matches!(result, Err(HyperlogError::Cancelled(reason)) if reason.is_requested()));
    }

    #[test]
    fn cancellation_reaches_serial_and_rayon_points_and_series() {
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            for count in [1, BATCH_PARALLEL_THRESHOLD * 2] {
                let points = vec![Complex64::ONE; count];
                let batch = evaluate_points_parallel(&[0.0, 1.0], &points);
                assert_eq!(batch.len(), count);
                assert!(batch.iter().all(|result| matches!(result,
                    Err(HyperlogError::Cancelled(reason)) if reason.is_requested()
                )));
            }
        });
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            polylog_series(Complex64::from_real(0.5), 3)
        });
        assert!(matches!(result, Err(HyperlogError::Cancelled(reason)) if reason.is_timeout()));
    }

    #[test]
    fn estimates_are_finite_and_report_uncertainty() {
        let estimate = evaluate(&[0.0, 1.0], Complex64::from_real(0.75)).expect("finite estimate");
        assert!(estimate.is_finite());
        assert!(estimate.uncertainty > 0.0 && estimate.uncertainty < 1.0e-8);
    }

    #[test]
    fn weight_three_endpoint_converges() {
        let estimate = evaluate_real(&[0.0, 1.0, -2.0], 1.0).expect("weight-three endpoint");
        assert!((estimate.value.re + 0.282_308_928_709_937).abs() < 1.0e-11);
        assert!(estimate.value.im.abs() < 1.0e-12);
        assert!(estimate.uncertainty < 1.0e-10);
    }
}
