//! Binary64 evaluation of Goncharov hyperlogarithms on straight contours.
//!
//! A word `a1,...,an` denotes `G(a1,...,an; z)`. The contour is always the
//! straight segment from zero to `z`. Weights strictly inside that segment are
//! rejected; endpoint singularities are acceptable when the iterated integral
//! converges, as in `G(0,1;1) = -zeta(2)`. Integrable endpoint singularities are
//! handled by double-exponential quadrature, while the common logarithmic,
//! dilogarithm, trilogarithm, and tetralogarithm words use specialized evaluation.
//!
//! The returned uncertainty is an adaptive numerical diagnostic, not a
//! certified roundoff bound. Evaluation is binary64 throughout and makes no
//! arbitrary-precision claim.

use rayon::prelude::*;
use std::f64::consts::{FRAC_PI_2, PI};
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
        if tolerances_ok && self.max_refinements > 0 && self.max_refinements <= 14 {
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
        points.par_iter().map(evaluate_one).collect()
    }
}

/// Evaluates the principal dilogarithm `Li2(point)`, taking the lower lip for real `point > 1`.
pub fn dilog(point: Complex64) -> Result<HyperlogEstimate, HyperlogError> {
    if !point.is_finite() {
        return Err(HyperlogError::NonFinite);
    }
    let value = dilog_at(point, 0)?;
    Ok(estimated(value, 64))
}

/// Evaluates the principal trilogarithm `Li3(point)`, taking the lower lip for real `point > 1`.
pub fn trilog(point: Complex64) -> Result<HyperlogEstimate, HyperlogError> {
    polylog(3, point)
}

/// Evaluates the principal polylogarithm for integer orders one through four.
/// For real `point > 1`, returns the limit from the lower half-plane.
pub fn polylog(order: u32, point: Complex64) -> Result<HyperlogEstimate, HyperlogError> {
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
    if !s.is_finite() {
        return Err(HyperlogError::NonFinite);
    }
    if s < 0.0 {
        return Err(HyperlogError::UnsupportedArgument(
            "zeta_real requires s >= 0",
        ));
    }
    if s == 1.0 {
        return Err(HyperlogError::Singularity);
    }
    let value = if s == 0.0 {
        -0.5
    } else if s < 2.0 {
        eta_euler(s) / (1.0 - 2.0_f64.powf(1.0 - s))
    } else {
        zeta_euler_maclaurin(s)
    };
    Ok(estimated(Complex64::from_real(value), 128))
}

fn evaluate_lettered<L: Letter>(
    weights: &[L],
    point: Complex64,
    options: &HyperlogOptions,
) -> Result<HyperlogEstimate, HyperlogError> {
    if weights.is_empty() {
        return Ok(HyperlogEstimate::ONE);
    }
    if point.norm_sqr() == 0.0 {
        if weights
            .iter()
            .all(|weight| weight.complex().norm_sqr() == 0.0)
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
    if let Some(estimate) = analytic_word(weights, point, options)? {
        return if estimate.is_finite() {
            Ok(estimate)
        } else {
            Err(HyperlogError::Singularity)
        };
    }

    let first = weights[0].complex();
    let tail = &weights[1..];
    let integrand = |s: f64| -> Result<HyperlogEstimate, HyperlogError> {
        let inner = evaluate_lettered(tail, point * s, options)?;
        let (value, amplification) = if first.norm_sqr() == 0.0 {
            (inner.value / s, 1.0 / s)
        } else {
            let denominator = point * s - first;
            (
                inner.value * point / denominator,
                point.abs() / denominator.abs(),
            )
        };
        if !value.is_finite() || !amplification.is_finite() {
            return Err(HyperlogError::Singularity);
        }
        Ok(HyperlogEstimate {
            value,
            uncertainty: inner.uncertainty * amplification,
        })
    };
    let estimate = tanh_sinh(&integrand, options)?;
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
        .all(|weight| weight.complex().norm_sqr() == 0.0)
    {
        let value = point.ln().powi(length as u32) / factorial(length);
        return Ok(Some(estimated(value, 8 * length as u32 + 8)));
    }
    let first = weights[0].complex();
    if weights.iter().all(|weight| weight.complex() == first) {
        let value = (Complex64::ONE - point / first).ln().powi(length as u32) / factorial(length);
        return Ok(Some(estimated(value, 8 * length as u32 + 8)));
    }
    if (2..=4).contains(&length)
        && weights[..length - 1]
            .iter()
            .all(|weight| weight.complex().norm_sqr() == 0.0)
        && weights[length - 1].complex().norm_sqr() != 0.0
    {
        let argument = point / weights[length - 1].complex();
        let value = match length {
            2 => dilog_at(argument, 0)?,
            3 => HigherPolylog::Tri.evaluate(argument, options)?,
            _ => HigherPolylog::Tetra.evaluate(argument, options)?,
        };
        return Ok(Some(estimated(-value, 96)));
    }
    if length == 2
        && weights[0].complex().norm_sqr() != 0.0
        && weights[1].complex().norm_sqr() == 0.0
    {
        let letter = weights[0].complex();
        if point == letter {
            return if letter == Complex64::ONE {
                Ok(Some(estimated(Complex64::from_real(ZETA2), 8)))
            } else {
                Err(HyperlogError::Singularity)
            };
        }
        let argument = point / letter;
        let value = point.ln() * (Complex64::ONE - argument).ln() + dilog_at(argument, 0)?;
        return Ok(Some(estimated(value, 96)));
    }
    if length == 2 && point.im == 0.0 {
        let first = weights[0].complex();
        let second = weights[1].complex();
        if first.im == 0.0
            && second.im == 0.0
            && first.re != second.re
            && point.re != first.re
            && point.re != second.re
        {
            let value = weight_two_real(first.re, second.re, point.re)?;
            return Ok(Some(estimated(Complex64::from_real(value), 256)));
        }
    }
    Ok(None)
}
fn weight_two_real(a: f64, b: f64, z: f64) -> Result<f64, HyperlogError> {
    let a = Complex64::from_real(a);
    let b = Complex64::from_real(b);
    let z = Complex64::from_real(z);
    let constant = ((a - b) / b).ln();
    let u0 = a / b;
    let uz = (z - a) / (z - b);
    let partial = |u: Complex64| -> Result<Complex64, HyperlogError> {
        Ok(constant * (u / (u - Complex64::ONE)).ln()
            - dilog_at(u.recip(), 0)?
            - u.ln().powi(2) * 0.5
            + (u - Complex64::ONE).ln().powi(2) * 0.5)
    };
    let value = partial(uz)? - partial(u0)?;
    if value.is_finite() {
        Ok(value.re)
    } else {
        Err(HyperlogError::Singularity)
    }
}

fn interior_pole<L: Letter>(weights: &[L], point: Complex64) -> Option<usize> {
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

fn factorial(length: usize) -> f64 {
    (2..=length).fold(1.0, |product, factor| product * factor as f64)
}

fn tanh_sinh<F>(integrand: &F, options: &HyperlogOptions) -> Result<HyperlogEstimate, HyperlogError>
where
    F: Fn(f64) -> Result<HyperlogEstimate, HyperlogError>,
{
    let mut previous_values: Option<(i32, Vec<Option<HyperlogEstimate>>)> = None;
    let mut previous_sum: Option<HyperlogEstimate> = None;
    for level in 0..options.max_refinements {
        let h = 0.5_f64.powi(level as i32 + 1);
        let kmax = ((40.0 / FRAC_PI_2).asinh() / h).ceil() as i32 + 2;
        let mut values = vec![None; (2 * kmax + 1) as usize];
        let mut sum = Complex64::ZERO;
        let mut uncertainty = 0.0;
        for index in -kmax..=kmax {
            let Some((s, weight)) = tanh_sinh_node(index, h) else {
                continue;
            };
            let cached = if index % 2 == 0 {
                previous_values
                    .as_ref()
                    .and_then(|(previous_kmax, previous)| {
                        let half = index / 2;
                        if half.abs() <= *previous_kmax {
                            previous[(half + previous_kmax) as usize]
                        } else {
                            None
                        }
                    })
            } else {
                None
            };
            let estimate = match cached {
                Some(estimate) => estimate,
                None => integrand(s)?,
            };
            let weighted = estimate.value * (h * weight);
            if !weighted.is_finite() {
                return Err(HyperlogError::Singularity);
            }
            sum += weighted;
            uncertainty += h * weight * estimate.uncertainty;
            values[(index + kmax) as usize] = Some(estimate);
        }
        let difference =
            previous_sum.map_or(f64::INFINITY, |previous| (sum - previous.value).abs());
        let error = difference + uncertainty;
        if error <= options.target(sum.abs()) {
            return Ok(HyperlogEstimate {
                value: sum,
                uncertainty: error,
            });
        }
        previous_values = Some((kmax, values));
        previous_sum = Some(HyperlogEstimate {
            value: sum,
            uncertainty: error,
        });
    }
    Err(HyperlogError::NoConvergence {
        levels: options.max_refinements,
    })
}

fn tanh_sinh_node(index: i32, h: f64) -> Option<(f64, f64)> {
    let u = f64::from(index) * h;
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

fn dilog_at(point: Complex64, depth: u32) -> Result<Complex64, HyperlogError> {
    if depth > 16 {
        return Err(HyperlogError::NoConvergence { levels: depth });
    }
    if point.norm_sqr() == 0.0 {
        return Ok(Complex64::ZERO);
    }
    if point == Complex64::ONE {
        return Ok(Complex64::from_real(ZETA2));
    }
    if point.abs() <= 0.5 {
        return Ok(polylog_series(point, 2));
    }
    let one_minus = Complex64::ONE - point;
    if one_minus.abs() <= 0.5 {
        return Ok(Complex64::from_real(ZETA2)
            - point.ln() * one_minus.ln()
            - dilog_at(one_minus, depth + 1)?);
    }
    if point.abs() > 1.0 {
        let logarithm = log_minus_polylog_argument(point);
        return Ok(-dilog_at(point.recip(), depth + 1)?
            - Complex64::from_real(ZETA2)
            - logarithm.powi(2) * 0.5);
    }
    dilog_quadrature(point)
}

fn dilog_quadrature(point: Complex64) -> Result<Complex64, HyperlogError> {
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
    Ok(tanh_sinh(&integrand, &HyperlogOptions::default())?.value)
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

fn polylog_series(point: Complex64, order: i32) -> Complex64 {
    let mut term = Complex64::ONE;
    let mut sum = Complex64::ZERO;
    for index in 1..=200 {
        term = term * point;
        let addend = term / f64::from(index).powi(order);
        sum += addend;
        if addend.abs() <= 1.0e-17 * sum.abs().max(f64::MIN_POSITIVE) {
            break;
        }
    }
    sum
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
            return Ok(polylog_series(point, order));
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
                Self::Tri => dilog_at(point * s, 0)?,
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

fn eta_euler(s: f64) -> f64 {
    const TERMS: usize = 128;
    let mut differences: Vec<f64> = (1..=TERMS).map(|n| (n as f64).powf(-s)).collect();
    let mut sum = 0.0;
    let mut denominator = 2.0;
    for _ in 0..TERMS {
        sum += differences[0] / denominator;
        for index in 0..differences.len() - 1 {
            differences[index] -= differences[index + 1];
        }
        denominator *= 2.0;
    }
    sum
}

fn zeta_euler_maclaurin(s: f64) -> f64 {
    const BERNOULLI: [f64; 8] = [
        1.0 / 6.0,
        -1.0 / 30.0,
        1.0 / 42.0,
        -1.0 / 30.0,
        5.0 / 66.0,
        -691.0 / 2730.0,
        7.0 / 6.0,
        -3617.0 / 510.0,
    ];
    const SHIFT: i32 = 24;
    let n = f64::from(SHIFT);
    let mut sum: f64 = (1..SHIFT).map(|value| (value as f64).powf(-s)).sum();
    sum += n.powf(1.0 - s) / (s - 1.0) + 0.5 * n.powf(-s);
    let mut rising = s;
    let mut factorial = 1.0;
    let scale = n.powf(-s);
    for (index, bernoulli) in BERNOULLI.iter().enumerate() {
        let order = index + 1;
        if order > 1 {
            rising *= (s + 2.0 * order as f64 - 3.0) * (s + 2.0 * order as f64 - 2.0);
        }
        factorial *= (2.0 * order as f64 - 1.0) * (2.0 * order as f64);
        sum += bernoulli / factorial * rising * scale * n.powi(-(2 * order as i32) + 1);
    }
    sum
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
