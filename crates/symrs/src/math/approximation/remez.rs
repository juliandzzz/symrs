//! Floating-point Remez exchange on an explicit grid. This does not certify the
//! continuous minimax error or the behavior of the target between grid points.

use std::f64::consts::PI;

use symrs_algebra::linear::normal_forms::{
    DenseMatrix,
    numeric_decompositions::{DecompositionOptions, NumericDecompositionError, thin_svd},
};
use thiserror::Error;

const MAX_TOTAL_DEGREE: usize = 32;
const MAX_GRID_POINTS: usize = 1 << 20;
const REFERENCE_STEPS: usize = 32;
const ROUNDING: f64 = 64.0 * f64::EPSILON;

/// Grid resolution, exchange budget, and relative ripple tolerance.
#[derive(Clone, Copy, Debug, Default)]
pub struct RemezLimits {
    grid_points: Option<usize>,
    max_iterations: Option<usize>,
    relative_tolerance: Option<f64>,
}

impl RemezLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            grid_points: None,
            max_iterations: None,
            relative_tolerance: None,
        }
    }

    /// Includes both endpoints. Defaults to 4097.
    #[must_use]
    pub const fn with_grid_points(mut self, grid_points: usize) -> Self {
        self.grid_points = Some(grid_points);
        self
    }

    /// Caps reference exchanges.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = Some(max_iterations);
        self
    }

    /// Bounds the relative deficit of each alternating peak from the grid maximum.
    /// Defaults to 1e-6 and must be finite and strictly between zero and one.
    #[must_use]
    pub const fn with_relative_tolerance(mut self, relative_tolerance: f64) -> Self {
        self.relative_tolerance = Some(relative_tolerance);
        self
    }
}

/// Measured residuals, not an exact or continuous minimax certificate.
#[derive(Clone, Debug, PartialEq)]
pub struct RemezGridCertificate {
    pub grid_points: usize,
    /// The largest observed absolute residual across the entire sample grid.
    pub max_abs_error: f64,
    /// Positive numerical lower bound for the denominator on the full interval,
    /// when its constant Chebyshev coefficient is normalized to one.
    pub denominator_lower_bound: f64,
    pub alternation: RemezAlternation,
}

/// The form of the measured grid certificate.
#[derive(Clone, Debug, PartialEq)]
pub enum RemezAlternation {
    /// Ordered `(x, target(x) - approximation(x))` grid extrema.
    Equioscillation(Vec<(f64, f64)>),
    /// The grid maximum is at most 64 machine epsilons times the sampled target norm.
    /// This does not assert exact equality or alternating signs.
    RoundoffLimited,
}

#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum RemezError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("interval must have finite, increasing endpoints and a finite width")]
    InvalidInterval,
    #[error("the combined degree exceeds {MAX_TOTAL_DEGREE}")]
    DegreeLimit,
    #[error("grid needs {minimum} to {MAX_GRID_POINTS} points, got {actual}")]
    InvalidGridSize { minimum: usize, actual: usize },
    #[error("the interval and grid size do not give distinct floating-point grid points")]
    GridResolution,
    #[error("relative ripple tolerance must be finite and strictly between zero and one")]
    InvalidTolerance,
    #[error("target is not finite at {x}")]
    NonFiniteTarget { x: f64 },
    #[error("non-finite residual at {x}")]
    NonFiniteResidual { x: f64 },
    #[error("could not establish a pole-free denominator on the interval")]
    DenominatorNotCertified,
    #[error("reference equations did not converge within {REFERENCE_STEPS} steps")]
    ReferenceNotConverged,
    #[error("found {found} alternating extrema, need {required}")]
    InsufficientAlternation { found: usize, required: usize },
    #[error("grid equioscillation not verified after {iterations} reference exchanges")]
    NonConvergence { iterations: usize },
    #[error("reference system decomposition failed: {0}")]
    ReferenceSystem(#[from] NumericDecompositionError),
}

/// A polynomial or pole-free rational approximation on the fitted interval.
#[derive(Clone, Debug)]
pub struct RemezApproximation {
    interval: (f64, f64),
    fraction: Fraction,
    certificate: RemezGridCertificate,
}

impl RemezApproximation {
    /// Evaluates on the fitted interval. Returns `None` outside it or on overflow.
    pub fn evaluate(&self, x: f64) -> Option<f64> {
        if !(self.interval.0..=self.interval.1).contains(&x) {
            return None;
        }
        let value = self.fraction.evaluate(normalize(self.interval, x));
        value.is_finite().then_some(value)
    }

    pub const fn certificate(&self) -> &RemezGridCertificate {
        &self.certificate
    }
}

/// Fits a degree-at-most-`degree` polynomial to a real target by Remez exchange.
///
/// # Errors
/// See [`remez_rational`] for input, sampling, and convergence failures.
pub fn remez_polynomial(
    target: impl FnMut(f64) -> f64,
    interval: (f64, f64),
    degree: usize,
    limits: RemezLimits,
) -> Result<RemezApproximation, RemezError> {
    remez_rational(target, interval, degree, 0, limits)
}

/// Fits a rational function of type `(numerator_degree, denominator_degree)`
/// using absolute error on an equally spaced grid. The target should be
/// continuous and is sampled only once at each grid point.
///
/// # Errors
/// Rejects invalid intervals, tolerances, degrees (sum > 32), unresolvable grids,
/// and non-finite samples. The grid needs at least `(numerator_degree +
/// denominator_degree + 2)^2` points. A fit without a numerical pole exclusion
/// or grid certificate returns a typed failure rather than a partial result.
pub fn remez_rational(
    target: impl FnMut(f64) -> f64,
    interval: (f64, f64),
    numerator_degree: usize,
    denominator_degree: usize,
    limits: RemezLimits,
) -> Result<RemezApproximation, RemezError> {
    let (a, b) = interval;
    if !(a.is_finite() && b.is_finite() && a < b && (b - a).is_finite()) {
        return Err(RemezError::InvalidInterval);
    }
    let degree = numerator_degree
        .checked_add(denominator_degree)
        .filter(|&degree| degree <= MAX_TOTAL_DEGREE)
        .ok_or(RemezError::DegreeLimit)?;
    let count = degree + 2;
    let grid_points = limits.grid_points.unwrap_or(4097);
    let minimum = count * count;
    if !(minimum..=MAX_GRID_POINTS).contains(&grid_points) {
        return Err(RemezError::InvalidGridSize {
            minimum,
            actual: grid_points,
        });
    }
    let tolerance = limits.relative_tolerance.unwrap_or(1e-6);
    if !(0.0 < tolerance && tolerance < 1.0) {
        return Err(RemezError::InvalidTolerance);
    }
    let iterations = limits.max_iterations.unwrap_or(usize::MAX);
    if iterations == 0 {
        return Err(RemezError::NonConvergence { iterations });
    }
    let grid = sample_grid(interval, grid_points, target)?;
    let norm = grid
        .iter()
        .map(|sample| sample.value.abs())
        .fold(0.0, f64::max);
    let scale = if norm > 0.0 { norm } else { 1.0 };
    let mut nodes: Vec<_> = (0..count)
        .map(|i| {
            let angle = PI * i as f64 / (count - 1) as f64;
            ((grid_points - 1) as f64 * (1.0 - angle.cos()) * 0.5).round() as usize
        })
        .collect();
    let mut denominator = vec![1.0];
    for _ in 0..iterations {
        symrs_core::check_cancelled()?;
        let fraction = fit_reference(&grid, &nodes, numerator_degree, denominator, scale)?;
        let denominator_lower_bound = pole_free_bound(&fraction.denominator, &grid)?;
        let residuals = grid
            .iter()
            .map(|sample| {
                let error = sample.value - fraction.evaluate(sample.t);
                error
                    .is_finite()
                    .then_some(error)
                    .ok_or(RemezError::NonFiniteResidual { x: sample.x })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let max_abs_error = residuals
            .iter()
            .map(|error| error.abs())
            .fold(0.0, f64::max);
        let alternation = if max_abs_error <= ROUNDING * norm {
            RemezAlternation::RoundoffLimited
        } else {
            nodes = exchange(&residuals, count)?;
            if nodes
                .iter()
                .any(|&i| (max_abs_error - residuals[i].abs()) / max_abs_error > tolerance)
            {
                denominator = fraction.denominator;
                continue;
            }
            RemezAlternation::Equioscillation(
                nodes.iter().map(|&i| (grid[i].x, residuals[i])).collect(),
            )
        };
        let certificate = RemezGridCertificate {
            grid_points,
            max_abs_error,
            denominator_lower_bound,
            alternation,
        };
        return Ok(RemezApproximation {
            interval,
            fraction,
            certificate,
        });
    }
    Err(RemezError::NonConvergence { iterations })
}

struct Sample {
    x: f64,
    t: f64,
    value: f64,
}

fn sample_grid(
    interval: (f64, f64),
    count: usize,
    mut target: impl FnMut(f64) -> f64,
) -> Result<Vec<Sample>, RemezError> {
    let (a, b) = interval;
    let width = b - a;
    let mut grid: Vec<Sample> = (0..count)
        .map(|i| {
            let x = if i == count - 1 {
                b
            } else {
                width.mul_add(i as f64 / (count - 1) as f64, a)
            };
            Sample {
                x,
                t: normalize(interval, x),
                value: 0.0,
            }
        })
        .collect();
    if grid
        .windows(2)
        .any(|pair| pair[0].x >= pair[1].x || pair[0].t >= pair[1].t)
    {
        return Err(RemezError::GridResolution);
    }
    for sample in &mut grid {
        sample.value = target(sample.x);
        if !sample.value.is_finite() {
            return Err(RemezError::NonFiniteTarget { x: sample.x });
        }
    }
    Ok(grid)
}

fn normalize((a, b): (f64, f64), x: f64) -> f64 {
    2.0 * ((x - a) / (b - a)) - 1.0
}

#[derive(Clone, Debug)]
struct Fraction {
    numerator: Vec<f64>,
    denominator: Vec<f64>,
    scale: f64,
}

impl Fraction {
    fn scaled_value(&self, t: f64) -> f64 {
        clenshaw(&self.numerator, t) / clenshaw(&self.denominator, t)
    }

    fn evaluate(&self, t: f64) -> f64 {
        self.scaled_value(t) * self.scale
    }
}

fn fit_reference(
    grid: &[Sample],
    nodes: &[usize],
    m: usize,
    mut denominator: Vec<f64>,
    scale: f64,
) -> Result<Fraction, RemezError> {
    let size = nodes.len();
    let mut ripple = 0.0;
    let reference: Vec<_> = nodes
        .iter()
        .enumerate()
        .map(|(i, &index)| {
            let sample = &grid[index];
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            (sample, sign, chebyshev_row(sample.t))
        })
        .collect();
    for _ in 0..REFERENCE_STEPS {
        // Newton on P - (f - sE)Q = 0, with Q_0 = 1 and unknown increment δE.
        let rhs: Vec<_> = reference
            .iter()
            .map(|&(sample, sign, _)| sample.value / scale - sign * ripple)
            .collect();
        let mut entries = Vec::with_capacity(size * size);
        for (i, (sample, sign, basis)) in reference.iter().enumerate() {
            entries.extend_from_slice(&basis[..=m]);
            entries.extend(basis[1..size - m - 1].iter().map(|t| -rhs[i] * t));
            entries.push(sign * clenshaw(&denominator, sample.t));
        }
        let system =
            DenseMatrix::new(size, size, entries).map_err(NumericDecompositionError::from)?;
        let solution = solve_reference(&system, &rhs)?;
        ripple += solution[size - 1];
        let fraction = Fraction {
            numerator: solution[..=m].to_vec(),
            denominator: std::iter::once(1.0)
                .chain(solution[m + 1..size - 1].iter().copied())
                .collect(),
            scale,
        };
        if reference.iter().all(|&(sample, sign, _)| {
            (sample.value / scale - fraction.scaled_value(sample.t) - sign * ripple).abs()
                <= ROUNDING
        }) {
            return Ok(fraction);
        }
        denominator = fraction.denominator;
    }
    Err(RemezError::ReferenceNotConverged)
}

fn solve_reference(system: &DenseMatrix<f64>, rhs: &[f64]) -> Result<Vec<f64>, RemezError> {
    let svd = thin_svd(system, DecompositionOptions::default())?;
    let rank_floor = ROUNDING * svd.singular_values[0];
    // A degree-defective rational can make the reference system rank deficient.
    // The truncated SVD solves for the minimum-norm update; the caller checks residuals.
    let mut solution = vec![0.0; rhs.len()];
    for (i, &sigma) in svd
        .singular_values
        .iter()
        .enumerate()
        .take_while(|&(_, &s)| s > rank_floor)
    {
        let component = rhs
            .iter()
            .enumerate()
            .map(|(j, value)| svd.u[(j, i)] * value)
            .sum::<f64>()
            / sigma;
        for (j, value) in solution.iter_mut().enumerate() {
            *value = svd.v_t[(i, j)].mul_add(component, *value);
        }
    }
    Ok(solution)
}

fn chebyshev_row(t: f64) -> [f64; MAX_TOTAL_DEGREE + 1] {
    let mut row = [0.0; MAX_TOTAL_DEGREE + 1];
    (row[0], row[1]) = (1.0, t);
    for k in 2..row.len() {
        row[k] = (2.0 * t).mul_add(row[k - 1], -row[k - 2]);
    }
    row
}

fn clenshaw(coefficients: &[f64], t: f64) -> f64 {
    let (mut next, mut after) = (0.0, 0.0);
    for &coefficient in coefficients[1..].iter().rev() {
        (next, after) = ((2.0 * t).mul_add(next, coefficient - after), next);
    }
    t.mul_add(next, coefficients[0] - after)
}

fn pole_free_bound(denominator: &[f64], grid: &[Sample]) -> Result<f64, RemezError> {
    if denominator.len() == 1 {
        return Ok(1.0);
    }
    // |T′_k| <= k² on [-1,1]. Each position is within half the maximum
    // mesh spacing of a sample; include a rounding margin for Clenshaw.
    let mesh = grid
        .windows(2)
        .map(|pair| pair[1].t - pair[0].t)
        .fold(0.0, f64::max);
    let derivative_bound: f64 = denominator
        .iter()
        .enumerate()
        .map(|(k, q)| (k * k) as f64 * q.abs())
        .sum();
    let rounding_margin = ROUNDING
        * (denominator.len().pow(2) as f64)
        * denominator.iter().map(|q| q.abs()).sum::<f64>();
    let margin = mesh * 0.5 * derivative_bound + rounding_margin;
    let bound = grid.iter().fold(f64::INFINITY, |lower, sample| {
        let value = clenshaw(denominator, sample.t);
        if value.is_finite() {
            lower.min(value)
        } else {
            f64::NEG_INFINITY
        }
    }) - margin;
    if bound > 0.0 {
        Ok(bound)
    } else {
        Err(RemezError::DenominatorNotCertified)
    }
}

fn exchange(errors: &[f64], count: usize) -> Result<Vec<usize>, RemezError> {
    let peaks = alternating_peaks(errors, (0..errors.len()).filter(|&i| errors[i] != 0.0));
    if peaks.len() < count {
        return Err(RemezError::InsufficientAlternation {
            found: peaks.len(),
            required: count,
        });
    }
    let mut amplitudes: Vec<_> = peaks.iter().map(|&i| errors[i].abs()).collect();
    amplitudes.sort_unstable_by(f64::total_cmp);
    // Maximize the weakest retained peak, then keep a window containing a global peak.
    let above = |threshold: f64| {
        let retained = peaks
            .iter()
            .copied()
            .filter(|&i| errors[i].abs() >= threshold);
        alternating_peaks(errors, retained)
    };
    let boundary = amplitudes.partition_point(|&threshold| above(threshold).len() >= count);
    let strongest_run = above(amplitudes[boundary - 1]);
    let strongest = (0..strongest_run.len())
        .max_by(|&i, &j| {
            errors[strongest_run[i]]
                .abs()
                .total_cmp(&errors[strongest_run[j]].abs())
        })
        .expect("exchange has enough extrema");
    let start = strongest
        .saturating_sub(count / 2)
        .min(strongest_run.len() - count);
    Ok(strongest_run[start..start + count].to_vec())
}

fn alternating_peaks(errors: &[f64], indices: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut peaks: Vec<usize> = Vec::new();
    for i in indices {
        match peaks.last_mut() {
            Some(last) if errors[*last].is_sign_positive() == errors[i].is_sign_positive() => {
                if errors[i].abs() > errors[*last].abs() {
                    *last = i;
                }
            }
            _ => peaks.push(i),
        }
    }
    peaks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polynomial_ripple_matches_a_known_minimax_fit() {
        let target = |x: f64| (x - 1.0).powi(2);
        let fit = remez_polynomial(target, (-1.0, 3.0), 1, RemezLimits::default()).unwrap();
        assert!((fit.evaluate(0.0).unwrap() - 2.0).abs() < 1e-12);
        assert!(fit.evaluate(4.0).is_none());
        assert!((fit.certificate().max_abs_error - 2.0).abs() < 1e-12);
        check_ripple(&fit, target, 3);
    }

    #[test]
    fn rational_exchange_balances_true_residuals() {
        let limits = RemezLimits::default();
        let interval = (-1.0, 1.0);
        let fit = remez_rational(f64::exp, interval, 2, 1, limits).unwrap();
        check_ripple(&fit, f64::exp, 5);
        assert!(fit.certificate().denominator_lower_bound > 0.0);
        let polynomial = remez_polynomial(f64::exp, interval, 2, limits).unwrap();
        assert!(fit.certificate().max_abs_error < polynomial.certificate().max_abs_error);
        let reciprocal = |x: f64| 1.0 / (2.0 + x);
        let fit = remez_rational(reciprocal, interval, 0, 1, limits).unwrap();
        assert_eq!(
            fit.certificate().alternation,
            RemezAlternation::RoundoffLimited
        );
        assert!((fit.evaluate(0.125).unwrap() - reciprocal(0.125)).abs() < 1e-14);
        let defective = remez_rational(|_| 2.0, interval, 2, 2, limits).unwrap();
        assert_eq!(
            defective.certificate().alternation,
            RemezAlternation::RoundoffLimited
        );
    }

    #[test]
    fn rejects_poles_between_positive_denominator_samples() {
        let grid = sample_grid((-1.0, 1.0), 5, |_| 0.0).unwrap();
        // (t - 0.04)(t - 0.06), with its constant Chebyshev coefficient normalized.
        let q = [1.0, -0.1 / 0.5024, 0.5 / 0.5024];
        assert!(grid.iter().all(|p| clenshaw(&q, p.t) > 0.0));
        assert_eq!(
            pole_free_bound(&q, &grid),
            Err(RemezError::DenominatorNotCertified)
        );
    }

    #[test]
    fn rejects_bad_inputs_and_reports_exhausted_exchange_budget() {
        let limits = RemezLimits::default();
        let interval = (-1.0, 1.0);
        for (result, expected) in [
            (
                remez_polynomial(f64::exp, (1.0, 1.0), 0, limits),
                RemezError::InvalidInterval,
            ),
            (
                remez_rational(f64::exp, interval, usize::MAX, 1, limits),
                RemezError::DegreeLimit,
            ),
            (
                remez_polynomial(f64::exp, (1.0, 1.0_f64.next_up()), 0, limits),
                RemezError::GridResolution,
            ),
            (
                remez_polynomial(|_| f64::NAN, interval, 0, limits),
                RemezError::NonFiniteTarget { x: -1.0 },
            ),
            (
                remez_polynomial(f64::exp, interval, 3, limits.with_max_iterations(1)),
                RemezError::NonConvergence { iterations: 1 },
            ),
        ] {
            assert_eq!(result.unwrap_err(), expected);
        }
    }

    fn check_ripple(fit: &RemezApproximation, target: impl Fn(f64) -> f64, count: usize) {
        let certificate = fit.certificate();
        let RemezAlternation::Equioscillation(extrema) = &certificate.alternation else {
            panic!("expected a nonzero, alternating ripple");
        };
        assert_eq!(extrema.len(), count);
        assert!(
            extrema
                .windows(2)
                .all(|p| p[0].0 < p[1].0 && p[0].1.is_sign_positive() != p[1].1.is_sign_positive())
        );
        for &(x, error) in extrema {
            assert_eq!(target(x) - fit.evaluate(x).unwrap(), error);
            assert!((1.0 - error.abs() / certificate.max_abs_error).abs() <= 1e-6);
        }
    }
}
