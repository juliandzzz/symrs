//! Floating-point Clenshaw–Curtis rules and adaptive Gauss–Kronrod integration.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::PI;

use thiserror::Error;

/// A numerical estimate and its absolute error indicator, not an enclosure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadratureEstimate {
    pub value: f64,
    pub absolute_error: f64,
}

/// Input, sampling, or convergence failure in numerical quadrature.
#[derive(Clone, Copy, Debug, Error, PartialEq)]
pub enum NumericalQuadratureError {
    #[error("Clenshaw–Curtis requires between 1 and 4096 nodes")]
    NodeCount,
    #[error("quadrature requires finite, strictly increasing endpoints")]
    Interval,
    #[error("tolerances must be finite and nonnegative, with at least one positive")]
    Tolerance,
    #[error("quadrature requires a positive panel budget")]
    PanelBudget,
    #[error("interval width is too small to represent the Gauss–Kronrod half-width")]
    IntervalResolution,
    #[error("integrand is not finite at {0}")]
    NonFiniteSample(f64),
    #[error("quadrature arithmetic overflowed")]
    Overflow,
    #[error("Gauss–Kronrod did not meet the requested tolerance with the available refinement")]
    Unconverged(QuadratureEstimate),
}

/// Returns ascending Chebyshev–Lobatto nodes and Clenshaw–Curtis weights on `[-1, 1]`.
pub fn clenshaw_curtis(count: usize) -> Result<Vec<(f64, f64)>, NumericalQuadratureError> {
    if !(1..=4096).contains(&count) {
        return Err(NumericalQuadratureError::NodeCount);
    }
    if count == 1 {
        return Ok(vec![(0.0, 2.0)]);
    }
    let n = count - 1;
    let width = n as f64;
    let even = n.is_multiple_of(2);
    let edge = (width * width - if even { 1.0 } else { 0.0 }).recip();
    let mut rule = Vec::with_capacity(count);
    rule.push((-1.0, edge));
    for j in 1..n {
        let angle = PI * j as f64 / width;
        let mut weight = 1.0;
        for k in 1..=(n - 1) / 2 {
            let harmonic = (2 * k) as f64;
            weight -= 2.0 * (harmonic * angle).cos() / (harmonic * harmonic - 1.0);
        }
        if even {
            weight -= (width * angle).cos() * edge;
        }
        rule.push((-angle.cos(), 2.0 * weight / width));
    }
    rule.push((1.0, edge));
    Ok(rule)
}

/// Integrates a real function using adaptive embedded Gauss 7 / Kronrod 15.
///
/// Bisects the panel with the largest estimated error until the sum of panel
/// indicators meets `max(abs_tol, rel_tol * abs(value))`. The indicator is
/// heuristic; finite sampling cannot detect features missed by all rule nodes.
pub fn adaptive_gauss_kronrod(
    mut evaluate: impl FnMut(f64) -> f64,
    lower: f64,
    upper: f64,
    abs_tol: f64,
    rel_tol: f64,
    max_panels: usize,
) -> Result<QuadratureEstimate, NumericalQuadratureError> {
    if !(lower.is_finite() && upper.is_finite() && lower < upper) {
        return Err(NumericalQuadratureError::Interval);
    }
    if !(abs_tol.is_finite() && rel_tol.is_finite() && abs_tol >= 0.0 && rel_tol >= 0.0)
        || abs_tol.max(rel_tol) == 0.0
    {
        return Err(NumericalQuadratureError::Tolerance);
    }
    if max_panels == 0 {
        return Err(NumericalQuadratureError::PanelBudget);
    }
    let first = panel(&mut evaluate, lower, upper)?;
    let mut total = first.estimate;
    let mut panels = BinaryHeap::from([first]);
    while total.absolute_error > abs_tol.max(rel_tol * total.value.abs()) {
        if panels.len() == max_panels {
            return Err(NumericalQuadratureError::Unconverged(total));
        }
        let worst = panels.pop().expect("at least one active quadrature panel");
        let middle = worst.lower.midpoint(worst.upper);
        if middle == worst.lower || middle == worst.upper {
            return Err(NumericalQuadratureError::Unconverged(total));
        }
        let left = panel(&mut evaluate, worst.lower, middle)?;
        let right = panel(&mut evaluate, middle, worst.upper)?;
        total.value =
            total.value - worst.estimate.value + left.estimate.value + right.estimate.value;
        let error = total.absolute_error - worst.estimate.absolute_error
            + left.estimate.absolute_error
            + right.estimate.absolute_error;
        if !total.value.is_finite() || !error.is_finite() {
            return Err(NumericalQuadratureError::Overflow);
        }
        total.absolute_error = error.max(0.0);
        panels.push(left);
        panels.push(right);
    }
    Ok(total)
}

#[derive(Clone, Copy, Debug)]
struct Panel {
    lower: f64,
    upper: f64,
    estimate: QuadratureEstimate,
}

impl PartialEq for Panel {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Panel {}

impl PartialOrd for Panel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Panel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.estimate
            .absolute_error
            .total_cmp(&other.estimate.absolute_error)
    }
}

fn panel(
    evaluate: &mut impl FnMut(f64) -> f64,
    lower: f64,
    upper: f64,
) -> Result<Panel, NumericalQuadratureError> {
    let center = lower.midpoint(upper);
    let width = upper - lower;
    let half = if width.is_finite() {
        width * 0.5
    } else {
        upper * 0.5 - lower * 0.5
    };
    if half == 0.0 {
        return Err(NumericalQuadratureError::IntervalResolution);
    }
    let at_center = sample(evaluate, center)?;
    let mut gauss = GAUSS_WEIGHTS[3] * at_center;
    let mut kronrod = KRONROD_WEIGHTS[7] * at_center;
    let mut absolute = KRONROD_WEIGHTS[7] * at_center.abs();
    let mut values = [(0.0, 0.0); 7];
    for (i, &node) in KRONROD_NODES.iter().enumerate() {
        let delta = half * node;
        let left = sample(evaluate, center - delta)?;
        let right = sample(evaluate, center + delta)?;
        values[i] = (left, right);
        let k = KRONROD_WEIGHTS[i];
        kronrod += k * left + k * right;
        absolute += k * left.abs() + k * right.abs();
        if i % 2 == 1 {
            let g = GAUSS_WEIGHTS[i / 2];
            gauss += g * left + g * right;
        }
    }
    let mean = kronrod * 0.5;
    let deviation = |value: f64, weight: f64| (weight * value - weight * mean).abs();
    let variation = deviation(at_center, KRONROD_WEIGHTS[7])
        + values
            .iter()
            .zip(KRONROD_WEIGHTS)
            .map(|(&(left, right), weight)| deviation(left, weight) + deviation(right, weight))
            .sum::<f64>();
    let (variation, absolute) = (variation * half, absolute * half);
    if !variation.is_finite() || !absolute.is_finite() {
        return Err(NumericalQuadratureError::Overflow);
    }
    let estimate = QuadratureEstimate {
        value: kronrod * half,
        absolute_error: embedded_error((gauss - kronrod).abs() * half, variation, absolute),
    };
    if !estimate.value.is_finite() || !estimate.absolute_error.is_finite() {
        return Err(NumericalQuadratureError::Overflow);
    }
    Ok(Panel {
        lower,
        upper,
        estimate,
    })
}

fn sample(evaluate: &mut impl FnMut(f64) -> f64, x: f64) -> Result<f64, NumericalQuadratureError> {
    let value = evaluate(x);
    if !value.is_finite() {
        return Err(NumericalQuadratureError::NonFiniteSample(x));
    }
    Ok(value)
}

fn embedded_error(difference: f64, variation: f64, absolute: f64) -> f64 {
    // QUADPACK QK15 scales the embedded difference by the mean absolute deviation.
    let scaled = if variation > 0.0 && difference > 0.0 {
        variation * (200.0 * (difference / variation)).powf(1.5).min(1.0)
    } else {
        difference
    };
    scaled.max(50.0 * f64::EPSILON * absolute)
}

const KRONROD_NODES: [f64; 7] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_5,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
];

const KRONROD_WEIGHTS: [f64; 8] = [
    0.022_935_322_010_529_22,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_2,
    0.140_653_259_715_525_9,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_8,
];

const GAUSS_WEIGHTS: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_7,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clenshaw_curtis_moments() {
        for count in 2_i32..=12 {
            let rule = clenshaw_curtis(usize::try_from(count).unwrap()).unwrap();
            for degree in 0..count {
                let estimate: f64 = rule.iter().map(|(x, w)| x.powi(degree) * w).sum();
                let exact = if degree % 2 == 0 {
                    2.0 / f64::from(degree + 1)
                } else {
                    0.0
                };
                assert!(
                    (estimate - exact).abs() < 5e-15,
                    "{count} nodes, degree {degree}"
                );
            }
        }
    }

    #[test]
    fn gauss_kronrod_uses_the_kronrod_degree_and_validates_samples() {
        let estimate = adaptive_gauss_kronrod(|x| x.powi(22), -1.0, 1.0, 0.2, 0.0, 1).unwrap();
        assert!((estimate.value - 2.0 / 23.0).abs() < 5e-16);
        assert!(estimate.absolute_error > 0.0);
        assert_eq!(
            adaptive_gauss_kronrod(f64::sqrt, -1.0, 1.0, 1e-2, 0.0, 0),
            Err(NumericalQuadratureError::PanelBudget)
        );
        assert!(matches!(
            adaptive_gauss_kronrod(f64::sqrt, -1.0, 1.0, 1e-2, 0.0, 1),
            Err(NumericalQuadratureError::NonFiniteSample(_))
        ));
    }

    #[test]
    fn gauss_kronrod_refines_at_an_interior_cusp() {
        let integrand = |x: f64| (x - 0.37).abs();
        let real = integrand(0.0).powi(2).midpoint(integrand(1.0).powi(2));
        assert!(matches!(
            adaptive_gauss_kronrod(integrand, 0.0, 1.0, 1e-12, 0.0, 1),
            Err(NumericalQuadratureError::Unconverged(_))
        ));
        let estimate = adaptive_gauss_kronrod(integrand, 0.0, 1.0, 1e-12, 0.0, 128).unwrap();
        assert!((estimate.value - real).abs() < 1e-12, "{estimate:?}");
        assert!(estimate.absolute_error <= 1e-12);
    }
}
