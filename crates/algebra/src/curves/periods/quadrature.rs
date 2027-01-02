//! Endpoint-regularized integration with an analytic discretization bound.

use std::f64::consts::{PI, TAU};

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

use super::super::CurveError;

pub(super) fn integrate_interval(
    roots: &[BigRational],
    interval: usize,
    max_panels: u32,
    tolerance: f64,
) -> Result<[f64; 2], CurveError> {
    let left = &roots[interval];
    let right = &roots[interval + 1];
    let width = chart_f64(&(right - left));
    let left_float = chart_f64(left);
    let distances: Vec<_> = roots[..interval]
        .iter()
        .chain(&roots[interval + 2..])
        .map(|root| {
            [
                chart_f64(&(left - root).abs()),
                chart_f64(&(right - root).abs()),
            ]
        })
        .collect();
    let panels = panel_count(width, &distances, max_panels, tolerance)?;
    let step = PI / f64::from(panels);
    let mut sum = [0.0; 2];
    let mut compensation = [0.0; 2];
    for node in 0..=panels {
        symrs_core::check_cancelled()?;
        let t = (0.5 * step * f64::from(node)).sin().powi(2);
        let x = width.mul_add(t, left_float);
        let product: f64 = distances
            .iter()
            .map(|&[a, b]| (1.0 - t).mul_add(a, t * b))
            .product();
        // x = left + width*sin²(theta/2) cancels both endpoint factors.
        // A lifted cycle traverses the interval once per sheet, hence the factor 2.
        let weight = if node == 0 || node == panels {
            1.0
        } else {
            2.0
        } / product.sqrt();
        for (i, sample) in [weight, weight * x].into_iter().enumerate() {
            let corrected = sample - compensation[i];
            let updated = sum[i] + corrected;
            compensation[i] = (updated - sum[i]) - corrected;
            sum[i] = updated;
        }
    }
    Ok(sum.map(|value| step * value))
}

fn panel_count(
    width: f64,
    distances: &[[f64; 2]],
    max_panels: u32,
    tolerance: f64,
) -> Result<u32, CurveError> {
    let mut alpha: f64 = 1.0;
    let mut lower_product = 1.0;
    for &[a, b] in distances {
        let min_gap = a.min(b);
        alpha = alpha.min((min_gap / width).sqrt());
        lower_product *= min_gap / 2.0;
    }
    // For |Im theta| ≤ alpha ≤ 1, cosh(alpha) - 1 ≤ alpha². The shift
    // of each distance factor from its midpoint has magnitude at most
    // width*cosh(alpha)/2; its real part stays ≥ min_gap/2.
    let magnitude_bound = 4.0 / lower_product.sqrt();
    // The half-period rule equals half the 2n-node periodic trapezoid rule.
    // Fourier coefficients decay as M*exp(-k*alpha); sum the aliased modes.
    let required = (TAU * magnitude_bound / tolerance).ln_1p();
    let mut panels = 1;
    loop {
        if 2.0 * f64::from(panels) * alpha >= required {
            return Ok(panels);
        }
        if panels >= max_panels {
            return Err(CurveError::LimitExceeded("period quadrature panels"));
        }
        panels = panels.saturating_mul(2).min(max_panels);
    }
}

fn chart_f64(value: &BigRational) -> f64 {
    value
        .to_f64()
        .expect("affine chart coordinates and distances are bounded")
}
