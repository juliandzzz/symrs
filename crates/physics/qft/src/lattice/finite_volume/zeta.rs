use std::f64::consts::PI;

use symrs::math::approximation::quadrature::numerical::adaptive_gauss_kronrod;

use super::FiniteVolumeError;
use super::geometry::{Frame, Harmonic, norm_squared};

/// Floating-point result, with a non-certified absolute error indicator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LuscherZetaEstimate {
    /// Normalized zeta value (or the rest-frame S-wave with its zero pole removed).
    pub value: f64,
    /// Gaussian tail budgets, quadrature indicator and a roundoff allowance.
    /// This is not an interval enclosure, particularly near a pole.
    pub absolute_error_estimate: f64,
    /// Inclusive max-norm cutoff for the (reindexed) direct integer mesh.
    pub direct_cutoff: i32,
    /// Inclusive max-norm cutoff for the reciprocal integer mesh.
    pub reciprocal_cutoff: i32,
}

/// Evaluate the normalized `Z_lm(1; q_squared)` using the exact Poisson split.
///
/// Supported: `q_squared` in `[-16, 8]`, `gamma` in `[1, 2]`, with
/// `gamma = 1` at rest, and `(l,m) = (0,0)`, `l = 2, |m| ≤ 2`, or `(4,0)`.
/// Supply `gamma` independently; no dispersion relation is inferred.
/// The real quadrupole components for `m = -2,-1,0,1,2` are proportional
/// to `xy`, `yz`, `2z²−x²−y²`, `xz`, and `x²−y²`, respectively, with
/// positive normalization to unit angular norm.
/// The axial degree-four component uses `Y_40 = 3 P_4(cos θ)/sqrt(4π)`.
///
/// At rest with `(l,m) = (0,0)`, `subtract_zero_mode` removes the Laurent
/// pole `−1/(sqrt(4π) q_squared)`, including the finite value at zero.
/// All other free shells are excluded within floating-point resolution,
/// even for harmonics in which symmetry can cancel the pole residue.
///
/// `abs_tol` (at least `1e-14`) budgets the lattice tails and quadrature;
/// it does not bound floating-point error or guarantee conditioning.
///
/// # Errors
/// Returns an error for unsupported inputs, a free shell, overflow, or
/// failure to meet the quadrature budget.
pub fn luscher_zeta(
    q_squared: f64,
    momentum: [i32; 3],
    gamma: f64,
    l: i32,
    m: i32,
    subtract_zero_mode: bool,
    abs_tol: f64,
) -> Result<LuscherZetaEstimate, FiniteVolumeError> {
    if !(-16.0..=8.0).contains(&q_squared) {
        return Err(FiniteVolumeError::QSquared);
    }
    if !abs_tol.is_finite() || abs_tol < 1e-14 {
        return Err(FiniteVolumeError::Tolerance);
    }
    let frame = Frame::new(momentum, gamma)?;
    let harmonic = Harmonic::new(l, m)?;
    if subtract_zero_mode && !(frame.at_rest() && harmonic == Harmonic::Scalar) {
        return Err(FiniteVolumeError::ZeroModeSubtraction);
    }

    let budget = 0.25 * abs_tol;
    let direct = choose_cutoff(budget, |shell| {
        direct_tail(shell, &frame, harmonic, q_squared)
    });
    let reciprocal = choose_cutoff(budget, |shell| {
        reciprocal_tail(shell, &frame, harmonic, q_squared)
    });
    let (direct_value, direct_roundoff) = sum_direct(
        &frame,
        harmonic,
        q_squared,
        direct.radius,
        subtract_zero_mode,
    )?;
    let prefactor = frame.gamma() * PI * PI.sqrt();
    let images = reciprocal_images(&frame, harmonic, reciprocal.radius);
    let scalar_zero_mode = if harmonic == Harmonic::Scalar {
        prefactor * harmonic.value([0.0; 3])
    } else {
        0.0
    };
    let degree = harmonic.degree();
    let fourier_sign = if degree == 2 { -1.0 } else { 1.0 };
    let image_prefactor = 2.0 * prefactor * fourier_sign * PI.powi(degree);
    let quadrature = adaptive_gauss_kronrod(
        |s| {
            reciprocal_integrand(
                s,
                q_squared,
                &images,
                degree + 1,
                image_prefactor,
                scalar_zero_mode,
            )
        },
        0.0,
        1.0,
        budget,
        0.0,
        256,
    )?;
    let value = direct_value + quadrature.value - 2.0 * scalar_zero_mode;
    let absolute_error_estimate = direct.tail
        + reciprocal.tail
        + quadrature.absolute_error
        + direct_roundoff
        + 8.0 * f64::EPSILON * (quadrature.value.abs() + 2.0 * scalar_zero_mode);
    if !(value.is_finite() && absolute_error_estimate.is_finite()) {
        return Err(FiniteVolumeError::Overflow);
    }
    Ok(LuscherZetaEstimate {
        value,
        absolute_error_estimate,
        direct_cutoff: direct.radius,
        reciprocal_cutoff: reciprocal.radius,
    })
}

struct Cutoff {
    radius: i32,
    tail: f64,
}

fn choose_cutoff(budget: f64, tail_at: impl Fn(f64) -> f64) -> Cutoff {
    (0..=32)
        .find_map(|radius| {
            let tail = tail_at(f64::from(radius + 1));
            (tail <= budget).then_some(Cutoff { radius, tail })
        })
        .expect("at shell 33 both Gaussian majorants are below 1e-16 for the supported inputs")
}

fn direct_tail(shell: f64, frame: &Frame, harmonic: Harmonic, q_squared: f64) -> f64 {
    let q_upper = q_squared.max(0.0);
    let gamma_squared = frame.gamma().powi(2);
    // Integer shell max-norm j has 24j²+2 points and |r| >= (j-1/2)/gamma.
    let lower_norm = (shell - 0.5).powi(2) / gamma_squared;
    let gap = lower_norm - q_upper;
    let growth = (harmonic.degree() - 2).max(0);
    let ratio = (1.0 + shell.recip()).powi(2)
        * (1.0 + (shell - 0.5).recip()).powi(growth)
        * (-2.0 * shell / gamma_squared).exp();
    if lower_norm < 1.0 || gap <= 0.0 || ratio >= 1.0 {
        return f64::INFINITY;
    }
    // The full envelope u^(l/2) exp(-u)/(u-q_upper) is nonincreasing for u >= 1.
    // Between shells only the power u^(l/2-1) can grow (for l=4), since u/(u-q_upper) decreases.
    shell_size(shell) * (-gap).exp() * harmonic.envelope(lower_norm) / gap / (1.0 - ratio)
}

fn reciprocal_tail(shell: f64, frame: &Frame, harmonic: Harmonic, q_squared: f64) -> f64 {
    let lower_norm = shell.powi(2);
    let upper_norm = 3.0 * frame.gamma().powi(2) * lower_norm;
    let pi_squared = PI * PI;
    let degree = harmonic.degree();
    // t^(-l-3/2) exp(-π² |b|²/t) increases on (0, 1] for l <= 4 and |b| >= 1.
    let ratio = (1.0 + shell.recip()).powi(2 + degree) * (-pi_squared * (2.0 * shell + 1.0)).exp();
    frame.gamma()
        * PI
        * PI.sqrt()
        * PI.powi(degree)
        * shell_size(shell)
        * harmonic.envelope(upper_norm)
        * (q_squared.max(0.0) - pi_squared * lower_norm).exp()
        / (1.0 - ratio)
}

fn shell_size(shell: f64) -> f64 {
    24.0 * shell.powi(2) + 2.0
}

fn sum_direct(
    frame: &Frame,
    harmonic: Harmonic,
    q_squared: f64,
    radius: i32,
    subtract_zero_mode: bool,
) -> Result<(f64, f64), FiniteVolumeError> {
    let mut sum = CompensatedSum::default();
    let mut condition_scale = 0.0;
    for n in integer_cube(radius) {
        if subtract_zero_mode && n == [0; 3] {
            let term = -harmonic.value([0.0; 3]) * expm1_over_argument(q_squared);
            sum.add(term);
            condition_scale += term.abs();
            continue;
        }
        let r = frame.direct(n);
        let norm = norm_squared(r);
        let denominator = norm - q_squared;
        let scale = norm.max(q_squared.abs());
        if denominator.abs() <= 32.0 * f64::EPSILON * scale {
            return Err(FiniteVolumeError::FreeShell { shell: norm });
        }
        let exponential = (-denominator).exp();
        let term = harmonic.value(r) * exponential / denominator;
        sum.add(term);
        // Allow for cancellation in |r|²−q² and in the harmonic, not just summation.
        let absolute_scale = harmonic.envelope(norm) * exponential / denominator.abs();
        condition_scale += absolute_scale * (1.0 + scale + scale / denominator.abs());
    }
    Ok((sum.total(), 32.0 * f64::EPSILON * condition_scale))
}

fn reciprocal_images(frame: &Frame, harmonic: Harmonic, radius: i32) -> Vec<(f64, f64)> {
    integer_cube(radius)
        .filter(|k| *k != [0; 3])
        .map(|k| {
            let (b, phase) = frame.reciprocal(k);
            (PI * PI * norm_squared(b), phase * harmonic.value(b))
        })
        .collect()
}

fn reciprocal_integrand(
    s: f64,
    q_squared: f64,
    images: &[(f64, f64)],
    image_power: i32,
    image_prefactor: f64,
    scalar_zero_mode: f64,
) -> f64 {
    // t=s² regularizes the scalar zero-mode subtraction at the lower endpoint.
    let t = s * s;
    let x = t * q_squared;
    let mut sum = CompensatedSum::default();
    for &(decay, weight) in images {
        sum.add(weight * (x - decay / t).exp());
    }
    let image_sum = sum.total();
    let image_part = if image_sum == 0.0 {
        0.0
    } else {
        image_prefactor * image_sum / t.powi(image_power)
    };
    image_part + 2.0 * scalar_zero_mode * q_squared * expm1_over_argument(x)
}

fn expm1_over_argument(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.exp_m1() / x }
}

fn integer_cube(radius: i32) -> impl Iterator<Item = [i32; 3]> {
    (-radius..=radius).flat_map(move |x| {
        (-radius..=radius).flat_map(move |y| (-radius..=radius).map(move |z| [x, y, z]))
    })
}

#[derive(Default)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    fn total(&self) -> f64 {
        self.sum + self.correction
    }
}
