//! Auxiliary squared-mass flow and analytic large-mass boundary data.

use std::f64::consts::EULER_GAMMA;

use symrs_algebra::RationalFunction;
use symrs_core::Symbol;

use crate::ibp::{IntegralFamily, IntegralId, SeedBounds};

use super::{
    BoundarySeed, Complex64, DifferentialEquationSystem, EvaluationOptions, FlowError,
    IntegralEvaluator, LaurentSeries,
};

/// Auxiliary-mass DE in `z`, where every shifted squared mass is `m² + z`.
///
/// For denominators `(l + q)² - m²` and measure `d^d l/(i π^(d/2))`,
/// the Feynman prescription is `z = i η`, `η > 0`. On the positive real
/// axis this is also the usual Euclidean `+z` in the positive denominators;
/// the integral then differs from the Euclidean integral by `(-1)^sum(a_i)`.
pub struct AuxiliaryMassFlow {
    system: DifferentialEquationSystem,
}

impl AuxiliaryMassFlow {
    /// Derive the auxiliary DE of an already shifted family. Insert
    /// `m² + z` into the physical propagators in `IntegralFamily::builder`,
    /// leaving irreducible numerator lines unchanged. This rebuilds sectors
    /// that would have been scaleless before the mass shift.
    pub fn from_shifted_family(
        family: &IntegralFamily,
        basis: &[IntegralId],
        z: Symbol,
        epsilon: Symbol,
        bounds: SeedBounds,
    ) -> Result<Self, FlowError> {
        let system = DifferentialEquationSystem::from_family(family, basis, z, epsilon, bounds)?;
        Ok(Self { system })
    }

    /// Inject an auxiliary mass in both lines and derive the `[tadpole, bubble]` DE.
    pub fn equal_mass_bubble(
        rho: RationalFunction,
        mass_squared: RationalFunction,
        z: Symbol,
        epsilon: Symbol,
        bounds: SeedBounds,
    ) -> Result<Self, FlowError> {
        if rho.as_rational().is_none() || mass_squared.as_rational().is_none() {
            return Err(FlowError::InvalidInput(
                "fix the mass and kinematics before auxiliary-mass flow".into(),
            ));
        }
        let shifted_mass = mass_squared.add(&RationalFunction::variable(z.clone()))?;
        let family = IntegralFamily::equal_mass_bubble(shifted_mass, rho.neg());
        let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
        Self::from_shifted_family(&family, &basis, z, epsilon, bounds)
    }

    pub fn system(&self) -> &DifferentialEquationSystem {
        &self.system
    }

    /// Transport an analytic auxiliary-mass seed to `z = 0`, retagging the
    /// resulting boundary with the fixed kinematic coordinate for onward flow.
    /// If `z = 0` is singular, use the system directly at nonzero `z`; taking
    /// a singular endpoint limit requires a boundary-region analysis.
    pub fn physical_boundary(
        &self,
        auxiliary_seed: &BoundarySeed,
        rho: Complex64,
        options: EvaluationOptions,
    ) -> Result<(BoundarySeed, Vec<f64>), FlowError> {
        if !rho.is_finite() {
            return Err(FlowError::InvalidInput(
                "non-finite kinematic seed coordinate".into(),
            ));
        }
        let (values, errors) = IntegralEvaluator::new(&self.system, options)?
            .evaluate(auxiliary_seed, Complex64::ZERO)?;
        let error = errors.iter().copied().fold(0.0, f64::max);
        Ok((BoundarySeed::new(rho, values).with_abs_error(error), errors))
    }
}

/// Large-mass `[tadpole, bubble]` seed from a convergent expansion in
/// `rho / (mass_squared + z)`. Each term is an analytic one-loop vacuum
/// integral. The condition `|rho / (mass_squared + z)| <= 1` keeps the
/// actual geometric ratio at most 1/4 at high vacuum order.
pub fn equal_mass_bubble_seed(
    rho: Complex64,
    mass_squared: f64,
    z: Complex64,
    epsilon_order: i32,
) -> Result<BoundarySeed, FlowError> {
    let mass = z + mass_squared.into();
    let ratio = rho / mass;
    if !ratio.is_finite() || ratio.norm() > 1.0 {
        return Err(FlowError::InvalidInput(
            "large-mass bubble seed requires |rho / (m² + z)| <= 1".into(),
        ));
    }
    let tadpole = tadpole_seed(mass, 1, epsilon_order)?;
    let length = tadpole.coefficients().len();
    let mut factor = vec![Complex64::ZERO; length];
    factor[0] = Complex64::ONE;
    let mut term = factor.clone();
    for j in 0..(64 + length) {
        let scale = -ratio / (2 * (2 * j + 3)) as f64;
        for n in (1..length).rev() {
            term[n] = scale * (term[n] * j as f64 + term[n - 1]);
        }
        term[0] = term[0] * scale * j as f64;
        for (sum, &item) in factor.iter_mut().zip(&term) {
            *sum += item;
        }
    }
    let bubble = LaurentSeries::new(-1, multiply(&gamma_mass(mass, length), &factor))?;
    Ok(BoundarySeed::new(z, vec![tadpole, bubble]))
}

/// One-loop vacuum with propagator power `a >= 1`, including the
/// Minkowski sign `(-1)^a`. No `exp(γ_E ε)` normalization is applied.
pub fn tadpole_seed(
    mass_squared: Complex64,
    power: u32,
    epsilon_order: i32,
) -> Result<LaurentSeries, FlowError> {
    if !(1..=128).contains(&power) || !mass_squared.is_finite() || mass_squared.norm() == 0.0 {
        return Err(FlowError::InvalidInput(
            "vacuum seed requires nonzero finite mass and 1 <= power <= 128".into(),
        ));
    }
    let min_power = if power <= 2 { -1 } else { 0 };
    let length = series_length(min_power, epsilon_order)?;
    let mut coefficients = gamma_mass(mass_squared, length);
    match power {
        1 => {
            for n in 1..length {
                let previous = coefficients[n - 1];
                coefficients[n] += previous;
            }
            coefficients.iter_mut().for_each(|c| *c = *c * mass_squared);
        }
        2 => {}
        a => {
            for k in 1..=a - 3 {
                for n in (1..length).rev() {
                    let previous = coefficients[n - 1];
                    coefficients[n] += previous / f64::from(k);
                }
            }
            let sign = if a % 2 == 0 { 1.0 } else { -1.0 };
            let prefactor =
                Complex64::from(sign / f64::from((a - 1) * (a - 2))) / mass_squared.powu(a - 2);
            coefficients.iter_mut().for_each(|c| *c = *c * prefactor);
        }
    }
    LaurentSeries::new(min_power, coefficients)
}

/// Exact Γ-product expansion (rounded to double precision) for a factorized
/// equal-mass two-loop vacuum. Connected three-mass vacuum topologies are
/// not Γ products and must be supplied as independent boundary data.
pub fn factorized_vacuum_seed(
    mass_squared: Complex64,
    powers: [u32; 2],
    epsilon_order: i32,
) -> Result<LaurentSeries, FlowError> {
    let minima = powers.map(|power| if power <= 2 { -1 } else { 0 });
    let min_power = minima.iter().sum();
    series_length(min_power, epsilon_order)?;
    let first = tadpole_seed(mass_squared, powers[0], epsilon_order - minima[1])?;
    let second = tadpole_seed(mass_squared, powers[1], epsilon_order - minima[0])?;
    LaurentSeries::new(
        min_power,
        multiply(first.coefficients(), second.coefficients()),
    )
}

fn series_length(lowest: i32, highest: i32) -> Result<usize, FlowError> {
    highest
        .checked_sub(lowest)
        .filter(|span| (0..64).contains(span))
        .map(|span| span as usize + 1)
        .ok_or_else(|| {
            FlowError::InvalidInput("vacuum seed requires 1 to 64 Laurent coefficients".into())
        })
}

fn multiply(a: &[Complex64], b: &[Complex64]) -> Vec<Complex64> {
    (0..a.len())
        .map(|n| {
            a.iter()
                .take(n + 1)
                .zip(b[..=n].iter().rev())
                .fold(Complex64::ZERO, |sum, (&left, &right)| sum + left * right)
        })
        .collect()
}

fn gamma_mass(mass: Complex64, length: usize) -> Vec<Complex64> {
    let mut logarithm = vec![Complex64::ZERO; length];
    if length > 1 {
        logarithm[1] = -Complex64::from(EULER_GAMMA) - mass.ln();
    }
    for (n, term) in logarithm.iter_mut().enumerate().skip(2) {
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        *term = (sign * zeta(n as i32) / n as f64).into();
    }
    let mut coefficients = vec![Complex64::ZERO; length];
    coefficients[0] = Complex64::ONE;
    for n in 1..length {
        coefficients[n] = logarithm
            .iter()
            .enumerate()
            .take(n + 1)
            .skip(1)
            .fold(Complex64::ZERO, |sum, (k, &term)| {
                sum + term * coefficients[n - k] * (k as f64 / n as f64)
            });
    }
    coefficients
}

fn zeta(n: i32) -> f64 {
    // Euler–Maclaurin at N=32. The tail is below double precision after
    // the displayed Bernoulli corrections for the n >= 2 used here.
    const N: i32 = 32;
    let boundary = f64::from(N);
    let mut tail = boundary.powi(1 - n) / f64::from(n - 1) + 0.5 * boundary.powi(-n);
    let mut derivative = f64::from(n) * boundary.powi(-n - 1);
    for (k, bernoulli) in [
        1.0 / 12.0,
        -1.0 / 720.0,
        1.0 / 30_240.0,
        -1.0 / 1_209_600.0,
        1.0 / 47_900_160.0,
    ]
    .into_iter()
    .enumerate()
    {
        tail += bernoulli * derivative;
        let next = n + 2 * k as i32;
        derivative *= f64::from((next + 1) * (next + 2)) / (boundary * boundary);
    }
    (1..N)
        .rev()
        .fold(tail, |sum, i| sum + f64::from(i).powi(-n))
}
