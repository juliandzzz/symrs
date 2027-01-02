//! Auxiliary squared-mass flow and analytic large-mass boundary data.

use std::collections::BTreeMap;
use std::f64::consts::EULER_GAMMA;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs::holonomic::analytic::Point;
use symrs_algebra::RationalFunction;
use symrs_algebra::ball::{self, ComplexBall, RealBall};
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_core::Symbol;

use crate::ibp::{IntegralFamily, IntegralId, SeedBounds};

use super::elliptic::PicardFuchsOperator;
use super::series::series_length;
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
        let family = IntegralFamily::equal_mass_bubble(shifted_mass, rho.neg()).map_err(
            |error| match error {
                crate::ibp::IntegralFamilyError::Cancelled(reason) => FlowError::Cancelled(reason),
                other => FlowError::Reduction(other.into()),
            },
        )?;
        let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
        Self::from_shifted_family(&family, &basis, z, epsilon, bounds)
    }

    pub fn system(&self) -> &DifferentialEquationSystem {
        &self.system
    }

    /// Transport an analytic auxiliary-mass seed to `z = 0`, retagging the
    /// resulting boundary with the fixed kinematic coordinate for onward flow.
    /// The new seed retains unknown uncertainty when the input has no error
    /// estimate; the returned vector then describes transport error alone.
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
        let mut seed = BoundarySeed::new(rho, values);
        if let Some(error) = auxiliary_seed.propagated_abs_error(&errors) {
            seed = seed.with_abs_error(error);
        }
        Ok((seed, errors))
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
        symrs_core::check_cancelled()?;
        let scale = -ratio / (2 * (2 * j + 3)) as f64;
        for n in (1..length).rev() {
            term[n] = scale * (term[n] * j as f64 + term[n - 1]);
        }
        term[0] = term[0] * scale * j as f64;
        for (sum, &item) in factor.iter_mut().zip(&term) {
            *sum += item;
        }
    }
    let bubble = LaurentSeries::new(-1, multiply(&gamma_mass(mass, length)?, &factor)?)?;
    Ok(BoundarySeed::new(z, vec![tadpole, bubble]))
}

/// One-loop vacuum with propagator power `a >= 1`, including the
/// Minkowski sign `(-1)^a`. No `exp(γ_E ε)` normalization is applied.
pub fn tadpole_seed(
    mass_squared: Complex64,
    power: u32,
    epsilon_order: i32,
) -> Result<LaurentSeries, FlowError> {
    symrs_core::check_cancelled()?;
    if power == 0 || !mass_squared.is_finite() || mass_squared.norm() == 0.0 {
        return Err(FlowError::InvalidInput(
            "vacuum seed requires nonzero finite mass and positive power".into(),
        ));
    }
    let min_power = if power <= 2 { -1 } else { 0 };
    let length = series_length::<Complex64>(min_power, epsilon_order)?;
    let mut coefficients = gamma_mass(mass_squared, length)?;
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
            if length > 1 {
                for k in 1..=a - 3 {
                    symrs_core::check_cancelled()?;
                    for n in (1..length).rev() {
                        let previous = coefficients[n - 1];
                        coefficients[n] += previous / f64::from(k);
                    }
                }
            }
            let sign = if a % 2 == 0 { 1.0 } else { -1.0 };
            let prefactor = Complex64::from(sign / (f64::from(a - 1) * f64::from(a - 2)))
                / mass_squared.powu(a - 2);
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
    series_length::<Complex64>(min_power, epsilon_order)?;
    let first = tadpole_seed(mass_squared, powers[0], epsilon_order - minima[1])?;
    let second = tadpole_seed(mass_squared, powers[1], epsilon_order - minima[0])?;
    LaurentSeries::new(
        min_power,
        multiply(first.coefficients(), second.coefficients())?,
    )
}

/// Connected L-loop one-mass banana vacuum at fixed `d = 4 - 2ε`. The
/// massive propagator carries `Σ q_i`, and the other L lines carry `q_i`.
/// Uses the Minkowski signs of [`tadpole_seed`]. The squared-mass contour
/// starts at 1 on the positive branch. Regulator values at Γ poles are errors.
/// The Γ quotient is the meromorphic continuation in d, including where
/// massless subgraphs are not absolutely convergent.
pub fn one_mass_vacuum_certified(
    massive_power: u32,
    massless_powers: &[u32],
    epsilon: &BigRational,
    path: &[Point],
    precision: BinaryPrecision,
) -> Result<ComplexBall, FlowError> {
    symrs_core::check_cancelled()?;
    if massive_power == 0 || massless_powers.is_empty() || massless_powers.contains(&0) {
        return Err(FlowError::InvalidInput(
            "a vacuum requires a massive line and positive massless powers".into(),
        ));
    }
    if path.first() != Some(&Point::from(BigRational::one())) {
        return Err(FlowError::InvalidInput(
            "the squared-mass contour must start at one".into(),
        ));
    }
    let h = BigRational::from_integer(2.into()) - epsilon;
    let mut total = BigInt::from(massive_power);
    let mut multiplicities = BTreeMap::<u32, usize>::new();
    for &power in massless_powers {
        symrs_core::check_cancelled()?;
        total += power;
        *multiplicities.entry(power).or_default() += 1;
    }
    // Massless convolution followed by the massive radial integral gives
    // Γ(A−Lh)/(Γ(a₀)Γ(h)) ∏ Γ(h−aᵢ)/Γ(aᵢ), continued by (xD + A−Lh)V=0.
    let beta = BigRational::from_integer(total.clone()) - &h * BigInt::from(massless_powers.len());
    let gamma =
        |q: &BigRational| ComplexBall::from_real(RealBall::from_rational(q, precision)).gamma();
    let factorial = |a: u32| gamma(&BigRational::from_integer(a.into()));
    let mut seed = gamma(&beta)?.div(&factorial(massive_power)?.mul(&gamma(&h)?))?;
    if total.bit(0) {
        seed = seed.neg();
    }
    for (power, count) in multiplicities {
        let factor = gamma(&(&h - BigInt::from(power)))?.div(&factorial(power)?)?;
        // Γ on the nonsingular real axis is real; exponentiate repeated lines once.
        seed = seed.mul(&ComplexBall::from_real(
            factor.real().checked_pow_usize(count)?,
        ));
    }
    let x = Symbol::new("mass_squared");
    let op = PicardFuchsOperator::new(
        x.clone(),
        [
            RationalFunction::from_rational(beta),
            RationalFunction::variable(x),
        ],
    )?;
    Ok(op.continue_certified(path, &[seed], precision)?.remove(0))
}

fn multiply(a: &[Complex64], b: &[Complex64]) -> Result<Vec<Complex64>, FlowError> {
    (0..a.len())
        .map(|n| {
            symrs_core::check_cancelled()?;
            Ok(a.iter()
                .take(n + 1)
                .zip(b[..=n].iter().rev())
                .fold(Complex64::ZERO, |sum, (&left, &right)| sum + left * right))
        })
        .collect()
}

fn gamma_mass(mass: Complex64, length: usize) -> Result<Vec<Complex64>, FlowError> {
    let mut logarithm = vec![Complex64::ZERO; length];
    if length > 1 {
        logarithm[1] = -Complex64::from(EULER_GAMMA) - mass.ln();
    }
    for (n, term) in logarithm.iter_mut().enumerate().skip(2) {
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        let order = n as f64;
        let zeta = RealBall::zeta_binary64(order).map_err(|error| match error {
            ball::Error::Cancelled(reason) => FlowError::Cancelled(reason),
            other => FlowError::Ball(other),
        })?;
        *term = (sign * zeta / order).into();
    }
    let mut coefficients = vec![Complex64::ZERO; length];
    coefficients[0] = Complex64::ONE;
    for n in 1..length {
        symrs_core::check_cancelled()?;
        coefficients[n] = logarithm
            .iter()
            .enumerate()
            .take(n + 1)
            .skip(1)
            .fold(Complex64::ZERO, |sum, (k, &term)| {
                sum + term * coefficients[n - k] * (k as f64 / n as f64)
            });
    }
    Ok(coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeta_series_for_unit_mass_tadpole_reaches_high_orders() {
        // The power-two seed is Γ(ε). Its pole at -1 contributes (-1)^(n+1),
        // with corrections of order 2^-n from the next pole.
        let series = tadpole_seed(Complex64::ONE, 2, 128).unwrap();
        for order in [63, 64, 127, 128] {
            let expected = if order % 2 == 0 { -1.0 } else { 1.0 };
            assert!((series.coefficient(order) - Complex64::from(expected)).norm() < 1e-13);
        }
    }
}
