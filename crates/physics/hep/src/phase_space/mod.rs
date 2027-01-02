//! Lorentz-invariant final-state phase space and Monte Carlo scattering.
//! Energies and masses use the same units; the measure includes the standard
//! powers of `2π` but no identical-particle divisor or incoming flux.

mod cross_section;
mod lhef;

pub use cross_section::{
    CrossSection, CrossSectionOptions, Histogram1D, HistogramBin, Observable,
    integrate_cross_section,
};
pub use lhef::{
    LhefError, LhefEvent, LhefInit, LhefParticle, LhefParticleStatus, LhefProcess, read_lhef,
    write_lhef,
};
use std::f64::consts::{PI, TAU};
use std::ops::Add;
use thiserror::Error;

/// A four-momentum in `(E, px, py, pz)` order with metric `(+,-,-,-)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FourMomentum {
    energy: f64,
    spatial: [f64; 3],
}

impl FourMomentum {
    pub const fn new(energy: f64, spatial: [f64; 3]) -> Self {
        Self { energy, spatial }
    }

    pub fn energy(self) -> f64 {
        self.energy
    }

    pub fn spatial(self) -> [f64; 3] {
        self.spatial
    }

    pub fn dot(self, other: Self) -> f64 {
        self.energy
            .mul_add(other.energy, -dot3(self.spatial, other.spatial))
    }

    pub fn mass_squared(self) -> f64 {
        self.dot(self)
    }

    fn boost(self, gamma: f64, boost: [f64; 3]) -> Self {
        let projected = dot3(boost, self.spatial);
        let shift = self.energy + projected / (1.0 + gamma);
        Self::new(
            gamma.mul_add(self.energy, projected),
            add_scaled(self.spatial, boost, shift),
        )
    }
}

impl Add for FourMomentum {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.energy + rhs.energy,
            add_scaled(self.spatial, rhs.spatial, 1.0),
        )
    }
}

/// A phase-space point and its density relative to uniform input coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseSpacePoint {
    momenta: Vec<FourMomentum>,
    weight: f64,
}

impl PhaseSpacePoint {
    /// Constructs a point for a custom map. The map is responsible for making
    /// the momenta on-shell and supplying the Lorentz-invariant measure.
    pub fn new(momenta: Vec<FourMomentum>, weight: f64) -> Result<Self, PhaseSpaceError> {
        if momenta.len() < 2 {
            return Err(PhaseSpaceError::Multiplicity);
        }
        if !weight.is_finite()
            || weight < 0.0
            || momenta.iter().any(|p| {
                !p.energy.is_finite() || p.energy < 0.0 || p.spatial.iter().any(|x| !x.is_finite())
            })
        {
            return Err(PhaseSpaceError::NumericalRange);
        }
        Ok(Self { momenta, weight })
    }

    pub fn momenta(&self) -> &[FourMomentum] {
        &self.momenta
    }

    pub fn weight(&self) -> f64 {
        self.weight
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum PhaseSpaceError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("phase space requires at least two final-state particles")]
    Multiplicity,
    #[error("CM energy must be finite and positive, and masses finite and nonnegative")]
    InvalidKinematics,
    #[error("CM energy is below final-state threshold")]
    BelowThreshold,
    #[error("expected {expected} phase-space coordinates, got {actual}")]
    CoordinateCount { expected: usize, actual: usize },
    #[error("phase-space coordinate {0} is not in (0, 1)")]
    Coordinate(usize),
    #[error("RAMBO input has no timelike total momentum")]
    DegenerateInput,
    #[error(
        "a resonance requires positive finite pole mass and width, and at least two daughters and one spectator"
    )]
    InvalidResonance,
    #[error("the resonance has no accessible invariant-mass interval")]
    EmptyResonanceInterval,
    #[error("phase-space computation is outside f64 numerical range")]
    NumericalRange,
    #[error(
        "cross section requires at least two samples, positive incoming flux, and a nonzero symmetry factor"
    )]
    InvalidCrossSection,
    #[error("squared matrix element at sample {0} must be finite and nonnegative")]
    InvalidMatrixElement(usize),
    #[error("histogram edges must be finite and strictly increasing, with at least two edges")]
    HistogramEdges,
    #[error("histogram samples and weights must be finite")]
    HistogramSample,
}

/// A map from an open unit cube to Lorentz-invariant phase space in the CM frame.
pub trait PhaseSpaceGenerator: Sync {
    fn center_of_mass_energy(&self) -> f64;
    fn dimensions(&self) -> usize;
    fn generate(&self, coordinates: &[f64]) -> Result<PhaseSpacePoint, PhaseSpaceError>;
}

/// RAMBO, with a radial mass correction when any mass is nonzero. Two-body
/// events use two angular coordinates; all other events use four per particle.
#[derive(Clone, Debug)]
pub struct Rambo {
    energy: f64,
    masses: Vec<f64>,
    threshold: f64,
    massless_volume: f64,
}

impl Rambo {
    pub fn new(energy: f64, masses: impl Into<Vec<f64>>) -> Result<Self, PhaseSpaceError> {
        let masses = masses.into();
        let threshold = threshold_mass(energy, &masses)?;
        let massless_volume = massless_phase_space_volume(energy, masses.len())?;
        Ok(Self {
            energy,
            masses,
            threshold,
            massless_volume,
        })
    }
}

impl PhaseSpaceGenerator for Rambo {
    fn center_of_mass_energy(&self) -> f64 {
        self.energy
    }

    fn dimensions(&self) -> usize {
        rambo_dimensions(self.masses.len())
    }

    fn generate(&self, coordinates: &[f64]) -> Result<PhaseSpacePoint, PhaseSpaceError> {
        validate_coordinates(coordinates, self.dimensions())?;
        rambo_point(
            coordinates,
            self.energy,
            &self.masses,
            self.threshold,
            self.massless_volume,
        )
    }
}

/// A single resonant channel in which the first `daughters` final-state
/// particles form the resonance. The first coordinate samples the truncated
/// distribution in invariant **mass squared**; the rest generate production
/// and decay, in that order. The weight includes `dM²/(2π)` and does not
/// include the Breit–Wigner propagator in the squared matrix element.
#[derive(Clone, Debug)]
pub struct BreitWignerChannel {
    energy: f64,
    masses: Vec<f64>,
    daughters: usize,
    daughter_threshold: f64,
    spectator_threshold: f64,
    mass_squared: TruncatedBreitWigner,
}

impl BreitWignerChannel {
    pub fn new(
        energy: f64,
        masses: impl Into<Vec<f64>>,
        daughters: usize,
        pole_mass: f64,
        width: f64,
    ) -> Result<Self, PhaseSpaceError> {
        let masses = masses.into();
        threshold_mass(energy, &masses)?;
        if !(2..masses.len()).contains(&daughters)
            || !pole_mass.is_finite()
            || pole_mass <= 0.0
            || !width.is_finite()
            || width <= 0.0
        {
            return Err(PhaseSpaceError::InvalidResonance);
        }
        let daughter_threshold = masses[..daughters].iter().sum::<f64>();
        let spectator_threshold = masses[daughters..].iter().sum::<f64>();
        let mass_squared = TruncatedBreitWigner::new(
            daughter_threshold.powi(2),
            (energy - spectator_threshold).powi(2),
            pole_mass.powi(2),
            pole_mass * width,
        )?;
        Ok(Self {
            energy,
            masses,
            daughters,
            daughter_threshold,
            spectator_threshold,
            mass_squared,
        })
    }
}

impl PhaseSpaceGenerator for BreitWignerChannel {
    fn center_of_mass_energy(&self) -> f64 {
        self.energy
    }

    fn dimensions(&self) -> usize {
        1 + rambo_dimensions(self.masses.len() - self.daughters + 1)
            + rambo_dimensions(self.daughters)
    }

    fn generate(&self, coordinates: &[f64]) -> Result<PhaseSpacePoint, PhaseSpaceError> {
        validate_coordinates(coordinates, self.dimensions())?;
        let (s, jacobian) = self.mass_squared.sample(coordinates[0]);
        let mass = s.sqrt();
        if !mass.is_finite()
            || mass <= self.daughter_threshold
            || mass >= self.energy - self.spectator_threshold
        {
            return Err(PhaseSpaceError::NumericalRange);
        }
        let daughter_masses = &self.masses[..self.daughters];
        let parent_masses = [mass]
            .into_iter()
            .chain(self.masses[self.daughters..].iter().copied())
            .collect::<Vec<_>>();
        let (parent_coordinates, decay_coordinates) =
            coordinates[1..].split_at(rambo_dimensions(parent_masses.len()));
        let parent = rambo_point(
            parent_coordinates,
            self.energy,
            &parent_masses,
            mass + self.spectator_threshold,
            massless_phase_space_volume(self.energy, parent_masses.len())?,
        )?;
        let decay = rambo_point(
            decay_coordinates,
            mass,
            daughter_masses,
            self.daughter_threshold,
            massless_phase_space_volume(mass, self.daughters)?,
        )?;
        let resonance = parent.momenta[0];
        let gamma = resonance.energy / mass;
        let boost = resonance.spatial.map(|p| p / mass);
        let momenta = decay
            .momenta
            .into_iter()
            .map(|p| p.boost(gamma, boost))
            .chain(parent.momenta.into_iter().skip(1))
            .collect();
        PhaseSpacePoint::new(momenta, parent.weight * decay.weight * (jacobian / TAU))
    }
}

/// The labeled massless phase-space volume `Φ_n(W²)` at CM energy `W`.
pub fn massless_phase_space_volume(
    energy: f64,
    multiplicity: usize,
) -> Result<f64, PhaseSpaceError> {
    if multiplicity < 2 {
        return Err(PhaseSpaceError::Multiplicity);
    }
    if !energy.is_finite() || energy <= 0.0 {
        return Err(PhaseSpaceError::InvalidKinematics);
    }
    let scale = energy / (4.0 * PI);
    let volume = (2..multiplicity).fold(1.0 / (8.0 * PI), |volume, n| {
        volume * (scale / n as f64) * (scale / (n - 1) as f64)
    });
    if !volume.is_finite() || volume <= 0.0 {
        return Err(PhaseSpaceError::NumericalRange);
    }
    Ok(volume)
}

fn threshold_mass(energy: f64, masses: &[f64]) -> Result<f64, PhaseSpaceError> {
    if masses.len() < 2 {
        return Err(PhaseSpaceError::Multiplicity);
    }
    if !energy.is_finite() || energy <= 0.0 || masses.iter().any(|m| !m.is_finite() || *m < 0.0) {
        return Err(PhaseSpaceError::InvalidKinematics);
    }
    let threshold = masses.iter().sum();
    if threshold > energy {
        return Err(PhaseSpaceError::BelowThreshold);
    }
    Ok(threshold)
}

fn rambo_dimensions(multiplicity: usize) -> usize {
    if multiplicity == 2 {
        2
    } else {
        4 * multiplicity
    }
}

fn validate_coordinates(coordinates: &[f64], expected: usize) -> Result<(), PhaseSpaceError> {
    if coordinates.len() != expected {
        return Err(PhaseSpaceError::CoordinateCount {
            expected,
            actual: coordinates.len(),
        });
    }
    if let Some(i) = coordinates.iter().position(|&x| !(0.0 < x && x < 1.0)) {
        return Err(PhaseSpaceError::Coordinate(i));
    }
    Ok(())
}

fn rambo_point(
    coordinates: &[f64],
    energy: f64,
    masses: &[f64],
    threshold: f64,
    massless_volume: f64,
) -> Result<PhaseSpacePoint, PhaseSpaceError> {
    if energy == threshold {
        let momenta = masses
            .iter()
            .map(|&m| FourMomentum::new(m, [0.0; 3]))
            .collect();
        return PhaseSpacePoint::new(momenta, 0.0);
    }
    if let [a, b] = *masses {
        let beta = two_body_beta(energy, a, b);
        let radius = (0.5 * energy) * beta;
        let direction = unit_direction(coordinates[0], coordinates[1]);
        let first = FourMomentum::new(radius.hypot(a), direction.map(|k| radius * k));
        let second = FourMomentum::new(radius.hypot(b), first.spatial.map(|k| -k));
        return PhaseSpacePoint::new(vec![first, second], massless_volume * beta);
    }
    let mut momenta = massless_rambo(coordinates, energy)?;
    let weight = if threshold > 0.0 {
        massive_jacobian(&mut momenta, masses, energy, energy - threshold) * massless_volume
    } else {
        massless_volume
    };
    PhaseSpacePoint::new(momenta, weight)
}

fn massless_rambo(coordinates: &[f64], energy: f64) -> Result<Vec<FourMomentum>, PhaseSpaceError> {
    let (quadruples, []) = coordinates.as_chunks::<4>() else {
        unreachable!("RAMBO coordinates validated by the phase-space map");
    };
    let mut momenta = quadruples
        .iter()
        .map(|p| {
            let radius = -p[2].ln() - p[3].ln();
            FourMomentum::new(radius, unit_direction(p[0], p[1]).map(|k| radius * k))
        })
        .collect::<Vec<_>>();
    let total = momenta
        .iter()
        .copied()
        .fold(FourMomentum::default(), Add::add);
    let radius = norm(total.spatial);
    let rest_energy = ((total.energy - radius) * (total.energy + radius)).sqrt();
    if !rest_energy.is_finite() || rest_energy <= 0.0 {
        return Err(PhaseSpaceError::DegenerateInput);
    }
    let gamma = total.energy / rest_energy;
    let boost = total.spatial.map(|q| -q / rest_energy);
    let scale = energy / rest_energy;
    for p in &mut momenta {
        let cm = p.boost(gamma, boost);
        p.spatial = cm.spatial.map(|q| scale * q);
        p.energy = norm(p.spatial);
    }
    Ok(momenta)
}

fn massive_jacobian(
    momenta: &mut [FourMomentum],
    masses: &[f64],
    energy: f64,
    kinetic_energy: f64,
) -> f64 {
    let mut low: f64 = 0.0;
    let mut high: f64 = 1.0;
    let x = loop {
        let x = low.midpoint(high);
        if x == low || x == high {
            break x;
        }
        let sum: f64 = momenta
            .iter()
            .zip(masses)
            .map(|(p, &mass)| {
                let radius = x * p.energy;
                // E − m = |p|² / (E + m), without subtracting nearly equal energies.
                if mass > 0.0 {
                    radius * (radius / (radius.hypot(mass) + mass))
                } else {
                    radius
                }
            })
            .sum();
        if sum > kinetic_energy {
            high = x;
        } else {
            low = x;
        }
    };
    // The energy delta function divides the radial Jacobian by ∑ |p|² / (W E).
    let mut product = 1.0;
    let mut radial_derivative = 0.0;
    let power = 2.0 * momenta.len() as f64 - 3.0;
    for (p, &mass) in momenta.iter_mut().zip(masses) {
        let radius = x * p.energy;
        p.energy = radius.hypot(mass);
        p.spatial = p.spatial.map(|component| x * component);
        let velocity = if mass > 0.0 { radius / p.energy } else { 1.0 };
        product *= velocity;
        radial_derivative += (radius / energy) * velocity;
    }
    x.powf(power) * product / radial_derivative
}

#[derive(Clone, Debug)]
struct TruncatedBreitWigner {
    pole: f64,
    scale: f64,
    start: f64,
    angle_span: f64,
    chart: CauchyChart,
}

#[derive(Clone, Copy, Debug)]
enum CauchyChart {
    Center,
    PositiveTail,
    NegativeTail,
}

impl TruncatedBreitWigner {
    fn new(lower: f64, upper: f64, pole: f64, scale: f64) -> Result<Self, PhaseSpaceError> {
        if ![lower, upper, pole, scale]
            .iter()
            .all(|value| value.is_finite())
            || scale <= 0.0
        {
            return Err(PhaseSpaceError::NumericalRange);
        }
        if lower >= upper {
            return Err(PhaseSpaceError::EmptyResonanceInterval);
        }
        let lo = lower - pole;
        let hi = upper - pole;
        let (start, end, chart) = if lo > 0.0 {
            (scale.atan2(lo), scale.atan2(hi), CauchyChart::PositiveTail)
        } else if hi < 0.0 {
            (
                scale.atan2(-lo),
                scale.atan2(-hi),
                CauchyChart::NegativeTail,
            )
        } else {
            (lo.atan2(scale), hi.atan2(scale), CauchyChart::Center)
        };
        let angle_span = end - start;
        if angle_span == 0.0 {
            return Err(PhaseSpaceError::NumericalRange);
        }
        Ok(Self {
            pole,
            scale,
            start,
            angle_span,
            chart,
        })
    }

    fn sample(&self, u: f64) -> (f64, f64) {
        let tangent = self.angle_span.mul_add(u, self.start).tan();
        let scaled_delta = match self.chart {
            CauchyChart::Center => tangent,
            CauchyChart::PositiveTail => tangent.recip(),
            CauchyChart::NegativeTail => -tangent.recip(),
        };
        let s = self.scale.mul_add(scaled_delta, self.pole);
        let jacobian =
            self.angle_span.abs() * scaled_delta.mul_add(self.scale * scaled_delta, self.scale);
        (s, jacobian)
    }
}

fn two_body_beta(energy: f64, a: f64, b: f64) -> f64 {
    let sum = a + b;
    let difference = (a - b).abs();
    let pair = |threshold: f64| ((energy - threshold) / energy * (1.0 + threshold / energy)).sqrt();
    pair(sum) * pair(difference)
}

fn unit_direction(polar: f64, azimuth: f64) -> [f64; 3] {
    let (sin, cos) = (TAU * azimuth).sin_cos();
    let transverse = 2.0 * (polar * (1.0 - polar)).sqrt();
    [cos * transverse, sin * transverse, 2.0 * polar - 1.0]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

fn norm(p: [f64; 3]) -> f64 {
    p[0].hypot(p[1]).hypot(p[2])
}

fn add_scaled(a: [f64; 3], b: [f64; 3], scale: f64) -> [f64; 3] {
    std::array::from_fn(|i| scale.mul_add(b[i], a[i]))
}
