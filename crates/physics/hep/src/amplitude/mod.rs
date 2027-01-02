//! Automatic tree-level amplitude assembly.
//!
//! Consumes [`Process::generate_diagrams`] output and assembles the amplitude
//! from each diagram’s vertex rules, propagators, and external states. Kernels
//! cover scalar and vector-current QED, an Abelian fundamental color line,
//! pure Yang–Mills, and the QCD quark pair plus two gluons (and crossings).
//! The standard kernels assume real couplings and do not support interfering
//! diagrams with different external fermion pairings.
//!
//! The Dirac convention is `Tr(1) = 4` in symbolic `d`. The QED replacement
//! of the photon polarization sum by `−g` assumes a gauge-invariant set of
//! diagrams; the QCD kernels use explicit physical axial projectors. For a
//! massless vector the initial-state average divides by `d−2`.

mod chain;
mod color;
mod diagram;
mod gluon;
pub mod positive_geometry;
mod reduce;
mod vertex;

use num_rational::BigRational;
use rayon::prelude::*;
use symrs_core::{Expr, ExprError};
use thiserror::Error;

use crate::dirac::DiracError;
use crate::index::Dimensions;
use crate::kinematics::{self, KinematicsError};
use crate::model::{DiagramGenOptions, GeneratedDiagram, Process, Spin};
use crate::tensor::TensorError;

/// Options controlling exact amplitude assembly.
#[derive(Clone, Debug, Default)]
pub struct AmplitudeOptions {
    /// Lorentz and color dimensions used for traces and contractions.
    pub dimensions: Dimensions,
}

impl AmplitudeOptions {
    /// Exact four-dimensional Lorentz traces with symbolic Nc.
    pub fn four_dimensional() -> Self {
        Self {
            dimensions: Dimensions::four_dimensional(),
        }
    }
}

/// Errors raised while assembling tree amplitudes.
#[derive(Debug, Error)]
pub enum AmplitudeError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// An external leg names a particle absent from the model.
    #[error("process leg {leg} refers to unknown particle {particle:?}")]
    UnknownParticle {
        /// Zero-based external leg index.
        leg: usize,
        /// Particle name requested by the process.
        particle: String,
    },
    /// Loop amplitudes are outside the tree assembler.
    #[error("diagram has loop order {0}; only tree amplitudes are assembled")]
    LoopAmplitude(usize),
    /// The diagram and process disagree about their content.
    #[error("inconsistent diagram: {0}")]
    InconsistentDiagram(String),
    /// A vertex Lorentz head is not implemented.
    #[error("unsupported vertex Lorentz rule {0:?}")]
    UnsupportedLorentz(String),
    /// A vertex color head is not implemented.
    #[error("unsupported vertex color rule {0:?}")]
    UnsupportedColor(String),
    /// A massive external vector needs its physical polarization sum.
    #[error("unsupported massive external vector polarization for {0:?}")]
    UnsupportedPolarization(String),
    /// The contracted amplitude retained free Lorentz indices.
    #[error("the amplitude tensor retains free Lorentz indices")]
    FreeIndices,
    /// A scalar expression could not be rebuilt.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Dirac algebra failed.
    #[error(transparent)]
    Dirac(#[from] DiracError),
    /// Tensor algebra failed.
    #[error(transparent)]
    Tensor(#[from] TensorError),
    /// Kinematic reduction failed.
    #[error(transparent)]
    Kinematics(#[from] KinematicsError),
}

/// Generates the tree diagrams of a process and returns the spin- and
/// polarization-summed squared amplitude.
pub fn tree_squared_amplitude(
    process: &Process,
    options: &AmplitudeOptions,
) -> Result<Expr, AmplitudeError> {
    let diagrams = process.generate_diagrams(0, &DiagramGenOptions::default());
    squared_amplitude(process, &diagrams, options)
}

/// Spin- and polarization-summed squared amplitude for already generated
/// diagrams. Includes exact interference between all ordered diagram pairs.
pub fn squared_amplitude(
    process: &Process,
    diagrams: &[GeneratedDiagram],
    options: &AmplitudeOptions,
) -> Result<Expr, AmplitudeError> {
    if diagrams.is_empty() {
        return Err(AmplitudeError::InconsistentDiagram(
            "the process has no tree diagrams".to_owned(),
        ));
    }
    let analyzed = diagrams
        .iter()
        .map(|diagram| diagram::Diagram::new(process, diagram, process.model()))
        .collect::<Result<Vec<_>, _>>()?;
    let non_abelian = gluon::applies(&analyzed[0]);
    let color = if non_abelian {
        Expr::integer(1)
    } else {
        color::process_color_factor(process, &analyzed, &options.dimensions)?
    };
    let weights = diagrams
        .iter()
        .map(|diagram| rational_expr(diagram.symmetry_factor()))
        .collect::<Result<Vec<_>, _>>()?;
    let pairs: Vec<_> = (0..analyzed.len())
        .flat_map(|i| (i..analyzed.len()).map(move |j| (i, j)))
        .collect();
    let contribution = |&(i, j): &(usize, usize)| -> Result<Expr, AmplitudeError> {
        symrs_core::check_cancelled()?;
        let (left, right) = (&analyzed[i], &analyzed[j]);
        let term = if non_abelian {
            gluon::interference(left, right, options)?
        } else {
            chain::interference(left, right, options)?
        };
        let multiplicity = Expr::integer(if i == j { 1 } else { 2 });
        Ok(Expr::mul([
            multiplicity,
            weights[i].clone(),
            weights[j].clone(),
            term,
        ]))
    };
    let terms = if non_abelian && pairs.len() >= 8 {
        let active = symrs_core::ActiveCancellation::snapshot();
        pairs
            .par_iter()
            .map(|pair| active.enter(|| contribution(pair)))
            .collect::<Vec<_>>()
    } else {
        pairs.iter().map(contribution).collect()
    }
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::mul([color, Expr::add(terms)]))
}

/// Spin- and polarization-averaged squared amplitude, including the initial
/// color average.
pub fn averaged_tree_squared_amplitude(
    process: &Process,
    options: &AmplitudeOptions,
) -> Result<Expr, AmplitudeError> {
    let diagrams = process.generate_diagrams(0, &DiagramGenOptions::default());
    averaged_squared_amplitude(process, &diagrams, options)
}

/// Spin- and polarization-averaged squared amplitude for already generated
/// diagrams.
pub fn averaged_squared_amplitude(
    process: &Process,
    diagrams: &[GeneratedDiagram],
    options: &AmplitudeOptions,
) -> Result<Expr, AmplitudeError> {
    let summed = squared_amplitude(process, diagrams, options)?;
    let spin = initial_spin_average(process, options)?;
    let color = color::initial_color_average(process, &options.dimensions)?;
    Ok(Expr::mul([spin, color, summed]))
}

/// Squared two-body flux, `16 [(p0.p1)^2 - m0^2 m1^2]`.
pub fn flux_factor_squared(process: &Process, s: &Expr) -> Result<Expr, AmplitudeError> {
    let (first, second) = incoming_masses_squared(process)?;
    Ok(kinematics::two_body_flux_squared(s, &first, &second))
}

/// Two-body flux factor 2 sqrt(lambda(s, m1^2, m2^2)) for the two incoming
/// legs, with lambda the Kallen function.
pub fn flux_factor(process: &Process, s: &Expr) -> Result<Expr, AmplitudeError> {
    let (first, second) = incoming_masses_squared(process)?;
    Ok(kinematics::two_body_flux(s, &first, &second)?)
}

fn incoming_masses_squared(process: &Process) -> Result<(Expr, Expr), AmplitudeError> {
    let [first, second] = process.incoming() else {
        return Err(AmplitudeError::InconsistentDiagram(
            "flux requires exactly two incoming legs".to_owned(),
        ));
    };
    let mass_squared = |name: &str, leg| {
        let particle =
            process
                .model()
                .particle(name)
                .ok_or_else(|| AmplitudeError::UnknownParticle {
                    leg,
                    particle: name.to_owned(),
                })?;
        Ok::<_, AmplitudeError>(Expr::pow(particle.mass.clone(), 2)?)
    };
    Ok((mass_squared(first, 0)?, mass_squared(second, 1)?))
}

fn initial_spin_average(
    process: &Process,
    options: &AmplitudeOptions,
) -> Result<Expr, AmplitudeError> {
    let mut factor = Expr::integer(1);
    let vector_states = Expr::add([
        options
            .dimensions
            .dimension(crate::index::IndexSpace::Lorentz),
        Expr::integer(-2),
    ]);
    for (index, name) in process.incoming().iter().enumerate() {
        let particle =
            process
                .model()
                .particle(name)
                .ok_or_else(|| AmplitudeError::UnknownParticle {
                    leg: index,
                    particle: name.clone(),
                })?;
        let divisor = match particle.spin {
            Spin::Scalar => None,
            Spin::Fermion => Some(Expr::integer(2)),
            Spin::Vector => Some(vector_states.clone()),
        };
        if let Some(divisor) = divisor {
            factor *= Expr::pow(divisor, -1)?;
        }
    }
    Ok(factor)
}

fn rational_expr(value: &BigRational) -> Result<Expr, AmplitudeError> {
    Ok(Expr::from_rational(value.clone())?)
}
