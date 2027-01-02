//! Translation-invariant loop action and its link-local staple plan.

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use rayon::prelude::*;

use super::super::perturbation::GaugeAction;
use super::GaugeError;
use super::geometry::{Geometry, OrientedLink};
use super::matrix::{GaugeField, GaugeMatrix};
use super::path::{MultiplicationSide, PathWord};

/// A closed path template and its exact coefficient in the gauge action.
pub type LoopWeight = (Vec<i32>, BigRational);

/// One occurrence of the varied link cut out of a closed loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Staple {
    /// Coefficient in `S = β Σ c (1 − Re Tr(W)/N)`.
    pub coefficient: BigRational,
    /// Product directed from the forward target link's end back to its start.
    pub links: Vec<OrientedLink>,
}

/// Translation-invariant periodic gauge action in the convention
/// `S = β Σ c (1 − Re Tr(W)/N)`.
#[derive(Debug, Clone)]
pub struct LoopGaugeAction {
    geometry: Geometry,
    loops: Vec<(PathWord, BigRational)>,
}

impl LoopGaugeAction {
    /// Each template must be nonempty and close on the periodic lattice. Each
    /// is translated over all sites, including on reduced or winding lattices.
    pub fn new(shape: Vec<usize>, loops: Vec<LoopWeight>) -> Result<Self, GaugeError> {
        let geometry = Geometry::new(shape)?;
        let loops = loops
            .into_iter()
            .enumerate()
            .map(|(index, (steps, coefficient))| {
                let word = PathWord::new(&steps, geometry.dimensions())?;
                if !word.is_nonempty_closed(&geometry) {
                    return Err(GaugeError::OpenLoop(index));
                }
                Ok((word, normalize_coefficient(coefficient)?))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { geometry, loops })
    }

    /// Counts one positively oriented plaquette per plane and site.
    pub fn wilson(shape: Vec<usize>) -> Result<Self, GaugeError> {
        Self::rectangular(shape, BigRational::one(), BigRational::zero())
    }

    /// One plaquette and both elongations of the 1×2 rectangle per plane and site.
    /// The caller sets both exact coefficients; no normalization is imposed.
    pub fn rectangular(
        shape: Vec<usize>,
        plaquette: BigRational,
        rectangle: BigRational,
    ) -> Result<Self, GaugeError> {
        let geometry = Geometry::new(shape)?;
        if geometry.dimensions() < 2 {
            return Err(GaugeError::MissingPlane);
        }
        let plaquette = normalize_coefficient(plaquette)?;
        let rectangle = normalize_coefficient(rectangle)?;
        let dimensions = geometry.dimensions();
        let mut loops = Vec::new();
        let mut push = |steps: &[i32], c: &BigRational| -> Result<(), GaugeError> {
            if !c.is_zero() {
                loops.push((PathWord::new(steps, dimensions)?, c.clone()));
            }
            Ok(())
        };
        for a in 0..dimensions {
            for b in a + 1..dimensions {
                let (mu, nu) = ((a + 1) as i32, (b + 1) as i32);
                push(&[mu, nu, -mu, -nu], &plaquette)?;
                push(&[mu, mu, nu, -mu, -mu, -nu], &rectangle)?;
                push(&[mu, nu, nu, -mu, -nu, -nu], &rectangle)?;
            }
        }
        Ok(Self { geometry, loops })
    }

    /// Uses the plaquette and rectangle coefficients of an improved action.
    /// Chair and parallelogram coefficients must be zero.
    pub fn from_improvement(shape: Vec<usize>, action: &GaugeAction) -> Result<Self, GaugeError> {
        let [plaquette, rectangle, parallelogram, chair] = action.coefficients();
        if !chair.is_zero() || !parallelogram.is_zero() {
            return Err(GaugeError::UnsupportedImprovement);
        }
        Self::rectangular(shape, plaquette.clone(), rectangle.clone())
    }

    /// Periodic lattice extents.
    pub fn shape(&self) -> &[usize] {
        self.geometry.shape()
    }

    /// Computes the full action on a field of the same shape.
    pub fn evaluate(&self, field: &GaugeField, beta: f64) -> Result<f64, GaugeError> {
        check_field(&self.geometry, field)?;
        check_beta(beta)?;
        let terms = self
            .loops
            .iter()
            .filter(|(_, c)| !c.is_zero())
            .map(|(word, c)| Ok((word, weight(c)?)))
            .collect::<Result<Vec<_>, GaugeError>>()?;
        if terms.is_empty() {
            return Ok(0.0);
        }
        let normalization = 1.0 / field.colors() as f64;
        let at_site = |site| {
            terms
                .iter()
                .map(|&(word, c)| {
                    c * (1.0
                        - field.product(word.walk(&self.geometry, site)).real_trace()
                            * normalization)
                })
                .sum::<f64>()
        };
        let volume = self.geometry.volume();
        const CHUNK: usize = 64;
        let sum: f64 = if volume.saturating_mul(terms.len()) >= 4096 && volume > CHUNK {
            (0..volume.div_ceil(CHUNK))
                .into_par_iter()
                .map(|chunk| {
                    let start = chunk * CHUNK;
                    (start..volume.min(start.saturating_add(CHUNK)))
                        .map(at_site)
                        .sum::<f64>()
                })
                .collect::<Vec<_>>()
                .into_iter()
                .sum()
        } else {
            (0..volume).map(at_site).sum()
        };
        let action = beta * sum;
        if action.is_finite() {
            Ok(action)
        } else {
            Err(GaugeError::NonFiniteResult)
        }
    }

    /// Constructs the exact staple plan for a single forward link.
    pub fn force(
        &self,
        site: &[i64],
        axis: usize,
        side: MultiplicationSide,
    ) -> Result<GaugeForce, GaugeError> {
        let target = self.geometry.link(site, axis)?;
        let dimensions = self.geometry.dimensions();
        let mut staples = Vec::new();
        for (word, c) in self.loops.iter().filter(|(_, c)| !c.is_zero()) {
            // Translate each occurrence, not each distinct loop or origin: a
            // single loop on a small torus can traverse the target several times.
            for (cut, relative) in word.walk(&self.geometry, 0).enumerate() {
                if relative.index % dimensions != axis {
                    continue;
                }
                let start = self
                    .geometry
                    .translation(target / dimensions, relative.index / dimensions);
                let translated: Vec<_> = word.walk(&self.geometry, start).collect();
                debug_assert_eq!(translated[cut].index, target);
                let remainder = translated[cut + 1..]
                    .iter()
                    .chain(&translated[..cut])
                    .copied();
                let links = if relative.dagger {
                    // Re Tr(U† R) = Re Tr(U R†), so this occurrence also
                    // contributes a positively oriented target and weight c.
                    remainder.rev().map(OrientedLink::adjoint).collect()
                } else {
                    remainder.collect()
                };
                staples.push(Staple {
                    coefficient: c.clone(),
                    links,
                });
            }
        }
        let links = staples
            .iter()
            .flat_map(|term| term.links.iter().map(|link| link.index))
            .chain(std::iter::once(target))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        Ok(GaugeForce {
            geometry: self.geometry.clone(),
            target,
            side,
            staples,
            links,
        })
    }
}

/// Exact local staple plan and negative gradient for the chosen multiplication side.
#[derive(Debug, Clone)]
pub struct GaugeForce {
    geometry: Geometry,
    target: usize,
    side: MultiplicationSide,
    staples: Vec<Staple>,
    links: Vec<usize>,
}

impl GaugeForce {
    /// Dense forward-link index of the differentiated link.
    pub fn target_link(&self) -> usize {
        self.target
    }

    /// Multiplication side for the group variation.
    pub fn side(&self) -> MultiplicationSide {
        self.side
    }

    /// Exact weighted staple words; multiplicity is retained.
    pub fn staples(&self) -> &[Staple] {
        &self.staples
    }

    /// Sorted dense link indices in the packed input order of emitted kernels.
    pub fn links(&self) -> &[usize] {
        &self.links
    }

    /// Evaluates the open, weighted sum of staple products without `β`.
    pub fn staple(&self, field: &GaugeField) -> Result<GaugeMatrix, GaugeError> {
        check_field(&self.geometry, field)?;
        self.staple_sum(field)?.checked()
    }

    /// Evaluates `F = −β/N P_su(U A)` (left) or `−β/N P_su(A U)` (right),
    /// where `A` is the weighted staple sum. The derivative is `Re Tr(H F)`.
    pub fn evaluate(&self, field: &GaugeField, beta: f64) -> Result<GaugeMatrix, GaugeError> {
        check_field(&self.geometry, field)?;
        check_beta(beta)?;
        let sum = self.staple_sum(field)?;
        let target = &field.links()[self.target];
        let product = match self.side {
            MultiplicationSide::Left => target.multiply(&sum),
            MultiplicationSide::Right => sum.multiply(target),
        };
        product
            .project()
            .scale(-beta / field.colors() as f64)
            .checked()
    }

    fn staple_sum(&self, field: &GaugeField) -> Result<GaugeMatrix, GaugeError> {
        let mut sum = GaugeMatrix::zero(field.colors());
        for staple in &self.staples {
            sum.add_scaled(
                &field.product(staple.links.iter().copied()),
                weight(&staple.coefficient)?,
            );
        }
        Ok(sum)
    }
}

fn normalize_coefficient(value: BigRational) -> Result<BigRational, GaugeError> {
    let (numerator, denominator) = value.into_raw();
    if denominator.is_zero() {
        return Err(GaugeError::InvalidCoefficient);
    }
    Ok(BigRational::new(numerator, denominator))
}

pub(super) fn weight(coefficient: &BigRational) -> Result<f64, GaugeError> {
    coefficient
        .to_f64()
        .filter(|f| f.is_finite() && (*f != 0.0 || coefficient.is_zero()))
        .ok_or(GaugeError::CoefficientRange)
}

fn check_field(geometry: &Geometry, field: &GaugeField) -> Result<(), GaugeError> {
    if geometry.shape() == field.shape() {
        Ok(())
    } else {
        Err(GaugeError::FieldShape)
    }
}

fn check_beta(beta: f64) -> Result<(), GaugeError> {
    if beta.is_finite() {
        Ok(())
    } else {
        Err(GaugeError::NonFiniteBeta)
    }
}
