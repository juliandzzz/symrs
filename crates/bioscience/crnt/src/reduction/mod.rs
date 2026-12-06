//! Exact quasi-steady-state reduction in explicitly scaled, independent coordinates.
//!
//! The input is `dx/dt = f(x,z)`, `ε dz/dt = g(x,z)` with `ε > 0`, and
//! `f` and `g` independent of `ε`. On the fast time `t/ε`, the layer system
//! freezes `x` and evolves `z` by `g`. The reduced equations substitute a
//! regular fast equilibrium graph `z = h(x)` into `f`. This module does not
//! infer a physical scaling or guarantee convergence for finite `ε`, attraction
//! of initial data, invariance of a region, or global Tikhonov validity.

use std::collections::{BTreeMap, BTreeSet};

use symrs::real_geometry::{CadLimits, formula::RealFormula};
use symrs::{Expr, RationalFunction, RealAlgebraic, Symbol};

use crate::error::CrntError;
use crate::network::{ReactionNetwork, Species};

mod conservation;
mod domain;
mod elimination;

pub use conservation::ScaledConservationLaw;

/// A rational slow–fast vector field in independent coordinates, with explicit
/// strict positivity constraints (e.g. on reconstructed concentrations).
#[derive(Clone, Debug)]
pub struct FastSlowSystem {
    slow: Vec<(Symbol, Expr)>,
    fast: Vec<(Symbol, Expr)>,
    parameters: BTreeSet<Symbol>,
    positive: Vec<Expr>,
}

/// The exact regular critical graph and reduced slow vector field.
#[derive(Clone, Debug)]
pub struct ReducedSystem {
    fast_graph: BTreeMap<Symbol, RationalFunction>,
    slow_odes: BTreeMap<Symbol, RationalFunction>,
    domain: RealFormula,
    hurwitz: RealFormula,
    coordinates: BTreeSet<Symbol>,
    conservation_laws: Vec<ScaledConservationLaw>,
}

/// Pointwise fast Hurwitz stability on the intersection of a requested region
/// and the admissible critical-graph domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FastStabilityCoverage {
    /// The intersection has no admissible points.
    EmptyDomain,
    /// The fast Jacobian is Hurwitz at every point of the nonempty intersection.
    HurwitzEverywhere,
    /// At least one admissible point does not have a Hurwitz fast Jacobian.
    NotHurwitzEverywhere,
}

impl FastSlowSystem {
    /// Takes ordered `(coordinate, RHS)` pairs for `f` and `g` and expressions
    /// required to be strictly positive. All other symbols are fixed parameters.
    /// The formal scale `ε` is not an input symbol. For concentrations already
    /// eliminated by a conservation relation, pass their reconstruction as
    /// a positivity expression. No implicit positivity is assumed.
    pub fn new(
        slow: Vec<(Symbol, Expr)>,
        fast: Vec<(Symbol, Expr)>,
        positive: Vec<Expr>,
    ) -> Result<Self, CrntError> {
        let coordinates: BTreeSet<_> = slow.iter().chain(&fast).map(|(key, _)| key).collect();
        if fast.is_empty() || coordinates.len() != slow.len() + fast.len() {
            return Err(CrntError::InvalidReduction {
                reason: "use distinct coordinates and at least one fast coordinate",
            });
        }
        let parameters = slow
            .iter()
            .chain(&fast)
            .map(|(_, rhs)| rhs)
            .chain(&positive)
            .flat_map(Expr::free_symbols_iter)
            .filter(|key| !coordinates.contains(key))
            .cloned()
            .collect();
        Ok(Self {
            slow,
            fast,
            parameters,
            positive,
        })
    }

    /// Uses the network mass-action RHS and imposes `ε` on the derivative of
    /// each listed species, leaving every other species slow. All concentrations
    /// and rate parameters are required to be strictly positive. This is a
    /// coordinate scaling, not a split into fast and slow reactions. Arbitrary
    /// choices need not model a physical timescale and generally change the
    /// conserved totals from the unscaled network. To eliminate neutral fast
    /// directions or use a different physical scaling, supply an independent
    /// chart with [`Self::new`].
    pub fn from_network(
        network: &ReactionNetwork,
        fast_species: &[Species],
    ) -> Result<Self, CrntError> {
        let selected: BTreeSet<_> = fast_species.iter().map(Species::symbol).collect();
        let species: Vec<_> = network.species().map(Species::symbol).collect();
        if selected.len() != fast_species.len() || !selected.iter().all(|key| species.contains(key))
        {
            return Err(CrntError::InvalidReduction {
                reason: "fast species must occur in the network and cannot be repeated",
            });
        }
        let positive = species
            .iter()
            .copied()
            .chain(&network.parameters())
            .map(|key| Expr::symbol(key.name()))
            .collect();
        let (fast, slow) = species
            .into_iter()
            .cloned()
            .zip(network.mass_action_odes()?)
            .partition(|(key, _)| selected.contains(key));
        Self::new(slow, fast, positive)
    }

    /// Ordered slow equations `dx/dt = f(x,z)`.
    pub fn slow_equations(&self) -> &[(Symbol, Expr)] {
        &self.slow
    }

    /// Ordered exact fast right hand sides `g(x,z)`; impose `g(x,z) = 0`
    /// (on their defined domain) to form the critical equations.
    pub fn fast_equations(&self) -> &[(Symbol, Expr)] {
        &self.fast
    }

    pub fn parameters(&self) -> &BTreeSet<Symbol> {
        &self.parameters
    }
}

impl ReducedSystem {
    /// Rational fast coordinates `h(x)`; valid only on [`Self::domain`].
    pub fn fast_graph(&self) -> &BTreeMap<Symbol, RationalFunction> {
        &self.fast_graph
    }

    /// The slow RHS `f(x,h(x))`; valid only on [`Self::domain`].
    pub fn slow_odes(&self) -> &BTreeMap<Symbol, RationalFunction> {
        &self.slow_odes
    }

    /// All slow coordinates and fixed parameters of the chart.
    pub fn coordinates(&self) -> &BTreeSet<Symbol> {
        &self.coordinates
    }

    /// The exact admissible locus of the regular graph, including definedness,
    /// fast matrix nonsingularity, and requested positivity.
    pub fn domain(&self) -> &RealFormula {
        &self.domain
    }

    /// Basis of exact rational linear conservation laws for the ε-scaled chart,
    /// together with the corresponding slow-limit conservation weights.
    pub fn conservation_laws(&self) -> &[ScaledConservationLaw] {
        &self.conservation_laws
    }

    /// The part of the admissible graph where the frozen fast Jacobian is
    /// Hurwitz (all eigenvalues have strictly negative real part).
    pub fn fast_hurwitz_locus(&self) -> RealFormula {
        RealFormula::and_all([self.domain.clone(), self.hurwitz.clone()])
    }

    /// Tests fast linear attraction at one admissible exact real point. A
    /// `false` result means non-Hurwitz, which need not imply instability.
    pub fn fast_hurwitz_at(
        &self,
        point: &BTreeMap<Symbol, RealAlgebraic>,
        limits: CadLimits,
    ) -> Result<bool, CrntError> {
        let sample = self
            .coordinates
            .iter()
            .map(|coordinate| {
                let value = point
                    .get(coordinate)
                    .ok_or_else(|| CrntError::MissingValue(coordinate.clone()))?;
                Ok((coordinate.clone(), value.clone()))
            })
            .collect::<Result<Vec<_>, CrntError>>()?;
        if !self.domain.evaluate(&sample, limits)? {
            return Err(CrntError::InvalidReductionPoint {
                reason: "the point does not satisfy the reduction domain",
            });
        }
        Ok(self.hurwitz.evaluate(&sample, limits)?)
    }

    /// Certifies pointwise fast Hurwitz stability across the admissible part
    /// of `region`, with an exact real decision procedure. Even an affirmative
    /// result does not imply a uniform spectral gap or global validity of QSSA.
    pub fn fast_hurwitz_on(
        &self,
        region: &RealFormula,
        limits: CadLimits,
    ) -> Result<FastStabilityCoverage, CrntError> {
        if !region.free_variables().is_subset(&self.coordinates) {
            return Err(CrntError::InvalidReduction {
                reason: "a stability region can only reference retained coordinates and parameters",
            });
        }
        let domain = RealFormula::and_all([self.domain.clone(), region.clone()]);
        let failures = RealFormula::and_all([domain.clone(), !self.hurwitz.clone()]);
        if exists(failures).decide_with_limits(limits)?.is_true() {
            return Ok(FastStabilityCoverage::NotHurwitzEverywhere);
        }
        if exists(domain).decide_with_limits(limits)?.is_true() {
            Ok(FastStabilityCoverage::HurwitzEverywhere)
        } else {
            Ok(FastStabilityCoverage::EmptyDomain)
        }
    }
}

fn exists(formula: RealFormula) -> RealFormula {
    formula
        .free_variables()
        .into_iter()
        .rfold(formula, |body, key| RealFormula::exists(key, body))
}

#[cfg(test)]
mod tests;
