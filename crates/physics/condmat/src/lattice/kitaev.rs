//! Exact Kitaev chain topological data and flux-free honeycomb bands.

use std::collections::TryReserveError;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::cos;
use symrs_algebra::fields::complex_exact::GaussianRational;
use symrs_core::{Expr, ExprError};
use thiserror::Error;

/// Uniform spinless Kitaev chain with real rational hopping, pairing, and
/// chemical potential.
///
/// The terms are `-μ(c†_j c_j - 1/2)`, `-t(c†_j c_{j+1} + h.c.)`, and
/// `Δ(c_j c_{j+1} + h.c.)`. In the Majorana basis `a_j = c_j + c†_j`,
/// `b_j = -i(c_j - c†_j)`, the Hamiltonian is `(i/4) γ^T A γ`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KitaevChain {
    onsite: BigRational,
    upper: BigRational,
    lower: BigRational,
}

/// The bulk phase of the infinite chain. The class-D invariant is `+1` in
/// the trivial phase, `-1` in the topological phase, and undefined if gapless.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KitaevPhase {
    Trivial,
    Topological,
    Gapless,
}

/// Left and right Majorana candidates cut from the semi-infinite edge
/// solutions. Neither is asserted to be a finite-chain eigenvector unless
/// its exact residual vanishes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KitaevEdgeModes {
    profile: Vec<BigRational>,
    left_has_a: bool,
    boundary_residual: BigRational,
}

/// Flux-free Kitaev honeycomb model with real rational bond couplings.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KitaevHoneycomb {
    energy_squared_terms: [BigRational; 4],
}

/// Invalid model input or an edge-mode request outside its domain.
#[derive(Debug, Error)]
pub enum KitaevError {
    #[error("{parameter} has a zero denominator")]
    InvalidRational { parameter: &'static str },
    #[error("an open chain needs at least one site")]
    EmptyChain,
    #[error("edge-mode construction requires a gapped topological bulk, found {phase:?}")]
    NoTopologicalEdgeModes { phase: KitaevPhase },
    #[error("could not allocate the edge-mode profile")]
    EdgeProfileAllocation(#[from] TryReserveError),
    #[error("the {bond} bond phase must have unit norm")]
    InvalidBondPhase { bond: char },
}

impl KitaevChain {
    /// Constructs the chain in the real pairing gauge.
    ///
    /// # Errors
    /// Returns an error if a raw rational parameter has a zero denominator.
    pub fn new(
        hopping: BigRational,
        pairing: BigRational,
        chemical_potential: BigRational,
    ) -> Result<Self, KitaevError> {
        let t = normalized(hopping, "hopping")?;
        let delta = normalized(pairing, "pairing")?;
        let mu = normalized(chemical_potential, "chemical potential")?;
        Ok(Self {
            onsite: -mu,
            upper: &delta - &t,
            lower: -(t + delta),
        })
    }

    /// Returns the Pfaffians of the two-by-two Majorana block at `k=0, π`,
    /// in that order and with basis order `(a, b)`: `(-μ - 2t, -μ + 2t)`.
    pub fn bulk_pfaffians(&self) -> [BigRational; 2] {
        let bonds = &self.upper + &self.lower;
        [&self.onsite + &bonds, &self.onsite - &bonds]
    }

    /// Classifies the infinite chain, including gap closings away from
    /// `0, π` when pairing vanishes and the Pfaffians have opposite signs.
    pub fn bulk_phase(&self) -> KitaevPhase {
        let [zero, pi] = self.bulk_pfaffians();
        if zero.is_zero() || pi.is_zero() {
            KitaevPhase::Gapless
        } else if zero.is_positive() == pi.is_positive() {
            KitaevPhase::Trivial
        } else if self.upper == self.lower {
            KitaevPhase::Gapless
        } else {
            KitaevPhase::Topological
        }
    }

    /// Solves the zero-energy recurrence from each open end, retaining
    /// `sites` entries per candidate. For a finite chain the missing terms
    /// at the remote boundary can leave a nonzero residual.
    ///
    /// # Errors
    /// Returns an error for an empty chain, a bulk outside the gapped
    /// topological phase, or an unallocatable profile.
    pub fn edge_modes(&self, sites: usize) -> Result<KitaevEdgeModes, KitaevError> {
        if sites == 0 {
            return Err(KitaevError::EmptyChain);
        }
        let phase = self.bulk_phase();
        if phase != KitaevPhase::Topological {
            return Err(KitaevError::NoTopologicalEdgeModes { phase });
        }

        // Only the recurrence with the larger forward coefficient has both
        // characteristic roots inside the unit circle in the gapped phase.
        let left_has_a = self.lower.abs() > self.upper.abs();
        let (forward, backward) = if left_has_a {
            (&self.lower, &self.upper)
        } else {
            (&self.upper, &self.lower)
        };
        let mut profile = Vec::new();
        profile.try_reserve_exact(sites)?;
        let equation = |current: &BigRational, previous: Option<&BigRational>| {
            let onsite = &self.onsite * current;
            match previous {
                Some(previous) => onsite + backward * previous,
                None => onsite,
            }
        };
        let mut current = BigRational::one();
        for _ in 1..sites {
            let next = -equation(&current, profile.last()) / forward;
            profile.push(current);
            current = next;
        }
        let boundary_residual = equation(&current, profile.last());
        profile.push(current);
        Ok(KitaevEdgeModes {
            profile,
            left_has_a,
            boundary_residual,
        })
    }
}

impl KitaevEdgeModes {
    /// Returns the vectors `(left, right)`, both in ascending site order with
    /// components `[a_j, b_j]` per site. The component at each originating
    /// edge is `1`; the vectors are not unit-normalized.
    pub fn vectors(&self) -> (Vec<[BigRational; 2]>, Vec<[BigRational; 2]>) {
        let embed = |amplitude: &BigRational, in_a| {
            if in_a {
                [amplitude.clone(), BigRational::zero()]
            } else {
                [BigRational::zero(), amplitude.clone()]
            }
        };
        let left = self
            .profile
            .iter()
            .map(|x| embed(x, self.left_has_a))
            .collect();
        let right = self
            .profile
            .iter()
            .rev()
            .map(|x| embed(x, !self.left_has_a))
            .collect();
        (left, right)
    }

    /// Returns `||i A v||² / ||v||²` exactly, the same for either candidate.
    /// Zero certifies both are exact finite-chain zero modes; a nonzero value
    /// measures the residual and is not an energy eigenvalue or splitting.
    pub fn residual_squared(&self) -> BigRational {
        let norm_squared: BigRational = self.profile.iter().map(|x| x * x).sum();
        (&self.boundary_residual * &self.boundary_residual) / norm_squared
    }
}

impl KitaevHoneycomb {
    /// Constructs the model with the spin Hamiltonian `-Σ J_α σ^α_i σ^α_j`.
    ///
    /// # Errors
    /// Returns an error if a raw rational coupling has a zero denominator.
    pub fn new(j_x: BigRational, j_y: BigRational, j_z: BigRational) -> Result<Self, KitaevError> {
        let x = normalized(j_x, "J_x")?;
        let y = normalized(j_y, "J_y")?;
        let z = normalized(j_z, "J_z")?;
        let four = BigRational::from_integer(4.into());
        let eight = &four + &four;
        Ok(Self {
            energy_squared_terms: [
                four * (&x * &x + &y * &y + &z * &z),
                &eight * &x * &z,
                &eight * &y * &z,
                eight * x * y,
            ],
        })
    }

    /// Returns the ordered Majorana Bloch branches `[-E, E]`, with
    /// `E = 2 |J_z + J_x exp(i θ_x) + J_y exp(i θ_y)|` at real bond angles
    /// `θ_x, θ_y` relative to the intracell `z` bond. The positive branch
    /// is the matter-Majorana excitation energy in this gauge; there is no
    /// flux excitation or physical-state projection in this calculation.
    ///
    /// # Errors
    /// Propagates an expression error when constructing the real square root.
    pub fn flux_free_spectrum(
        &self,
        theta_x: &Expr,
        theta_y: &Expr,
    ) -> Result<[Expr; 2], ExprError> {
        let difference = Expr::add([
            theta_x.clone(),
            Expr::mul([Expr::integer(-1), theta_y.clone()]),
        ]);
        let cosines = [
            Expr::integer(1),
            cos(theta_x),
            cos(theta_y),
            cos(difference),
        ];
        let square = Expr::add(self.energy_squared_terms.iter().zip(cosines).map(
            |(coefficient, cosine)| {
                Expr::mul([Expr::from_normalized_rational(coefficient.clone()), cosine])
            },
        ));
        let energy = Expr::pow_rational(square, BigRational::new(1.into(), 2.into()))?;
        Ok([Expr::mul([Expr::integer(-1), energy.clone()]), energy])
    }

    /// Evaluates `E²` exactly at unit Gaussian-rational phases `exp(i θ_x)`
    /// and `exp(i θ_y)`. This does not round square roots: the two band
    /// energies are `±sqrt(E²)`.
    ///
    /// # Errors
    /// Returns an error if either phase does not have unit norm.
    pub fn flux_free_energy_squared_at_phases(
        &self,
        phase_x: &GaussianRational,
        phase_y: &GaussianRational,
    ) -> Result<BigRational, KitaevError> {
        for (bond, phase) in [('x', phase_x), ('y', phase_y)] {
            if !phase.norm_squared().is_one() {
                return Err(KitaevError::InvalidBondPhase { bond });
            }
        }
        let relative = phase_x.clone() * phase_y.conjugate();
        let cosines = [
            &BigRational::one(),
            phase_x.real_part(),
            phase_y.real_part(),
            relative.real_part(),
        ];
        Ok(self
            .energy_squared_terms
            .iter()
            .zip(cosines)
            .map(|(c, x)| c * x)
            .sum())
    }
}

fn normalized(value: BigRational, parameter: &'static str) -> Result<BigRational, KitaevError> {
    let (numerator, denominator) = value.into_raw();
    if denominator.is_zero() {
        return Err(KitaevError::InvalidRational { parameter });
    }
    Ok(BigRational::new(numerator, denominator))
}

#[cfg(test)]
#[path = "bdg/kitaev_tests.rs"]
mod tests;
