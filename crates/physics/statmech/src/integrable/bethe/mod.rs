//! Coordinate Bethe ansatz for a periodic spin-1/2 chain.
//!
//! The Hamiltonian is `1/2 Σ (σˣⱼσˣⱼ₊₁ + σʸⱼσʸⱼ₊₁ + Δ(σᶻⱼσᶻⱼ₊₁ − I))`.
//! A domain wall contributes `−Δ` on the diagonal and exchanges its two spins
//! with coefficient `+1`. The all-up state has energy zero; XXX is `Δ = 1`.
//! Momenta use `z = exp(ik)` and amplitudes use `z^x`, with sites starting at 0.

mod diagonalization;
mod gaps;
mod small_chain;
mod strings;

use symrs_algebra::AlgebraicNumberError;
use symrs_core::{Expr, ExprError};
use thiserror::Error;

pub use diagonalization::exact_diagonalization;
pub use gaps::{GapSector, six_site_gap_matching};
pub use small_chain::{BetheFamily, BetheWave, Momentum, small_chain_solutions};
pub use strings::{
    BetheString, TwoMagnonBoundState, two_magnon_bound_state, xxx_string, xxx_string_scattering,
    xxz_string, xxz_string_scattering,
};

/// Invalid chain or momentum data, undefined arithmetic, or an unsupported solution request.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BetheError {
    /// A periodic chain needs at least two sites.
    #[error("a periodic chain needs at least two sites, got {0}")]
    TooFewSites(usize),
    /// The number of down spins exceeds the number of sites.
    #[error("{magnons} magnons exceed the {sites} sites")]
    InvalidSector {
        /// Number of sites.
        sites: usize,
        /// Number of down spins.
        magnons: usize,
    },
    /// The bounded symbolic solver and diagonalization support four and six sites.
    #[error("small-chain routines only support four or six sites, got {0}")]
    UnsupportedSize(usize),
    /// No complete Bethe family is supplied for this half-filled XXZ sector.
    #[error("six-site half-filled XXZ solutions are only available at Δ = 0 and Δ = 1")]
    UnsupportedHalfFilledXxz,
    /// The gap characteristic polynomial failed its reflection/reality invariant.
    #[error("a six-site gap matching coefficient is not rational")]
    NonRationalGapCoefficient,
    /// The total-momentum cosine is outside its real domain.
    #[error("total-momentum cosine must be in [-1, 1]")]
    InvalidMomentumCosine,
    /// The symbolic expression contains undefined arithmetic.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// An exact number field operation failed.
    #[error(transparent)]
    Algebraic(#[from] AlgebraicNumberError),
}

/// A ratio before cancellation; a vanishing denominator is not a regular value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BetheRatio {
    numerator: Expr,
    denominator: Expr,
}

impl BetheRatio {
    /// The numerator before cancellation.
    pub fn numerator(&self) -> &Expr {
        &self.numerator
    }

    /// The denominator before cancellation.
    pub fn denominator(&self) -> &Expr {
        &self.denominator
    }

    /// Convert to a domain-checked symbolic expression.
    ///
    /// # Errors
    /// Returns an expression error when the denominator is identically zero.
    pub fn value(&self) -> Result<Expr, ExprError> {
        self.numerator.div(&self.denominator)
    }
}

/// Polynomial residuals and the domain on which they encode the regular Bethe equations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BetheEquations {
    residuals: Vec<Expr>,
    nonzero_factors: Vec<Expr>,
}

impl BetheEquations {
    /// The cleared residuals, one per momentum, to be set equal to zero.
    pub fn residuals(&self) -> &[Expr] {
        &self.residuals
    }

    /// Factors required to be nonzero: every `zⱼ` and every ordered scattering denominator.
    /// This guard does not prove that the corresponding wavefunction is nonzero.
    pub fn nonzero_factors(&self) -> &[Expr] {
        &self.nonzero_factors
    }
}

/// Amplitude ratio `A(…, right, left, …)/A(…, left, right, …)` for an adjacent exchange.
///
/// The contact equation fixes `S(z,w) = −(1+zw−2Δw)/(1+zw−2Δz)`.
pub fn two_body_scattering(delta: &Expr, left: &Expr, right: &Expr) -> BetheRatio {
    let common = Expr::add([Expr::integer(1), Expr::mul([left.clone(), right.clone()])]);
    let coupling = Expr::mul([Expr::integer(-2), delta.clone()]);
    let contact = |z: &Expr| Expr::add([common.clone(), Expr::mul([coupling.clone(), z.clone()])]);
    BetheRatio {
        numerator: neg(contact(right)),
        denominator: contact(left),
    }
}

/// Build `zⱼ^L ∏ₖ≠ⱼ S(zⱼ,zₖ) = 1` for the supplied ordered momenta.
///
/// These polynomial equations impose periodicity on regular plane-wave sums.
/// At scattering poles, coincident roots, or vanishing momenta, use separate
/// wavefunction/limiting arguments: the cleared equations alone are not a solver.
///
/// # Errors
/// Returns an error if `sites < 2`, there are more momenta than sites, or the
/// power construction encounters an undefined expression.
pub fn periodic_equations(
    sites: usize,
    delta: &Expr,
    momenta: &[Expr],
) -> Result<BetheEquations, BetheError> {
    validate_sector(sites, momenta.len())?;
    let mut residuals = Vec::with_capacity(momenta.len());
    let mut nonzero_factors = momenta.to_vec();
    for (i, z) in momenta.iter().enumerate() {
        let mut numerators = vec![Expr::pow(z.clone(), sites)?];
        let mut denominators = Vec::new();
        for (_, w) in momenta.iter().enumerate().filter(|(j, _)| i != *j) {
            let scattering = two_body_scattering(delta, z, w);
            numerators.push(scattering.numerator);
            denominators.push(scattering.denominator.clone());
            nonzero_factors.push(scattering.denominator);
        }
        residuals.push(Expr::add([
            Expr::mul(numerators),
            neg(Expr::mul(denominators)),
        ]));
    }
    Ok(BetheEquations {
        residuals,
        nonzero_factors,
    })
}

/// Energy `Σⱼ (zⱼ + zⱼ⁻¹ − 2Δ)` for regular coordinate roots.
///
/// # Errors
/// Returns an expression error at a vanishing momentum.
pub fn regular_energy(delta: &Expr, momenta: &[Expr]) -> Result<Expr, ExprError> {
    let shift = Expr::mul([Expr::integer(-2), delta.clone()]);
    momenta
        .iter()
        .map(|z| {
            Ok(Expr::add([
                z.clone(),
                Expr::pow(z.clone(), -1)?,
                shift.clone(),
            ]))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Expr::add)
}

/// Convert the rescaled XXX rapidity `x = 2λ/i` to `z = (x+1)/(x−1)`.
pub fn xxx_rapidity_momentum(x: &Expr) -> BetheRatio {
    BetheRatio {
        numerator: offset(x, 1),
        denominator: offset(x, -1),
    }
}

/// Convert the multiplicative XXZ rapidity `t = exp(2λ)` at `q = exp(η)`
/// to `z = (qt−1)/(t−q)`, where `2Δ = q+q⁻¹`.
///
/// # Errors
/// Returns an expression error at `q = 0`.
pub fn xxz_rapidity_momentum(t: &Expr, q: &Expr) -> Result<BetheRatio, ExprError> {
    let (q, _) = xxz_parameter(q)?;
    Ok(xxz_momentum_ratio(t, &q))
}

fn xxz_parameter(q: &Expr) -> Result<(Expr, Expr), ExprError> {
    let inverse = Expr::pow(q.clone(), -1)?;
    Ok((
        q.with_conditions(inverse.domain_conditions().iter().cloned()),
        inverse,
    ))
}

fn xxz_momentum_ratio(t: &Expr, q: &Expr) -> BetheRatio {
    BetheRatio {
        numerator: offset(&Expr::mul([q.clone(), t.clone()]), -1),
        denominator: Expr::add([t.clone(), neg(q.clone())]),
    }
}

fn validate_sector(sites: usize, magnons: usize) -> Result<(), BetheError> {
    if sites < 2 {
        return Err(BetheError::TooFewSites(sites));
    }
    if magnons > sites {
        return Err(BetheError::InvalidSector { sites, magnons });
    }
    Ok(())
}

fn offset(value: &Expr, amount: i64) -> Expr {
    Expr::add([value.clone(), Expr::integer(amount)])
}

fn neg(expr: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr])
}

#[cfg(test)]
mod tests;
