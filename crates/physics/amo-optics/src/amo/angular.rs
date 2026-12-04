//! Exact angular factors and weak-field shifts for atomic transitions.

use std::num::NonZeroU32;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::{Expr, ExprError};
use symrs_quantum::manybody::angular_momentum::{wigner_3j, wigner_6j, wigner_9j};
use thiserror::Error;

pub use symrs_quantum::manybody::angular_momentum::{AngularError, AngularLimits, Spin};

/// An angular-momentum eigenstate with a valid doubled magnetic projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MagneticState {
    j: Spin,
    twice_m: i64,
}

/// The angular momenta of two factors and their coupled total in the
/// Condon–Shortley convention. Factor order matters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CoupledMomentum {
    factors: [Spin; 2],
    total: Spin,
}

/// Inversion parity of an atomic state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Parity {
    Even,
    Odd,
}

/// Electric or magnetic radiation of positive integer multipole rank.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Multipole {
    Electric(NonZeroU32),
    Magnetic(NonZeroU32),
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum AtomicAngularError {
    #[error("magnetic projection 2m={twice_m} is incompatible with 2j={twice_j}")]
    InvalidProjection { twice_j: i64, twice_m: i64 },
    #[error("2j₁={first}, 2j₂={second} cannot couple to 2J={total}")]
    InvalidCoupling { first: i64, second: i64, total: i64 },
    #[error(transparent)]
    Wigner(#[from] AngularError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl MagneticState {
    pub fn new(j: Spin, twice_m: i64) -> Result<Self, AtomicAngularError> {
        if !projection_valid(i128::from(j.twice_j()), i128::from(twice_m)) {
            return Err(AtomicAngularError::InvalidProjection {
                twice_j: j.twice_j(),
                twice_m,
            });
        }
        Ok(Self { j, twice_m })
    }

    pub const fn j(self) -> Spin {
        self.j
    }

    pub const fn twice_m(self) -> i64 {
        self.twice_m
    }
}

impl CoupledMomentum {
    pub fn new(factors: [Spin; 2], total: Spin) -> Result<Self, AtomicAngularError> {
        if !triangle(factors[0].twice_j(), factors[1].twice_j(), total.twice_j()) {
            return Err(AtomicAngularError::InvalidCoupling {
                first: factors[0].twice_j(),
                second: factors[1].twice_j(),
                total: total.twice_j(),
            });
        }
        Ok(Self { factors, total })
    }

    pub const fn factors(self) -> [Spin; 2] {
        self.factors
    }

    pub const fn total(self) -> Spin {
        self.total
    }
}

/// Checks triangle and magnetic projection rules for ⟨j′m′|Tᵏ_q|jm⟩.
/// Passing these rules does not rule out an accidental zero in the 3j symbol
/// or a vanishing reduced matrix element.
pub fn tensor_selection_allows(
    bra: MagneticState,
    rank: Spin,
    twice_q: i64,
    ket: MagneticState,
) -> bool {
    tensor_rules(bra, rank.twice_j(), twice_q, ket)
}

/// Checks angular and inversion parity selection rules for a radiative
/// multipole component. Electric rank k has parity (−1)ᵏ, magnetic rank k
/// has parity (−1)ᵏ⁺¹.
pub fn multipole_selection_allows(
    bra: (MagneticState, Parity),
    multipole: Multipole,
    twice_q: i64,
    ket: (MagneticState, Parity),
) -> bool {
    let (rank, inversion_odd) = match multipole {
        Multipole::Electric(k) => (k.get(), k.get() % 2 == 1),
        Multipole::Magnetic(k) => (k.get(), k.get() % 2 == 0),
    };
    parity_allows(bra.1, ket.1, inversion_odd)
        && tensor_rules(bra.0, i64::from(rank) * 2, twice_q, ket.0)
}

/// Returns the Wigner–Eckart factor (−1)ʲ′⁻ᵐ′ (j′ k j; −m′ q m).
/// The matrix element is this factor times ⟨j′‖Tᵏ‖j⟩, with no additional
/// dimension factor. A forbidden component gives exact zero.
pub fn wigner_eckart_coefficient(
    bra: MagneticState,
    rank: Spin,
    twice_q: i64,
    ket: MagneticState,
    limits: AngularLimits,
) -> Result<Expr, AtomicAngularError> {
    let symbol = wigner_3j(
        [bra.j, rank, ket.j],
        [-bra.twice_m, twice_q, ket.twice_m],
        limits,
    )?;
    let exponent = (i128::from(bra.j.twice_j()) - i128::from(bra.twice_m)) / 2;
    Ok(symbol * phase(exponent))
}

/// Recouples a rank-k tensor acting only on the first factor. Multiply the
/// result by its single-factor reduced element. Unequal spectator momenta
/// give zero (additional spectator labels are the caller’s responsibility).
pub fn recouple_first_factor(
    bra: CoupledMomentum,
    rank: Spin,
    ket: CoupledMomentum,
    limits: AngularLimits,
) -> Result<Expr, AtomicAngularError> {
    let [a_bra, spectator] = bra.factors;
    let [a_ket, ket_spectator] = ket.factors;
    if spectator != ket_spectator {
        return Ok(Expr::integer(0));
    }
    let symbol = wigner_6j(
        [[a_bra, bra.total, spectator], [ket.total, a_ket, rank]],
        limits,
    )?;
    let twice_exponent = [a_bra, spectator, ket.total, rank]
        .into_iter()
        .map(|j| i128::from(j.twice_j()))
        .sum::<i128>();
    scale_by_dimension_root(symbol * phase(twice_exponent / 2), &[bra.total, ket.total])
}

/// Recouples the tensor product [T₁ᵏ¹ ⊗ T₂ᵏ²]ᵏ (coupled by Clebsch–Gordan
/// coefficients). Multiply the result by the two single-factor reduced
/// elements in factor order.
pub fn recouple_tensor_product(
    bra: CoupledMomentum,
    factor_ranks: [Spin; 2],
    rank: Spin,
    ket: CoupledMomentum,
    limits: AngularLimits,
) -> Result<Expr, AtomicAngularError> {
    let [a_bra, b_bra] = bra.factors;
    let [a_ket, b_ket] = ket.factors;
    let [k1, k2] = factor_ranks;
    let symbol = wigner_9j(
        [
            [a_bra, b_bra, bra.total],
            [a_ket, b_ket, ket.total],
            [k1, k2, rank],
        ],
        limits,
    )?;
    scale_by_dimension_root(symbol, &[bra.total, ket.total, rank])
}

/// Landé g factor in a pure coupled term, or `None` for J=0. For the
/// usual LS-coupled idealization, pass (L, S) as the factors and g = (1, 2).
pub fn lande_g(term: CoupledMomentum, g: [&BigRational; 2]) -> Option<BigRational> {
    if term.total.twice_j() == 0 {
        return None;
    }
    let total = four_casimir(term.total);
    let difference = four_casimir(term.factors[0]) - four_casimir(term.factors[1]);
    let weight = BigRational::new(&total + difference, &total * 2);
    Some(g[1] + &weight * (g[0] - g[1]))
}

/// Linear Zeeman shift μ_B g_J m B along the quantization axis. Assumes
/// the field is weak enough not to mix distinct coupled terms.
pub fn zeeman_shift(
    state: MagneticState,
    g: &BigRational,
    bohr_magneton: &Expr,
    field: &Expr,
) -> Expr {
    Expr::from_normalized_rational(g * rational(i128::from(state.twice_m), 2))
        * bohr_magneton
        * field
}

/// Linear Stark Hamiltonian element for a static field along the quantization
/// axis. The dipole convention is H′ = −d₀E; pass the signed reduced electric
/// dipole element, including charge if appropriate. Same-parity elements vanish.
pub fn linear_stark_element(
    bra: (MagneticState, Parity),
    ket: (MagneticState, Parity),
    reduced_dipole: &Expr,
    field: &Expr,
    limits: AngularLimits,
) -> Result<Expr, AtomicAngularError> {
    if !parity_allows(bra.1, ket.1, true) {
        return Ok(Expr::integer(0));
    }
    Ok(
        -wigner_eckart_coefficient(bra.0, Spin::new(2)?, 0, ket.0, limits)?
            * reduced_dipole
            * field,
    )
}

/// Quadratic Stark shift along the quantization axis from the supplied
/// scalar and tensor static polarizabilities. The convention for J ≥ 1 is
/// −E²/2 [α₀ + α₂ (3m² − J(J+1)) / (J(2J−1))]. For J < 1 only α₀ contributes.
pub fn quadratic_stark_shift(
    state: MagneticState,
    scalar_polarizability: &Expr,
    tensor_polarizability: &Expr,
    field: &Expr,
) -> Expr {
    let j = i128::from(state.j.twice_j());
    let polarizability = if j >= 2 {
        let m = BigInt::from(state.twice_m);
        let numerator = m.pow(2) * 3 - four_casimir(state.j);
        let weight = BigRational::new(numerator, BigInt::from(j) * (j - 1) * 2);
        scalar_polarizability + Expr::from_normalized_rational(weight) * tensor_polarizability
    } else {
        scalar_polarizability.clone()
    };
    Expr::from_normalized_rational(rational(-1, 2)) * polarizability * field * field
}

fn projection_valid(j: i128, m: i128) -> bool {
    m.abs() <= j && (j - m) % 2 == 0
}

fn triangle(a: i64, b: i64, c: i64) -> bool {
    let [a, b, c] = [a, b, c].map(i128::from);
    c >= (a - b).abs() && c <= a + b && (a + b + c) % 2 == 0
}

fn tensor_rules(bra: MagneticState, rank: i64, twice_q: i64, ket: MagneticState) -> bool {
    let q = i128::from(twice_q);
    triangle(bra.j.twice_j(), rank, ket.j.twice_j())
        && projection_valid(i128::from(rank), q)
        && i128::from(bra.twice_m) == i128::from(ket.twice_m) + q
}

fn parity_allows(bra: Parity, ket: Parity, inversion_odd: bool) -> bool {
    (bra != ket) == inversion_odd
}

fn phase(exponent: i128) -> i64 {
    if exponent % 2 == 0 { 1 } else { -1 }
}

fn scale_by_dimension_root(symbol: Expr, spins: &[Spin]) -> Result<Expr, AtomicAngularError> {
    if symbol.is_zero() {
        return Ok(symbol);
    }
    let dimension = spins
        .iter()
        .map(|j| BigInt::from(i128::from(j.twice_j()) + 1))
        .product::<BigInt>();
    Ok(symbol * Expr::pow_rational(Expr::integer(dimension), rational(1, 2))?)
}

fn four_casimir(j: Spin) -> BigInt {
    let n = i128::from(j.twice_j());
    BigInt::from(n * (n + 2))
}

fn rational(numerator: i128, denominator: i128) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

#[cfg(test)]
mod tests;
