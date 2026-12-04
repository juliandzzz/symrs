//! Clean-band Kubo and nonlinear optical response, without broadening or a model of scattering.

pub mod optics;

use symrs::{DifferentiationError, Expr, ExprError, Symbol, differentiate};

/// Quantized TKNN Hall conductivity C e²/h for a 2D gapped occupied bundle.
pub fn tknn_conductivity(
    chern: i64,
    electron_charge: &Expr,
    planck: &Expr,
) -> Result<Expr, ExprError> {
    (chern * electron_charge * electron_charge).div(planck)
}

/// Contribution m ≠ n to Ωⁿ_ab for A = i⟨u|du⟩, using ∂H/∂k (not divided by ℏ).
/// Arguments are real/imaginary parts of ⟨n|∂ₐH|m⟩ and ⟨m|∂ᵦH|n⟩, and Eₘ−Eₙ.
/// Sum over m, then integrate the occupied curvature with the TKNN normalization.
pub fn kubo_curvature(
    dh_a: &[Expr; 2],
    dh_b: &[Expr; 2],
    energy_gap: &Expr,
) -> Result<Expr, ExprError> {
    (-2 * (&dh_a[0] * &dh_b[1] + &dh_a[1] * &dh_b[0])).div(&(energy_gap * energy_gap))
}

/// Fermi-sea integrand of D_ab = Σ_n ∫ [dk] f_n ∂ₐ Ωⁿ_b. In 2D b is the normal direction.
pub fn berry_dipole_density(
    curvature: &Expr,
    occupation: &Expr,
    coordinate: &Symbol,
) -> Result<Expr, DifferentiationError> {
    Ok(occupation * differentiate(curvature, coordinate)?)
}

#[cfg(test)]
mod tests;
