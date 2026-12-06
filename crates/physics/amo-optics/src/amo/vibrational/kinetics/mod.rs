//! Canonical transition-state and microcanonical state-counting formulas.

mod eckart;
mod state_count;

use symrs_core::Expr;

use super::Result;
use super::domain::{nonnegative, positive, real};

pub use eckart::{EckartBarrier, EckartThermalIntegral};
pub use state_count::{StateCountLimits, StateCounts, beyer_swinehart, rrkm_on_grid};

/// Eyring rate `κ (k_B T/h) exp(-ΔG‡/(k_B T))` for a single dividing surface.
///
/// Pass `1` for the classical transmission factor `κ`. All energies must use
/// the same per-system units; `h` uses those energy units times the time unit.
pub fn eyring_tst(
    thermal_energy: &Expr,
    planck: &Expr,
    activation_gibbs: &Expr,
    transmission: &Expr,
) -> Result<Expr> {
    let kt = positive(thermal_energy, "positive k_B T required")?;
    let h = positive(planck, "positive Planck constant required")?;
    let barrier = real(activation_gibbs, "real activation Gibbs energy required")?;
    let kappa = nonnegative(transmission, "nonnegative transmission factor required")?;
    Ok(kappa * kt.div(&h)? * Expr::apply("exp", [(-barrier).div(&kt)?]))
}

/// Leading high-temperature Wigner correction `1 + (ℏ|ω‡|/k_B T)²/24`.
///
/// The unstable frequency is passed as its nonnegative energy magnitude
/// `imaginary_quantum = ℏ|ω‡|`, not an imaginary `Expr`. This is a second-order
/// approximation, even though its representation is exact.
pub fn wigner_correction(imaginary_quantum: &Expr, thermal_energy: &Expr) -> Result<Expr> {
    let quantum = nonnegative(
        imaginary_quantum,
        "nonnegative barrier frequency quantum required",
    )?;
    let kt = positive(thermal_energy, "positive k_B T required")?;
    Ok(Expr::integer(1) + quantum.div(&kt)?.pow_i64(2)? * Expr::rational(1, 24)?)
}

/// Microcanonical RRKM rate `N‡(E-E₀) / (h ρ(E))`.
///
/// `transition_sum` counts energetically accessible states of the dividing
/// surface excluding its unstable mode. `reactant_density` is states per
/// energy unit (not the bin count), and must be positive.
pub fn rrkm_rate(transition_sum: &Expr, reactant_density: &Expr, planck: &Expr) -> Result<Expr> {
    let sum = nonnegative(transition_sum, "nonnegative transition-state sum required")?;
    let density = positive(reactant_density, "positive reactant state density required")?;
    let h = positive(planck, "positive Planck constant required")?;
    Ok(sum.div(&(h * density))?)
}
