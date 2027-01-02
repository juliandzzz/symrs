//! Equal-mass two-body finite-volume kinematics and elastic threshold formulas.
//!
//! The zeta function uses the normalized regular solid harmonics
//! `H_lm(r) = |r|^l Y_lm(r̂)`, including `H_00 = 1/sqrt(4π)`.
//! The periodic cubic box carries total momentum `P = 2πd/L`. For equal
//! masses the direct mesh is `r = γ̂⁻¹(n − d/2)`, where `γ̂` dilates
//! parallel to `d` by `γ` and leaves the perpendicular plane fixed.
//! The reciprocal mesh is `b = γ̂ k`, with shift phase `(−1)^(k·d)`.
//!
//! Write `x = q²`. The exact Poisson-resummed continuation at `s = 1`,
//! obtained by splitting the heat-kernel integral at `t = 1`, is
//!
//! ```text
//! Z_lm(1; x) = Σ_n H_lm(r) exp(x − |r|²)/(|r|² − x)
//!   + γ π^(3/2) ∫₀¹ t^(−3/2) {
//!         δ_l0 H_00 [exp(tx) − 1]
//!       + exp(tx) (−iπ/t)^l Σ_{k≠0} (−1)^(k·d) H_lm(b) exp(−π² |b|²/t)
//!     } dt − 2 γ π^(3/2) δ_l0 H_00 .
//! ```
//!
//! In particular the `−2` is the analytic continuation of the subtracted
//! reciprocal zero mode, not a numerically omitted shell. The evaluator
//! exposes real tesseral `l = 0, 2` and axial `l = 4, m = 0`. It does not
//! project little-group irreps, fit phase shifts, or solve coupled-channel
//! quantization conditions.
//! Conventions: Lüscher, Nucl. Phys. B354 (1991) 531–578;
//! Rummukainen and Gottlieb, Nucl. Phys. B450 (1995) 397–436.

use symrs::math::approximation::quadrature::numerical::NumericalQuadratureError;
use symrs_core::ExprError;
use thiserror::Error;

pub mod chpt;
mod geometry;
pub mod quantization;
mod threshold;
mod zeta;

pub use threshold::{
    chpt_pion_scattering_length, luscher_kcot_delta, luscher_threshold_energy_shift,
};
pub use zeta::{LuscherZetaEstimate, luscher_zeta};

/// Invalid finite-volume data or a failed numerical evaluation.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum FiniteVolumeError {
    #[error("q_squared must be finite and in [-16, 8]")]
    QSquared,
    #[error("gamma must be finite and in [1, 2], and must be 1 at rest")]
    Boost,
    #[error("supported harmonics are (0, 0), (2, m) with |m| <= 2, and (4, 0)")]
    Harmonic,
    #[error("zero-mode subtraction is only defined for the rest-frame S-wave")]
    ZeroModeSubtraction,
    #[error("abs_tol must be finite and at least 1e-14")]
    Tolerance,
    #[error("q_squared lies at or within rounding distance of the free shell {shell}")]
    FreeShell { shell: f64 },
    #[error("numerical estimate overflowed")]
    Overflow,
    #[error(transparent)]
    Quadrature(#[from] NumericalQuadratureError),
    #[error("{0} must be positive")]
    NonPositive(&'static str),
    #[error("gamma must be at least one")]
    QuantizationBoost,
    #[error("LO S-wave pion scattering is only defined for isospin 0 or 2")]
    PionIsospin,
    #[error(transparent)]
    Expression(#[from] ExprError),
}

#[cfg(test)]
mod tests;
