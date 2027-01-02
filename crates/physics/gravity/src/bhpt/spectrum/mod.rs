//! Spin-weighted spheroidal eigenvalues and radial Teukolsky resonances.
//!
//! We use geometrized units `G = c_light = 1`, mass `M > 0`, and mode
//! dependence `exp(i m phi - i omega t)`. Thus a damped mode has
//! `Im(omega) < 0`. The dimensionless radial inputs are `w = M*omega` and
//! `chi = a/M` with `a` the Kerr specific angular momentum. The angular
//! expansion parameter is `c = a*omega = chi*w`.
//!
//! The angular eigenvalue `A = {}_s A_lm(c)` is defined by
//! `[(1-x²)S']' + [c²x² - 2csx + s + A - (m+sx)²/(1-x²)]S = 0`
//! for `x = cos(theta)` and a solution regular at both poles. In particular,
//! `A(0) = l(l+1) - s(s+1)` and the radial separation constant is
//! `lambda = A + c² - 2mc`, not `A` itself.

mod angular;
mod radial;

pub use angular::{radial_separation_series, spheroidal_eigenvalue_series};
pub use radial::{
    LeaverRadial, LeaverRootLimits, RadialCoefficients, kerr_leaver_radial,
    schwarzschild_gravitational_fundamental, schwarzschild_leaver_radial,
    schwarzschild_leaver_residual, schwarzschild_leaver_root,
    schwarzschild_leaver_root_with_limits,
};

use num_bigint::BigInt;
use symrs::math::{HighPrecisionError, NumericEvaluationError};
use symrs_core::ExprError;
use thiserror::Error;

/// Failure in an angular series, radial recurrence, or numeric continued fraction.
#[derive(Debug, Error)]
pub enum SpectrumError {
    #[error("degree {ell} must be at least max(|{spin}|, |{m}|)")]
    InvalidMode { spin: i32, ell: u32, m: i32 },
    #[error("angular series order {0} exceeds representable or allocatable workspace")]
    SeriesWorkspace(usize),
    #[error("Kerr spin chi must satisfy |chi| < 1")]
    NotSubextremal,
    #[error("continued-fraction tail denominator vanishes at index {0}")]
    ContinuedFractionPole(u32),
    #[error("Schwarzschild Leaver root did not converge at both truncation depths")]
    RootNotConverged,
    #[error("Schwarzschild Leaver root depth must be positive and safely doubleable, got {0}")]
    InvalidRootDepth(u32),
    #[error("Schwarzschild Leaver root requires at least 80 fractional precision bits")]
    InsufficientRootPrecision,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Evaluation(#[from] NumericEvaluationError),
    #[error(transparent)]
    Precision(#[from] HighPrecisionError),
}

fn validate_mode(spin: i32, ell: u32, m: i32) -> Result<(), SpectrumError> {
    if ell < spin.unsigned_abs().max(m.unsigned_abs()) {
        return Err(SpectrumError::InvalidMode { spin, ell, m });
    }
    Ok(())
}

fn spherical_eigenvalue(spin: i32, ell: u32) -> BigInt {
    let l = BigInt::from(ell);
    let s = BigInt::from(spin);
    &l * (&l + 1) - &s * (&s + 1)
}

#[cfg(test)]
mod tests;
