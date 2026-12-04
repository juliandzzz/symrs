//! Exact static responses and low-frequency ingoing radial modes.
//!
//! Four-dimensional solutions use the negative Teukolsky weights `0, -1, -2`,
//! the phase convention `exp(-i ω t + i m φ)`, and subextremal Kerr. The
//! spin parameter is the exact rational `χ = a/M`; its horizon square root
//! is retained algebraically, not rounded.

mod coefficient;
mod mst;
mod static_kerr;
mod tangherlini;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Expr, ExprError};
use thiserror::Error;

pub use mst::{MstExpansion, mst_low_frequency};
pub use static_kerr::{StaticRadial, static_response};
pub use tangherlini::{
    TangherliniResponse, tangherlini_scalar_response, tangherlini_tensor_response,
};

/// Massless bosonic perturbation; the Teukolsky weight is minus the spin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Spin {
    Scalar = 0,
    Electromagnetic = 1,
    Gravitational = 2,
}

/// Validated harmonic and subextremal Kerr parameters for a radial mode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KerrMode {
    spin: Spin,
    ell: u32,
    m: i32,
    chi: BigRational,
    kappa_squared: BigRational,
    kappa: Expr,
}

/// Input, domain, and expression errors for radial responses.
#[derive(Debug, Error)]
pub enum ResponseError {
    #[error("multipole ell={ell} is smaller than spin {spin}")]
    SpinMultipole { ell: u32, spin: u32 },
    #[error("azimuthal index m={m} is outside -ell..=ell for ell={ell}")]
    AzimuthalIndex { ell: u32, m: i32 },
    #[error("Kerr spin must be a defined rational with |a/M| < 1")]
    NotSubextremal,
    #[error("the quadratic MST expansion needs ell >= 3, or the gravitational quadrupole")]
    MstLowMultipole,
    #[error("spacetime dimension D={0} must be at least four")]
    SpacetimeDimension(u32),
    #[error("Kodama–Ishibashi tensor harmonics require D >= 5, got {0}")]
    TensorSpacetimeDimension(u32),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl KerrMode {
    /// Constructs a mode with `ell >= spin`, `|m| <= ell` and `|χ| < 1`.
    ///
    /// # Errors
    /// Returns an error for an inadmissible harmonic or spin parameter.
    pub fn new(spin: Spin, ell: u32, m: i32, chi: BigRational) -> Result<Self, ResponseError> {
        if ell < spin as u32 {
            return Err(ResponseError::SpinMultipole {
                ell,
                spin: spin as u32,
            });
        }
        if m.unsigned_abs() > ell {
            return Err(ResponseError::AzimuthalIndex { ell, m });
        }
        if chi.denom().is_zero() || chi.numer().magnitude() >= chi.denom().magnitude() {
            return Err(ResponseError::NotSubextremal);
        }
        let chi = BigRational::new(chi.numer().clone(), chi.denom().clone());
        let kappa_squared = BigRational::one() - &chi * &chi;
        let kappa = Expr::pow_rational(
            exact(kappa_squared.clone()),
            BigRational::new(1.into(), 2.into()),
        )?;
        Ok(Self {
            spin,
            ell,
            m,
            chi,
            kappa_squared,
            kappa,
        })
    }

    /// A nonrotating mode; its radial solutions do not depend on `m`.
    ///
    /// # Errors
    /// Returns an error when `ell < spin`.
    pub fn schwarzschild(spin: Spin, ell: u32) -> Result<Self, ResponseError> {
        Self::new(spin, ell, 0, BigRational::zero())
    }

    /// Spin, multipole degree, and azimuthal index of the mode.
    pub const fn harmonic(&self) -> (Spin, u32, i32) {
        (self.spin, self.ell, self.m)
    }

    /// Dimensionless Kerr spin `χ = a/M`.
    pub const fn chi(&self) -> &BigRational {
        &self.chi
    }

    fn m_chi(&self) -> BigRational {
        &self.chi * q(self.m)
    }
}

fn q(value: impl Into<num_bigint::BigInt>) -> BigRational {
    BigRational::from_integer(value.into())
}

fn exact(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

#[cfg(test)]
mod tests;
