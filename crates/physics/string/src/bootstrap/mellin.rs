//! Exact four-point Mellin kinematics for identical external scalars of dimension `delta`.
//!
//! The Mandelstam variables satisfy `s + t + u = 4 delta`. The inverse transform uses
//! `U^(s/2) V^((t-2 delta)/2)`, where `U,V` are position-space cross ratios, and the
//! measure is `ds dt / (4 (2πi)^2)` times `Γ(delta-s/2)^2 Γ(delta-t/2)^2 Γ(delta-u/2)^2`.
//! Residues are coefficients of `1/(s-s0)`, not `1/(s0-s)`. Conformal blocks are
//! normalized to have unit coefficient of `U^(twist/2) (1-V)^spin` in the lightcone expansion.
//!
//! In 1D the scalar exchange data are formal Mellin continuation: the two cross ratios
//! are dependent. The GFF data in 1D are those of actual `SL(2)` blocks.

mod gff;
mod mack;
#[cfg(test)]
mod tests;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

pub use gff::{GffOpeData, gff_ope_data};
pub use mack::{ExchangeNormalization, ExchangePole, MackPolynomial};

/// Maximum spin for the cubic-work Mack polynomial construction.
pub const MAX_MACK_SPIN: u32 = 64;

/// Maximum exchange descendant level and maximum GFF radial or spin label.
pub const MAX_MELLIN_LABEL: u32 = 1024;

/// Input outside the domain of an exact Mellin or GFF formula.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum MellinError {
    #[error("the spacetime dimension must be positive")]
    InvalidSpacetimeDimension,
    #[error("one-dimensional conformal blocks have no spin label")]
    SpinInOneDimension,
    #[error("the scalar dimension must be positive and at or above the scalar unitarity bound")]
    InvalidScalarDimension,
    #[error("the spinning dimension must have positive twist and satisfy the spin unitarity bound")]
    InvalidSpinningDimension,
    #[error("the scalar exchange is at the free-field shortening point")]
    ShortScalarExchange,
    #[error("exact Mellin label {requested} exceeds the work limit {limit}")]
    Size { requested: u32, limit: u32 },
    #[error("an anomalous dimension requires a nonzero leading simple-pole coefficient")]
    MissingLeadingPole,
}

/// Crossing-symmetric polynomial contact vertices with unit Mellin coupling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactVertex {
    /// The zero-derivative vertex `M = 1`.
    Constant,
    /// The degree-two vertex `M = s² + t² + u²`.
    Quadratic,
}

impl ContactVertex {
    /// Evaluates the vertex with `u = 4 delta - s - t`.
    #[must_use]
    pub fn evaluate(self, delta: &BigRational, s: &BigRational, t: &BigRational) -> BigRational {
        match self {
            Self::Constant => BigRational::one(),
            Self::Quadratic => {
                let u = delta * integer(4) - s - t;
                s * s + t * t + &u * &u
            }
        }
    }
}

/// Extracts the first-order shift in dimension of an isolated primary from projected poles.
///
/// The inputs are the order-zero coefficient of `1/(s-s0)` and the first-order coefficient
/// of `1/(s-s0)^2`, in **the same** normalization. Expanding
/// `A(g)/(s - s0 - g gamma)` gives the double pole `g A(0) gamma/(s-s0)^2`.
/// A shift in dimension equals a shift in the pole location at fixed spin and level.
/// If the pole variable is `s/2`, its shift is instead `gamma/2`.
///
/// These are Laurent coefficients for the same operator after spin projection and removal
/// of overlapping descendants or other poles; raw poles of the stripped amplitude or its
/// Gamma measure are not in general these inputs. For unresolved degenerate primaries the
/// ratio gives a residue-weighted average, not individual anomalous dimensions.
///
/// # Errors
/// Returns [`MellinError::MissingLeadingPole`] for a zero order-zero coefficient.
pub fn anomalous_dimension_from_poles(
    leading_simple: &BigRational,
    first_order_double: &BigRational,
) -> Result<BigRational, MellinError> {
    if leading_simple.is_zero() {
        return Err(MellinError::MissingLeadingPole);
    }
    Ok(first_order_double / leading_simple)
}

fn validate_label(requested: u32, limit: u32) -> Result<(), MellinError> {
    if requested > limit {
        return Err(MellinError::Size { requested, limit });
    }
    Ok(())
}

fn half_dimension(dimension: u32) -> Result<BigRational, MellinError> {
    if dimension == 0 {
        return Err(MellinError::InvalidSpacetimeDimension);
    }
    Ok(BigRational::new(dimension.into(), 2.into()))
}

fn validate_scalar_dimension(delta: &BigRational, h: &BigRational) -> Result<(), MellinError> {
    if delta <= &BigRational::zero() || delta < &(h - BigRational::one()) {
        return Err(MellinError::InvalidScalarDimension);
    }
    Ok(())
}

fn integer(value: u32) -> BigRational {
    BigRational::from_integer(value.into())
}

fn rising(base: &BigRational, count: u32) -> BigRational {
    (0..count).fold(BigRational::one(), |product, k| {
        product * (base + integer(k))
    })
}

fn factorial(count: u32) -> BigInt {
    (1..=count).map(BigInt::from).product()
}
