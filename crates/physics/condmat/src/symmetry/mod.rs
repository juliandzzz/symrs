//! Exact crystallographic symmetry in primitive fractional coordinates.
//!
//! Real-space translations are measured in the full unitary translation
//! lattice; reciprocal coordinates pair with it without a metric or a factor
//! of 2π. Phases of Bloch translations use the convention exp(−2πi k·t).

pub mod indicators;
mod point;
mod projective;
mod seitz;
mod spin;

use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

pub use point::{CrystalPointGroup, PointGroup, Rotation};
pub use projective::{ProjectiveLittleGroup, Spin};
pub use seitz::{MagneticGroup, Seitz, SpatialKind};
pub use spin::{SpinDoubleCover, SpinSign};

/// A rational column vector in direct or reciprocal fractional coordinates.
pub type RationalVector = [BigRational; 3];

/// Errors in constructing or classifying lattice symmetries.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum SymmetryError {
    #[error("lattice rotation must have determinant ±1")]
    NonUnimodular,
    #[error("generators do not close to a finite crystallographic point group")]
    InfinitePointGroup,
    #[error("fractional unitary translation found; a primitive translation basis is required")]
    NonPrimitiveTranslation,
    #[error("spatial classification requires a finite-order lattice rotation")]
    InfiniteOrderRotation,
    #[error("rational coordinate has a zero denominator")]
    ZeroDenominator,
}

fn normalize_vector(vector: RationalVector) -> Result<RationalVector, SymmetryError> {
    if vector.iter().any(|value| value.denom().is_zero()) {
        return Err(SymmetryError::ZeroDenominator);
    }
    Ok(vector.map(|value| {
        let (numerator, denominator) = value.into_raw();
        BigRational::new(numerator, denominator)
    }))
}

fn mod_one(value: BigRational) -> BigRational {
    let floor = value.floor().to_integer();
    value - floor
}

#[cfg(test)]
mod tests;
