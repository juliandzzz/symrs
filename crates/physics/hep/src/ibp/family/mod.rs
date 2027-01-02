//! Integral families, propagators, and scalar-product inversion.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::RationalFunction;

mod aliases;
mod construction;
mod contraction;
mod error;
mod id;
mod kira;
mod orbit;
mod pinched;
mod propagator;
mod routing;

pub use self::construction::{IntegralFamily, IntegralFamilyBuilder, SectorAlias};
pub(crate) use self::contraction::Momentum;
pub use self::error::IntegralFamilyError;
pub use self::id::IntegralId;
pub use self::kira::KiraExport;
pub(in crate::ibp) use self::orbit::SeedOrbit;
pub use self::orbit::SymmetryMap;
pub use self::propagator::{Denominator, Propagator, ScalarProduct};

/// Builds the constant rational function `value`.
pub(crate) fn integer(value: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(BigInt::from(value)))
}

/// Builds the rational constant `numerator / denominator`.
pub(crate) fn fraction(numerator: i64, denominator: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::new(
        BigInt::from(numerator),
        BigInt::from(denominator),
    ))
}
