//! Exact list decoding and algebraic constructions of linear codes.

mod construction;
mod enumerator;
mod list;

pub use construction::{CyclicCode, ReedMullerCode, TannerCode};
pub use enumerator::WeightEnumerator;
pub use list::{
    ListDecodingCandidate, ListDecodingLimits, guruswami_sudan_list_decode, johnson_radius,
    sudan_list_decode,
};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum AdvancedCodeError {
    #[error("no interpolation parameters certify the requested radius")]
    InterpolationDegree,
    #[error("the exact computation exceeds its resource budget")]
    Budget,
    #[error("invalid parameters for the requested code construction")]
    Parameters,
    #[error(transparent)]
    Linear(#[from] super::LinearCodeError),
    #[error(transparent)]
    ReedSolomon(#[from] super::ReedSolomonError),
    #[error(transparent)]
    Polynomial(#[from] symrs_algebra::modular::finite_field::FiniteFieldError),
    #[error(transparent)]
    Extension(#[from] crate::ext_field::ExtFieldError),
}
