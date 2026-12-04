//! Exact local anomaly polynomials and Green–Schwarz identities in six and ten dimensions.
//!
//! Gauge traces use `iF/(2π)` and tangent Pontryagin classes use the corresponding
//! oriented real-bundle roots. See [`GaugeFactor`] for the reference traces.
//! Polynomial identities here are local statements, not global cancellation proofs.

mod gauge;
mod polynomial;
mod six_dimensional;
mod ten_dimensional;

use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

pub use gauge::{GaugeAlgebra, GaugeFactor};
pub use polynomial::{
    CharacteristicPolynomial, EulerRank, Invariant, TracePower, a_hat, ch, curvature_trace, l_genus,
};
pub use six_dimensional::{
    GreenSchwarz6d, Hypermultiplet, anomaly_polynomial_6d, certify_green_schwarz_6d,
    gravitational_count_defect_6d,
};
pub use ten_dimensional::{
    GreenSchwarz10d, TypeIibAnomaly, anomaly_polynomial_10d, certify_green_schwarz_10d,
    type_iib_anomaly,
};

/// Invalid local anomaly inputs or failed exact Green–Schwarz identities.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum AnomalyError {
    #[error("invalid classical gauge factor at index {index}")]
    InvalidGaugeFactor { index: usize },
    #[error("expected at most six curvature traces, found {supplied}")]
    TooManyTraces { supplied: usize },
    #[error("expected homogeneous form degree {expected}")]
    WrongFormDegree { expected: u8 },
    #[error(
        "ten-dimensional Green–Schwarz factorization requires gauge dimension 496, found {dimension}"
    )]
    WrongGaugeDimension { dimension: BigInt },
    #[error("ten-dimensional anomaly does not factor as X₄ X₈")]
    NonFactorizing10d,
    #[error("hypermultiplet at index {index} uses an invalid gauge invariant")]
    InvalidMatterInvariant { index: usize },
    #[error("six-dimensional irreducible gravitational anomaly: H − V + 29 T − 273 = {defect}")]
    IrreducibleGravity6d { defect: BigRational },
    #[error("expected {expected} four-forms and a square tensor pairing of that size")]
    WrongTensorShape { expected: u64 },
    #[error("tensor four-form at index {index} uses an invalid gauge invariant")]
    InvalidFourFormInvariant { index: usize },
    #[error("tensor pairing is not symmetric")]
    NonSymmetricTensorPairing,
    #[error("tensor pairing does not have signature (1, {tensors})")]
    WrongTensorSignature { tensors: u32 },
    #[error("six-dimensional anomaly does not equal the supplied tensor form")]
    NonFactorizing6d,
}

#[cfg(test)]
mod tests;
