//! Exact linear codes and generalized Reed–Solomon codes over finite fields.

mod linear;
mod reed_solomon;

pub use linear::{
    DistanceBudget, LinearCode, LinearCodeError, MAX_LINEAR_CODE_LENGTH, MAX_LINEAR_GENERATOR_ROWS,
};
pub use reed_solomon::{
    MAX_REED_SOLOMON_LENGTH, ReedSolomonCode, ReedSolomonDecoding, ReedSolomonError,
    ReedSolomonField, SymbolCorrection,
};
