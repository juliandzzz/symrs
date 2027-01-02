//! Typed failures at Markov model and analysis boundaries.

use symrs::math::{NumericEvaluationError, SymbolicMatrixError};
use symrs::transform::TransformError;
use thiserror::Error;

use crate::ProbabilityError;

/// A Markov matrix, parameter, or requested operation is outside its domain.
#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum MarkovError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("a Markov matrix must be nonempty and square, not {rows} by {columns}")]
    Shape { rows: usize, columns: usize },
    #[error("row {row} does not sum to {expected}")]
    RowSum { row: usize, expected: u8 },
    #[error("entry ({row}, {column}) has an invalid value: {source}")]
    Entry {
        row: usize,
        column: usize,
        source: ProbabilityError,
    },
    #[error("state {state} is outside 0..{states}")]
    State { state: usize, states: usize },
    #[error("the chain has more than one closed class and no unique stationary law")]
    NonUniqueStationaryLaw,
    #[error("every closed class must be a singleton for absorption analysis")]
    NotAbsorbing,
    #[error("the operation requires an irreducible chain")]
    Reducible,
    #[error("the chain is not reversible")]
    NotReversible,
    #[error("detailed balance could not be decided symbolically")]
    UndecidedReversibility,
    #[error("mixing tolerance must be finite and strictly between zero and one half")]
    MixingTolerance,
    #[error("the discrete-time chain is periodic and cannot mix")]
    Periodic,
    #[error("spectral bound requires an exact rational transition or generator matrix")]
    NonRationalSpectrum,
    #[error("a one-state chain has no nonconstant spectral mode")]
    NoNonconstantMode,
    #[error("the exact matrix eigenvalue decomposition did not identify the stationary mode")]
    StationaryEigenvalueUnavailable,
    #[error("the rational spectral interval is too wide to certify a positive gap")]
    SpectralResolution,
    #[error("a computed bound is outside the finite binary64 range")]
    NumericalRange,
    #[error("exact conductance search exhausted its budget of {limit} search nodes")]
    ConductanceLimit { limit: usize },
    #[error("the birth and death rate arrays must have the same length")]
    BirthDeathShape,
    #[error(transparent)]
    Probability(#[from] ProbabilityError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error("could not normalize a Markov expression: {0}")]
    Normalization(#[source] Box<TransformError>),
    #[error(transparent)]
    Numeric(#[from] NumericEvaluationError),
    #[error(transparent)]
    Polynomial(#[from] symrs::PolynomialError),
    #[error(transparent)]
    AlgebraicRoot(#[from] symrs::math::RealAlgebraicError),
    #[error(transparent)]
    CertifiedRoot(#[from] symrs::math::CertifiedRealAlgebraicError),
}
