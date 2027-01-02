//! Input checks shared by the finite-game models.

use num_rational::BigRational;
use num_traits::Signed;
use symrs::math::LinearProgramError;
use symrs_algebra::linear::exact_field::{FieldError, UncertifiedRational};
use thiserror::Error;

/// Validation and exact equilibrium-computation failures.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum GameError {
    /// A caller interrupted an exhaustive support or constraint enumeration.
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    /// The exact matrix computation failed or was cancelled.
    #[error(transparent)]
    Matrix(#[from] FieldError<UncertifiedRational>),
    /// An input payoff or valuation matrix is empty or ragged.
    #[error("expected a nonempty rectangular matrix")]
    InvalidMatrix,
    /// A ratio constructed without normalization has a nonpositive denominator.
    #[error("expected rational values with positive denominators")]
    InvalidRational,
    /// The two payoff matrices do not have the same shape.
    #[error("bimatrix payoff shapes differ")]
    BimatrixShapeMismatch,
    /// A single-population payoff matrix is not square.
    #[error("expected square single-population payoffs")]
    NonSquarePayoffs,
    /// A strategy fails its required simplex or interior-simplex domain.
    #[error("strategy is not in the required simplex domain")]
    InvalidStrategy,
    /// The entropic mirror-descent step size is not strictly positive.
    #[error("mirror-descent step size must be strictly positive")]
    NonpositiveStepSize,
    /// A full-support reference is not a replicator rest point.
    #[error("reference strategy does not give equal payoffs to all actions")]
    NonStationaryReference,
    /// The symmetric payoff part is not negative definite on the simplex tangent space.
    #[error("payoff quadratic form is not strictly negative on nonzero simplex tangents")]
    NotStrictlyDissipative,
    /// The exhaustive search would exceed the support-pair budget.
    #[error("Nash support search exceeds the budget of {max_pairs} pairs")]
    SupportPairLimit {
        /// Caller-selected maximum number of support pairs.
        max_pairs: usize,
    },
    /// Standard-form construction or exact simplex failed.
    #[error(transparent)]
    LinearProgram(#[from] LinearProgramError),
    /// No agent with that index is present in the profile.
    #[error("agent index {0} is outside the profile")]
    UnknownAgent(usize),
    /// The deviation did not report a valuation for every alternative.
    #[error("unilateral report length differs from the number of alternatives")]
    InvalidReportLength,
    /// The supplied CDF evaluation is outside [0, 1].
    #[error("CDF value is outside [0, 1]")]
    InvalidCdf,
    /// The supplied density evaluation is not strictly positive.
    #[error("density must be strictly positive")]
    NonpositiveDensity,
}

pub(super) fn matrix_shape(matrix: &[Vec<BigRational>]) -> Result<(usize, usize), GameError> {
    let columns = matrix.first().ok_or(GameError::InvalidMatrix)?.len();
    if columns == 0 || matrix.iter().any(|row| row.len() != columns) {
        return Err(GameError::InvalidMatrix);
    }
    matrix.iter().try_for_each(validate_rationals)?;
    Ok((matrix.len(), columns))
}

pub(super) fn validate_rationals<'a>(
    values: impl IntoIterator<Item = &'a BigRational>,
) -> Result<(), GameError> {
    if values.into_iter().any(|value| !value.denom().is_positive()) {
        return Err(GameError::InvalidRational);
    }
    Ok(())
}

pub(super) fn is_distribution(values: &[BigRational], size: usize) -> bool {
    values.len() == size
        && validate_rationals(values).is_ok()
        && values.iter().all(|value| !value.is_negative())
        && values.iter().sum::<BigRational>() == BigRational::ONE
}
