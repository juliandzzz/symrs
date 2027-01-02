//! Exact local reduction of `dY/dx = A(x) Y` over `Q(x)`.
//! The working coordinate is `z = x - a` or `z = 1/x`; outputs are always in `x`.

use std::convert::Infallible;
use std::num::NonZeroUsize;

use num_rational::BigRational;
use symrs_algebra::linear::{MatrixShapeError, exact_field::FieldError};
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError,
};
use symrs_core::{Cancelled, check_cancelled};
use thiserror::Error;

use crate::Symbol;
use crate::math::{DifferentiationError, differentiate};

mod local;
mod pencil;

use local::{Chart, map_entries};
use pencil::Profile;

/// A rational finite place or the place at infinity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReductionPoint {
    /// Local parameter `x - a`.
    Finite(BigRational),
    /// Local parameter `1/x` (including the derivative of the inversion).
    Infinity,
}

/// Integer components of the Moser measure `p + r/n` of an `n`-dimensional system.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoserRank {
    /// Pole order of the Euler matrix, clipped at zero.
    pub poincare_rank: usize,
    /// Rank of its leading matrix (rank of the residue when `p = 0`).
    pub leading_rank: usize,
    /// Number of equations in the system.
    pub dimension: NonZeroUsize,
}

impl MoserRank {
    /// Exact Moser measure `p + rank(A₀)/n`, zero at an ordinary point.
    pub fn measure(self) -> BigRational {
        BigRational::from_integer(self.poincare_rank.into())
            + BigRational::new(self.leading_rank.into(), self.dimension.get().into())
    }
}

/// A certified rational gauge `Y = T Z` and the resulting system `Z' = B Z`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MoserReduction {
    gauge: RationalFunctionMatrix,
    reduced: RationalFunctionMatrix,
    initial: MoserRank,
    final_rank: MoserRank,
    steps: usize,
}

impl MoserReduction {
    /// The nonsingular transformation `T(x)` in the original coordinate.
    pub fn gauge(&self) -> &RationalFunctionMatrix {
        &self.gauge
    }

    /// The reduced coefficient matrix `B(x)` in the original coordinate.
    pub fn reduced(&self) -> &RationalFunctionMatrix {
        &self.reduced
    }

    /// Poincaré rank before reduction.
    pub fn initial_rank(&self) -> usize {
        self.initial.poincare_rank
    }

    /// Minimal Poincaré rank at the selected point.
    pub fn poincare_rank(&self) -> usize {
        self.final_rank.poincare_rank
    }

    /// Leading matrix rank before reduction.
    pub fn initial_leading_rank(&self) -> usize {
        self.initial.leading_rank
    }

    /// Leading matrix rank after reduction.
    pub fn leading_rank(&self) -> usize {
        self.final_rank.leading_rank
    }

    /// Exact value of `p + r/n` before reduction.
    pub fn initial_measure(&self) -> BigRational {
        self.initial.measure()
    }

    /// Exact value of `p + r/n` for the resulting system.
    pub fn measure(&self) -> BigRational {
        self.final_rank.measure()
    }

    /// Number of nonidentity gauges composed, including column normalizations.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Replay `det(T) != 0` and `A T - T' = T B` using exact differentiation in `x`.
    ///
    /// # Errors
    /// Propagates cancellation and exact arithmetic or differentiation errors.
    pub fn verify(
        &self,
        matrix: &RationalFunctionMatrix,
        variable: &Symbol,
    ) -> Result<bool, ReductionError> {
        if matrix.shape() != self.gauge.shape() || self.gauge.determinant()?.is_zero() {
            return Ok(false);
        }
        let derivative = map_entries(&self.gauge, |entry| {
            let expression = differentiate(&entry.to_expr()?, variable)?;
            Ok(RationalFunction::from_expr_algebraic(&expression)?)
        })?;
        Ok(matrix.mul(&self.gauge)?.sub(&derivative)? == self.gauge.mul(&self.reduced)?)
    }
}

/// Invalid local data, failed arithmetic, or a failed differential certificate.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum ReductionError {
    /// The system must be nonempty and square.
    #[error("expected a nonempty square rational-function matrix")]
    InvalidDimensions,
    /// Only rational functions in the specified variable are supported.
    #[error("system entry is not rational over Q in the independent variable")]
    ForeignVariable,
    /// A finite point was supplied with a zero denominator.
    #[error("invalid rational point")]
    InvalidPoint,
    /// A transformation failed the exact gauge identity or was singular.
    #[error("invalid differential gauge")]
    VerificationFailed,
    /// The caller stopped reduction.
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    /// Exact rational-function arithmetic failed.
    #[error(transparent)]
    Arithmetic(#[from] RationalFunctionError),
    /// The matrix kernel rejected an operation.
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    /// The leading pencil exceeds addressable storage.
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
    /// Exact elimination of a leading pencil failed.
    #[error(transparent)]
    Elimination(#[from] FieldError<Infallible>),
    /// Exact differentiation of the final gauge failed.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

/// Compute Poincaré and leading ranks without making a gauge transformation.
///
/// # Errors
/// Rejects invalid points, empty or nonsquare matrices and entries outside `Q(x)`.
/// Propagates cancellation and exact arithmetic errors.
pub fn moser_rank(
    matrix: &RationalFunctionMatrix,
    variable: &Symbol,
    point: &ReductionPoint,
) -> Result<MoserRank, ReductionError> {
    let chart = Chart::new(variable, point)?;
    Profile::new(&chart.euler_system(matrix, variable)?)?.rank()
}

/// Minimize the Poincaré rank and, for positive rank, the leading matrix rank.
/// Stops at a regular singular or ordinary point, or at a regular Moser pencil.
///
/// # Errors
/// Rejects invalid local data, cancellation, arithmetic errors and failed gauges.
pub fn moser_reduce(
    matrix: &RationalFunctionMatrix,
    variable: &Symbol,
    point: &ReductionPoint,
) -> Result<MoserReduction, ReductionError> {
    reduce(matrix, variable, point, Reduction::Moser)
}

/// Perform Barkatou–Pflügel super-reduction, descending through every irregular
/// column level. Each normalized leading pencil at an integral level `0 <= k < p`
/// is regular on return, even when the ordinary Moser rank cannot decrease.
///
/// # Errors
/// Rejects invalid local data, cancellation, arithmetic errors and failed gauges.
pub fn super_reduce(
    matrix: &RationalFunctionMatrix,
    variable: &Symbol,
    point: &ReductionPoint,
) -> Result<MoserReduction, ReductionError> {
    reduce(matrix, variable, point, Reduction::Super)
}

enum Reduction {
    Moser,
    Super,
}

fn reduce(
    matrix: &RationalFunctionMatrix,
    variable: &Symbol,
    point: &ReductionPoint,
    mode: Reduction,
) -> Result<MoserReduction, ReductionError> {
    let chart = Chart::new(variable, point)?;
    let mut system = chart.euler_system(matrix, variable)?;
    let mut profile = Profile::new(&system)?;
    let initial = profile.rank()?;
    let mut gauge = RationalFunctionMatrix::identity(matrix.rows())?;
    let z = RationalFunction::variable(variable.clone());
    let mut steps = 0;
    let mut level = initial.poincare_rank.checked_sub(1);
    // At fixed k, normalization lowers sum_j max(h_j - k, 0). A shear
    // cannot increase it and forces a normalization if it stays constant.
    // A regular pencil finishes the level; all remaining levels are smaller.
    while let Some(k) = level {
        check_cancelled()?;
        let Some((step, theta_step)) = profile.balance(k, &z)? else {
            if matches!(mode, Reduction::Moser) {
                break;
            }
            level = profile.next_level(k);
            continue;
        };
        system = step.solve(&system.mul(&step)?.sub(&theta_step)?)?;
        gauge = gauge.mul(&step)?;
        steps += 1;
        profile = Profile::new(&system)?;
        level = profile.poincare_rank().checked_sub(1).map(|p| p.min(k));
    }
    let result = MoserReduction {
        gauge: chart.restore_gauge(&gauge)?,
        reduced: chart.restore_system(&system)?,
        initial,
        final_rank: profile.rank()?,
        steps,
    };
    if !result.verify(matrix, variable)? {
        return Err(ReductionError::VerificationFailed);
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
