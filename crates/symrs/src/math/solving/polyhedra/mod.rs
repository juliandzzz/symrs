//! Exact rational polyhedra in halfspace and generator representations.
//!
//! The represented sets are closed real polyhedra, with exact rational input
//! and generator data. No geometric predicate uses floating point.

mod description;
mod ehrhart;
mod faces;
mod generators;
mod limits;
mod projection;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

use super::linear_program::LinearProgramError;
use limits::Work;

pub use ehrhart::EhrhartQuasiPolynomial;
pub use faces::{Face, FaceLattice};
pub use generators::{HPolyhedron, VPolyhedron};
pub use limits::{PolyhedronLimits, PolyhedronResource};

#[cfg(test)]
mod tests;

/// An inequality `normal · x <= bound` in rational coordinates.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Halfspace {
    normal: Vec<BigRational>,
    bound: BigRational,
}

impl Halfspace {
    /// Forms an inequality. Its dimension and coefficients are validated by the polyhedron.
    #[must_use]
    pub const fn new(normal: Vec<BigRational>, bound: BigRational) -> Self {
        Self { normal, bound }
    }

    /// The left-hand-side coefficients in ambient coordinate order.
    #[must_use]
    pub fn normal(&self) -> &[BigRational] {
        &self.normal
    }

    /// The right-hand side of the inequality.
    #[must_use]
    pub const fn bound(&self) -> &BigRational {
        &self.bound
    }

    fn contradiction(dimension: usize) -> Self {
        Self::new(
            vec![BigRational::zero(); dimension],
            BigRational::from_integer((-1).into()),
        )
    }
}

/// Invalid input or an exhausted exact computation budget.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum PolyhedronError {
    /// A coordinate vector or operand has a different ambient dimension.
    #[error("expected ambient dimension {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    /// A coordinate index is out of range or occurs twice in a projection.
    #[error("invalid or duplicate projection coordinate {0}")]
    InvalidCoordinate(usize),
    /// Recession directions cannot describe a nonempty polyhedron without a point.
    #[error("recession generators require at least one point")]
    MissingPoint,
    /// Raw rational inputs must have positive denominators.
    #[error("invalid rational denominator")]
    InvalidRational,
    /// The operation requires a bounded set.
    #[error("the polyhedron is unbounded")]
    Unbounded,
    /// Relative-interior reciprocity is defined here for positive dilations.
    #[error("relative-interior counting requires a positive dilation")]
    NonPositiveDilation,
    /// The specified finite limit was exhausted.
    #[error("polyhedron exceeded the {resource} resource limit ({limit})")]
    ResourceLimit {
        resource: PolyhedronResource,
        limit: u64,
    },
    /// Exact simplex failed or exceeded its configured budget.
    #[error(transparent)]
    LinearProgram(#[from] LinearProgramError),
    /// Exact rational matrix elimination failed.
    #[error(transparent)]
    LinearAlgebra(#[from] symrs_algebra::linear::matrix::RationalFunctionMatrixError),
}

fn validate_vector(
    values: &[BigRational],
    dimension: usize,
    work: &Work,
) -> Result<(), PolyhedronError> {
    check_dimension(dimension, values.len())?;
    for value in values {
        validate_rational(value, work)?;
    }
    Ok(())
}

fn check_dimension(expected: usize, actual: usize) -> Result<(), PolyhedronError> {
    if expected != actual {
        return Err(PolyhedronError::DimensionMismatch { expected, actual });
    }
    Ok(())
}

fn validate_rational(value: &BigRational, work: &Work) -> Result<(), PolyhedronError> {
    if !value.denom().is_positive() {
        return Err(PolyhedronError::InvalidRational);
    }
    work.check_value(value)
}
