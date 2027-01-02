//! Resource contracts shared by formal series and exact closure algorithms.

use num_rational::BigRational;
use symrs_algebra::series::SeriesError;
use symrs_algebra::{PolynomialConversionError, RationalFunctionMatrixError, UniPolynomial};
use thiserror::Error;

use crate::math::rational_function::{RationalFunction, RationalFunctionError};
use crate::{Polynomial, Symbol};

use super::super::ore::{DifferentialOreOperator, OreError};

/// Bounds for exact coefficient generation and closure operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HolonomicLimits {
    terms: usize,
    degree: usize,
    matrix_entries: usize,
    bits: u64,
}

impl Default for HolonomicLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl HolonomicLimits {
    /// Zero disables the corresponding resource.
    #[must_use]
    pub const fn new(
        terms: usize,
        degree: usize,
        matrix_entries: usize,
        coefficient_bits: u64,
    ) -> Self {
        Self {
            terms,
            degree,
            matrix_entries,
            bits: coefficient_bits,
        }
    }

    /// Remove policy limits; representability and allocation checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self::new(usize::MAX, usize::MAX, usize::MAX, u64::MAX)
    }

    #[must_use]
    pub const fn with_terms(mut self, value: usize) -> Self {
        self.terms = value;
        self
    }

    pub const fn terms(self) -> usize {
        self.terms
    }

    #[must_use]
    pub const fn with_degree(mut self, value: usize) -> Self {
        self.degree = value;
        self
    }

    pub const fn degree(self) -> usize {
        self.degree
    }

    #[must_use]
    pub const fn with_matrix_entries(mut self, value: usize) -> Self {
        self.matrix_entries = value;
        self
    }

    pub const fn matrix_entries(self) -> usize {
        self.matrix_entries
    }

    #[must_use]
    pub const fn with_coefficient_bits(mut self, value: u64) -> Self {
        self.bits = value;
        self
    }

    pub const fn coefficient_bits(self) -> u64 {
        self.bits
    }

    pub(super) fn intersect(self, other: Self) -> Self {
        Self {
            terms: self.terms.min(other.terms),
            degree: self.degree.min(other.degree),
            matrix_entries: self.matrix_entries.min(other.matrix_entries),
            bits: self.bits.min(other.bits),
        }
    }

    pub(super) fn check_terms(self, count: usize) -> Result<(), HolonomicError> {
        crate::check_cancelled()?;
        limit("series coefficients", count as u64, self.terms as u64)?;
        check_storage::<BigRational>(count)
    }

    pub(super) fn check_degree(self, degree: usize) -> Result<(), HolonomicError> {
        limit(
            "polynomial degree or order",
            degree as u64,
            self.degree as u64,
        )
    }

    pub(super) fn check_matrix(self, rows: usize, columns: usize) -> Result<(), HolonomicError> {
        limit(
            "matrix entries",
            rows.checked_mul(columns)
                .ok_or(HolonomicError::SizeOverflow)? as u64,
            self.matrix_entries as u64,
        )
    }

    pub(super) fn check_dense_system(self, dim: usize) -> Result<(), HolonomicError> {
        let columns = dim.checked_add(1).ok_or(HolonomicError::SizeOverflow)?;
        self.check_matrix(dim, columns)?;
        check_storage::<RationalFunction>(dim * columns)
    }

    pub(super) fn check_rational(self, value: &BigRational) -> Result<(), HolonomicError> {
        limit(
            "coefficient bits",
            value.numer().bits().max(value.denom().bits()),
            self.bits,
        )
    }

    /// Convert a sparse polynomial to recurrence coefficients under the degree,
    /// dense-storage and coefficient-size budgets.
    pub fn dense_polynomial(
        self,
        polynomial: &Polynomial,
        variable: &Symbol,
    ) -> Result<UniPolynomial, HolonomicError> {
        crate::check_cancelled()?;
        if polynomial.variables() == std::slice::from_ref(variable) {
            let degree = polynomial
                .terms()
                .map(|(e, _)| e[0] as usize)
                .max()
                .unwrap_or(0);
            check_storage::<BigRational>(degree.saturating_add(1))?;
        }
        let dense = UniPolynomial::from_polynomial(polynomial, variable, self.degree)?;
        self.check_polynomial(&dense)?;
        Ok(dense)
    }

    pub(super) fn univariate(
        self,
        value: &RationalFunction,
        variable: &Symbol,
    ) -> Result<(UniPolynomial, UniPolynomial), HolonomicError> {
        Ok((
            self.dense_polynomial(value.numerator(), variable)?,
            self.dense_polynomial(value.denominator(), variable)?,
        ))
    }

    pub(super) fn check_polynomial(self, polynomial: &UniPolynomial) -> Result<(), HolonomicError> {
        crate::check_cancelled()?;
        self.check_degree(polynomial.degree().unwrap_or(0))?;
        limit("coefficient bits", polynomial.coefficient_bits(), self.bits)
    }
}

/// Failure to construct or operate on a certified formal germ.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HolonomicError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("holonomic dimension or exponent exceeds its representation")]
    SizeOverflow,
    #[error("a nonzero annihilating operator is required")]
    ZeroOperator,
    #[error("expected at least {required} initial coefficients, got {actual}")]
    InsufficientInitialValues { required: usize, actual: usize },
    #[error("initial values violate the annihilator at coefficient {0}")]
    InconsistentInitialValues(usize),
    #[error("the chosen center is not a simple regular branch of the algebraic equation")]
    InvalidAlgebraicBranch,
    #[error("the embedding point is not ordinary for this operator")]
    NonOrdinaryPoint,
    #[error("the operands have different Taylor centers")]
    CenterMismatch,
    #[error("cannot certify a finite initial prefix within the series limit")]
    InitialPrefixLimit,
    #[error("{resource} needs {actual}, exceeding the limit {maximum}")]
    ResourceLimit {
        resource: &'static str,
        actual: u64,
        maximum: u64,
    },
    #[error("constructed annihilator failed an exact invariant")]
    InvalidAnnihilator,
    #[error("a diagonal requires at least two distinct variables containing all input symbols")]
    InvalidDiagonalVariables,
    #[error(transparent)]
    SparseSystem(#[from] symrs_algebra::SparseMatrixError),
    #[error(transparent)]
    Ore(OreError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error("cannot convert univariate polynomial: {0:?}")]
    PolynomialConversion(PolynomialConversionError),
    #[error(transparent)]
    LinearAlgebra(#[from] RationalFunctionMatrixError),
}

impl From<OreError> for HolonomicError {
    fn from(error: OreError) -> Self {
        match error {
            OreError::Cancelled(reason) => Self::Cancelled(reason),
            OreError::SizeOverflow => Self::SizeOverflow,
            other => Self::Ore(other),
        }
    }
}

impl From<PolynomialConversionError> for HolonomicError {
    fn from(error: PolynomialConversionError) -> Self {
        Self::PolynomialConversion(error)
    }
}

impl From<std::convert::Infallible> for HolonomicError {
    fn from(error: std::convert::Infallible) -> Self {
        match error {}
    }
}

impl<E: Into<HolonomicError>> From<SeriesError<E>> for HolonomicError {
    fn from(error: SeriesError<E>) -> Self {
        match error {
            SeriesError::Scalar(error) => error.into(),
            SeriesError::Cancelled(reason) => Self::Cancelled(reason),
            SeriesError::Overflow => Self::SizeOverflow,
            SeriesError::NonUnit | SeriesError::InvalidConstant | SeriesError::LogarithmicTerm => {
                Self::InvalidAlgebraicBranch
            }
        }
    }
}

/// A single Rust allocation must fit in `isize::MAX` bytes.
pub(super) fn check_storage<T>(count: usize) -> Result<(), HolonomicError> {
    limit(
        "dense workspace bytes",
        count.saturating_mul(size_of::<T>()) as u64,
        isize::MAX as u64,
    )
}

pub(super) fn integer(i: usize) -> BigRational {
    BigRational::from_integer(i.into())
}

pub(super) fn order(operator: &DifferentialOreOperator) -> Result<usize, HolonomicError> {
    let mut terms = operator.terms();
    let (_, mut highest, _) = terms.next().ok_or(HolonomicError::ZeroOperator)?;
    for (_, order, _) in terms {
        crate::check_cancelled()?;
        highest = highest.max(order);
    }
    Ok(highest)
}

pub(super) fn limit(
    resource: &'static str,
    actual: u64,
    maximum: u64,
) -> Result<(), HolonomicError> {
    if actual > maximum {
        return Err(HolonomicError::ResourceLimit {
            resource,
            actual,
            maximum,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_storage_tracks_allocation_layout_not_a_fixed_budget() {
        let max = isize::MAX as usize / size_of::<BigRational>();
        assert!(check_storage::<BigRational>(max).is_ok());
        assert!(check_storage::<BigRational>(max + 1).is_err());
    }

    #[test]
    fn ore_cancellation_preserves_the_holonomic_reason() {
        let token = crate::CancellationToken::new();
        token.cancel();
        crate::with_cancellation(&token, || {
            let op = DifferentialOreOperator::constant(integer(1)).map_err(HolonomicError::from);
            assert!(matches!(op, Err(HolonomicError::Cancelled(reason)) if reason.is_requested()));
        });
    }
}
