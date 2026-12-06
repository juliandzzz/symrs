//! Resource contracts shared by formal series and exact closure algorithms.

use num_rational::BigRational;
use symrs_algebra::{PolynomialConversionError, RationalFunctionMatrixError, UniPolynomial};
use thiserror::Error;

use crate::Symbol;
use crate::math::rational_function::{RationalFunction, RationalFunctionError};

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
        Self {
            terms: 512,
            degree: 64,
            matrix_entries: 1024,
            bits: 4096,
        }
    }
}

impl HolonomicLimits {
    /// Limits are capped at the implementation ceilings; zero disables that resource.
    pub fn new(terms: usize, degree: usize, matrix_entries: usize, coefficient_bits: u64) -> Self {
        Self {
            terms: terms.min(4096),
            degree: degree.min(128),
            matrix_entries: matrix_entries.min(16384),
            bits: coefficient_bits.min(16384),
        }
    }

    pub(super) fn intersect(self, other: Self) -> Self {
        Self {
            terms: self.terms.min(other.terms),
            degree: self.degree.min(other.degree),
            matrix_entries: self.matrix_entries.min(other.matrix_entries),
            bits: self.bits.min(other.bits),
        }
    }

    pub(super) fn coefficient_limit(self) -> usize {
        self.terms
    }

    pub(super) fn check_terms(self, count: usize) -> Result<(), HolonomicError> {
        limit("series coefficients", count as u64, self.terms as u64)
    }

    pub(super) fn check_degree(self, degree: usize) -> Result<(), HolonomicError> {
        limit(
            "polynomial degree or order",
            degree as u64,
            self.degree as u64,
        )
    }

    pub(super) fn degree_limit(self) -> usize {
        self.degree
    }

    pub(super) fn check_matrix(self, rows: usize, columns: usize) -> Result<(), HolonomicError> {
        limit(
            "matrix entries",
            rows.saturating_mul(columns) as u64,
            self.matrix_entries as u64,
        )
    }

    pub(super) fn check_rational(self, value: &BigRational) -> Result<(), HolonomicError> {
        limit(
            "coefficient bits",
            value.numer().bits().max(value.denom().bits()),
            self.bits,
        )
    }

    pub(super) fn univariate(
        self,
        value: &RationalFunction,
        variable: &Symbol,
    ) -> Result<(UniPolynomial, UniPolynomial), HolonomicError> {
        let [numerator, denominator] = [value.numerator(), value.denominator()].map(|p| {
            let p = UniPolynomial::from_polynomial(p, variable, self.degree)?;
            self.check_polynomial(&p)?;
            Ok::<_, HolonomicError>(p)
        });
        Ok((numerator?, denominator?))
    }

    pub(super) fn check_polynomial(self, polynomial: &UniPolynomial) -> Result<(), HolonomicError> {
        self.check_degree(polynomial.degree().unwrap_or(0))?;
        limit("coefficient bits", polynomial.coefficient_bits(), self.bits)
    }
}

/// Failure to construct or operate on a certified formal germ.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HolonomicError {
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
    #[error(transparent)]
    Ore(#[from] OreError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error("cannot convert univariate polynomial: {0:?}")]
    PolynomialConversion(PolynomialConversionError),
    #[error(transparent)]
    LinearAlgebra(#[from] RationalFunctionMatrixError),
}

impl From<PolynomialConversionError> for HolonomicError {
    fn from(error: PolynomialConversionError) -> Self {
        Self::PolynomialConversion(error)
    }
}

pub(super) fn integer(i: usize) -> BigRational {
    BigRational::from_integer(i.into())
}

pub(super) fn order(operator: &DifferentialOreOperator) -> Result<usize, HolonomicError> {
    operator
        .terms()
        .map(|(_, j, _)| j)
        .max()
        .ok_or(HolonomicError::ZeroOperator)
}

fn limit(resource: &'static str, actual: u64, maximum: u64) -> Result<(), HolonomicError> {
    if actual > maximum {
        return Err(HolonomicError::ResourceLimit {
            resource,
            actual,
            maximum,
        });
    }
    Ok(())
}
