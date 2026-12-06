//! Exact generating functions and enumeration of combinatorial structures.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

pub mod asymptotics;
pub mod cluster;
pub mod coxeter;
pub mod dgf;
pub mod egf;
mod partitions;
pub mod polya;
pub mod sequences;
pub mod species;
pub mod symmetric;

pub use dgf::{Dgf, MAX_DGF_ORDER};
pub use egf::{Egf, MAX_EGF_DEGREE};
pub use partitions::{
    CombinatoricsLimits, MAX_ENUMERATED_PARTITIONS, MAX_OGF_DEGREE, MAX_PARTITION_DEGREE,
    OrdinaryGeneratingFunction, enumerate_partitions, integer_partitions,
    integer_partitions_with_limits, partition_generating_function,
    partition_generating_function_with_limits, partition_number, partition_number_with_limits,
};

/// Resource and input errors from exact combinatorics operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum CombinatoricsError {
    /// A partition computation exceeded its configured or hard degree bound.
    #[error("partition degree {requested} exceeds limit {maximum}")]
    PartitionDegreeLimitExceeded { requested: usize, maximum: usize },
    /// An explicit enumeration would return too many partitions.
    #[error("enumeration has {requested} partitions, exceeding limit {maximum}")]
    EnumerationLimitExceeded { requested: BigUint, maximum: usize },
    /// A finite generating function has no coefficients.
    #[error("a generating function needs at least one coefficient")]
    EmptyCoefficientVector,
    /// An ordinary generating function exceeded the quadratic-work degree cap.
    #[error("ordinary generating function degree {requested} exceeds limit {maximum}")]
    OgfDegreeLimitExceeded { requested: usize, maximum: usize },
    /// A requested monomial degree is not represented by the truncated series.
    #[error("monomial degree {exponent} exceeds truncation degree {degree}")]
    MonomialBeyondPrecision { exponent: usize, degree: usize },
    /// Series arithmetic requires equal truncation orders to avoid implicit zero extension.
    #[error("series truncation orders differ: {left} and {right}")]
    PrecisionMismatch { left: usize, right: usize },
    /// A formal-series inverse requires a nonzero constant coefficient.
    #[error("ordinary generating function is not invertible: constant coefficient is zero")]
    NonInvertibleConstantTerm,
    /// A classical sequence or polynomial exceeded the supported index.
    #[error("classical sequence index {requested} exceeds limit {maximum}")]
    SequenceIndexLimitExceeded { requested: usize, maximum: usize },
    /// An exponential generating function exceeded the supported truncation degree.
    #[error("exponential generating function degree {requested} exceeds limit {maximum}")]
    EgfDegreeLimitExceeded { requested: usize, maximum: usize },
    /// A Dirichlet generating function exceeded the supported truncation order.
    #[error("Dirichlet generating function order {requested} exceeds limit {maximum}")]
    DgfOrderLimitExceeded { requested: usize, maximum: usize },
    /// Formal composition, exponentiation, or reversion requires zero constant term.
    #[error("the exponential generating function must have zero constant term")]
    NonzeroEgfConstantTerm,
    /// A rational formal logarithm requires the input constant term to be one.
    #[error("the exponential generating function logarithm requires unit constant term")]
    EgfLogNonUnitConstantTerm,
    /// Formal reversion requires a known, nonzero linear term.
    #[error("the exponential generating function reversion requires a known nonzero linear term")]
    NonInvertibleEgfLinearTerm,
    /// Dirichlet convolution inversion requires the coefficient at index one to be nonzero.
    #[error(
        "the Dirichlet generating function inverse requires a nonzero coefficient at index one"
    )]
    NonInvertibleDgfLeadingCoefficient,
    /// A coefficient supplied as a raw rational had denominator zero.
    #[error("coefficient at index {index} has zero denominator")]
    ZeroDenominatorCoefficient { index: usize },
}

fn canonicalize_coefficients(
    coefficients: Vec<BigRational>,
    first_index: usize,
) -> Result<Vec<BigRational>, CombinatoricsError> {
    coefficients
        .into_iter()
        .enumerate()
        .map(|(offset, coefficient)| {
            let (numerator, denominator) = coefficient.into_raw();
            if denominator.is_zero() {
                return Err(CombinatoricsError::ZeroDenominatorCoefficient {
                    index: first_index + offset,
                });
            }
            Ok(BigRational::new(numerator, denominator))
        })
        .collect()
}

fn binomial_row(n: usize) -> impl Iterator<Item = BigInt> {
    std::iter::once(BigInt::one()).chain((1..=n).scan(BigInt::one(), move |choose, k| {
        *choose *= n + 1 - k;
        *choose /= k;
        Some(choose.clone())
    }))
}
