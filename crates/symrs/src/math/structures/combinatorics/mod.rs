//! Exact generating functions and enumeration of combinatorial structures.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::convert::Infallible;
use symrs_algebra::series::SeriesError;
use thiserror::Error;

pub mod asymptotics;
pub mod canonical;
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
    CombinatoricsLimits, MAX_OGF_DEGREE, OrdinaryGeneratingFunction, enumerate_partitions,
    integer_partitions, integer_partitions_with_limits, partition_generating_function,
    partition_generating_function_with_limits, partition_number, partition_number_with_limits,
    partition_shapes,
};

/// Resource and input errors from exact combinatorics operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum CombinatoricsError {
    /// The active cancellation scope interrupted the computation.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// A partition computation exceeded its configured degree bound.
    #[error("partition degree {requested} exceeds limit {maximum}")]
    PartitionDegreeLimitExceeded { requested: usize, maximum: usize },
    /// The partition table or enumerated output cannot be allocated.
    #[error("cannot reserve partition storage for degree {degree}")]
    PartitionCapacity { degree: usize },
    /// An explicit enumeration would return too many partitions.
    #[error("enumeration has {requested} partitions, exceeding limit {maximum}")]
    EnumerationLimitExceeded { requested: BigUint, maximum: usize },
    /// A finite generating function has no coefficients.
    #[error("a generating function needs at least one coefficient")]
    EmptyCoefficientVector,
    /// The requested coefficient buffer cannot be allocated.
    #[error("cannot reserve storage for {length} coefficients")]
    CoefficientCapacity { length: usize },
    /// An ordinary generating function exceeded the addressable degree.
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

// Inputs are normalized and domain-checked at the OGF/EGF boundary.
fn series_error(length: usize) -> impl FnOnce(SeriesError<Infallible>) -> CombinatoricsError {
    move |error| match error {
        SeriesError::Cancelled(reason) => CombinatoricsError::Cancelled(reason),
        SeriesError::Overflow => CombinatoricsError::CoefficientCapacity { length },
        SeriesError::Scalar(impossible) => match impossible {},
        SeriesError::NonUnit | SeriesError::InvalidConstant | SeriesError::LogarithmicTerm => {
            unreachable!("validated ordinary Taylor arithmetic over Q")
        }
    }
}

// Bound dense coefficient tables to one GiB even on overcommitting allocators.
// Degrees are zero-based; Dirichlet series use one-based indices.
const MAX_COEFFICIENTS: usize = (1 << 30) / size_of::<BigRational>();

fn coefficient_buffer<T>(length: usize) -> Result<Vec<T>, CombinatoricsError> {
    crate::check_cancelled()?;
    if length.saturating_mul(size_of::<T>()) > 1 << 30 {
        return Err(CombinatoricsError::CoefficientCapacity { length });
    }
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(length)
        .map_err(|_| CombinatoricsError::CoefficientCapacity { length })?;
    Ok(buffer)
}

fn zero_coefficients<T: Zero>(length: usize) -> Result<Vec<T>, CombinatoricsError> {
    let mut coefficients = coefficient_buffer(length)?;
    for _ in 0..length {
        crate::check_cancelled()?;
        coefficients.push(T::zero());
    }
    Ok(coefficients)
}

fn canonicalize_coefficients(
    coefficients: Vec<BigRational>,
    first_index: usize,
) -> Result<Vec<BigRational>, CombinatoricsError> {
    if coefficients.is_empty() {
        return Err(CombinatoricsError::EmptyCoefficientVector);
    }
    coefficients
        .into_iter()
        .enumerate()
        .map(|(offset, coefficient)| {
            crate::check_cancelled()?;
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
        *choose *= n - (k - 1);
        *choose /= k;
        Some(choose.clone())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::permutation_group::Permutation;
    use crate::{CancellationToken, Cancelled, with_cancellation};
    use cluster::{Associahedron, ClusterError, ClusterLimits};
    use coxeter::{CoxeterError, CoxeterGroup, CoxeterLimits, CoxeterType};
    use polya::{CycleIndex, PolyaError, PolyaLimits};

    #[test]
    fn storage_rejects_unaddressable_buffers_before_initialization() {
        let length = MAX_COEFFICIENTS + 1;
        assert_eq!(
            zero_coefficients::<BigRational>(length),
            Err(CombinatoricsError::CoefficientCapacity { length })
        );
    }

    #[test]
    fn unbounded_enumerations_still_honor_cancellation() {
        const CLUSTER: ClusterLimits = ClusterLimits::unbounded();
        const COXETER: CoxeterLimits = CoxeterLimits::unbounded();
        let group = CoxeterGroup::of_type(CoxeterType::A(2))
            .unwrap()
            .with_limits(COXETER);
        let index =
            CycleIndex::from_permutation(&Permutation::identity(2), PolyaLimits::unbounded())
                .unwrap();
        let token = CancellationToken::new();
        token.cancel();
        with_cancellation(&token, || {
            let reason = Cancelled::requested();
            assert_eq!(
                partition_number_with_limits(100, &CombinatoricsLimits::unbounded()),
                Err(CombinatoricsError::Cancelled(reason))
            );
            assert_eq!(
                index.inventory(&[], PolyaLimits::unbounded()),
                Err(PolyaError::Cancelled(reason))
            );
            assert_eq!(
                Associahedron::type_a(3, CLUSTER).unwrap_err(),
                ClusterError::Cancelled(reason)
            );
            assert_eq!(group.elements(), Err(CoxeterError::Cancelled(reason)));
        });
        assert_eq!(group.elements().unwrap().len(), 6);
        assert_eq!(
            Associahedron::type_a(3, CLUSTER)
                .unwrap()
                .triangulations()
                .len(),
            14
        );
    }
}
