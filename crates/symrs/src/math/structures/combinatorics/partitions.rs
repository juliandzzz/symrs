//! Exact integer partitions and finite rational ordinary generating functions.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::{CanonicalField, CanonicalRing};
use symrs_algebra::series::TruncatedPowerSeries;

use super::{CombinatoricsError, coefficient_buffer, series_error, zero_coefficients};

/// Largest degree representable in a dense vector of rational coefficients.
pub const MAX_OGF_DEGREE: usize = super::MAX_COEFFICIENTS - 1;

/// Caller-selected limits for partition counting and explicit enumeration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CombinatoricsLimits {
    /// Largest n accepted by partition counting and partition generation.
    pub max_partition_degree: usize,
    /// Largest number of partition vectors returned by an enumeration.
    pub max_enumerated_partitions: usize,
}

impl Default for CombinatoricsLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl CombinatoricsLimits {
    /// Removes configured work limits; representation and allocation failures still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_partition_degree: usize::MAX,
            max_enumerated_partitions: usize::MAX,
        }
    }

    /// Sets the maximum allowed partition degree.
    #[must_use]
    pub const fn with_max_partition_degree(mut self, value: usize) -> Self {
        self.max_partition_degree = value;
        self
    }

    /// Sets the maximum number of enumerated partitions.
    #[must_use]
    pub const fn with_max_enumerated_partitions(mut self, value: usize) -> Self {
        self.max_enumerated_partitions = value;
        self
    }
}

/// Lists all unrestricted partitions of `n` in nonincreasing lexicographic order.
pub fn enumerate_partitions(n: usize) -> Result<Vec<Vec<usize>>, CombinatoricsError> {
    integer_partitions(n)
}

/// Returns the exact number p(n) of unrestricted integer partitions of n.
///
/// Uses Euler's generalized-pentagonal recurrence with arbitrary-precision
/// integer coefficients. The argument is a usize, so negative integers are
/// outside this API's domain.
pub fn partition_number(n: usize) -> Result<BigUint, CombinatoricsError> {
    partition_number_with_limits(n, &CombinatoricsLimits::default())
}

/// Returns p(n) subject to the caller-selected partition-degree bound.
pub fn partition_number_with_limits(
    n: usize,
    limits: &CombinatoricsLimits,
) -> Result<BigUint, CombinatoricsError> {
    check_partition_degree(n, limits)?;
    Ok(partition_numbers_up_to(n)?[n].clone())
}

/// Lists all unrestricted partitions of n in nonincreasing lexicographic order.
///
/// Each returned vector is a sequence of positive parts summing to n; zero
/// has the single representation [].
pub fn integer_partitions(n: usize) -> Result<Vec<Vec<usize>>, CombinatoricsError> {
    integer_partitions_with_limits(n, &CombinatoricsLimits::default())
}

/// Lists unrestricted partitions subject to degree and output-count limits.
///
/// The exact partition count is checked before enumeration, so an over-limit
/// request does not partially allocate or return a prefix of the result.
pub fn integer_partitions_with_limits(
    n: usize,
    limits: &CombinatoricsLimits,
) -> Result<Vec<Vec<usize>>, CombinatoricsError> {
    let count = partition_number_with_limits(n, limits)?;
    let maximum = limits.max_enumerated_partitions;
    let Some(size) = usize::try_from(&count).ok().filter(|&size| size <= maximum) else {
        return Err(CombinatoricsError::EnumerationLimitExceeded {
            requested: count,
            maximum,
        });
    };

    if size > (1 << 30) / size_of::<Vec<usize>>() {
        return Err(CombinatoricsError::PartitionCapacity { degree: n });
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(size)
        .map_err(|_| CombinatoricsError::PartitionCapacity { degree: n })?;
    for shape in partition_shapes(n) {
        crate::check_cancelled()?;
        result.push(shape);
    }
    Ok(result)
}

fn check_partition_degree(
    n: usize,
    limits: &CombinatoricsLimits,
) -> Result<(), CombinatoricsError> {
    let maximum = limits.max_partition_degree;
    if n > maximum {
        return Err(CombinatoricsError::PartitionDegreeLimitExceeded {
            requested: n,
            maximum,
        });
    }
    Ok(())
}

fn partition_numbers_up_to(maximum: usize) -> Result<Vec<BigUint>, CombinatoricsError> {
    crate::check_cancelled()?;
    let capacity_error = || CombinatoricsError::PartitionCapacity { degree: maximum };
    let size = maximum
        .checked_add(1)
        .filter(|&n| n <= (1 << 30) / size_of::<BigUint>())
        .ok_or_else(capacity_error)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(size)
        .map_err(|_| capacity_error())?;
    values.push(BigUint::one());
    for n in 1..=maximum {
        crate::check_cancelled()?;
        let mut total = BigInt::zero();
        let mut k = 1usize;
        // Consecutive lower pentagonal numbers differ by 3k+1. The table
        // reservation bounds n well below usize::MAX, including the final step.
        let mut lower_pentagonal = 1;
        while lower_pentagonal <= n {
            let sign_is_positive = k % 2 == 1;
            let lower_term = BigInt::from(values[n - lower_pentagonal].clone());
            if sign_is_positive {
                total += lower_term;
            } else {
                total -= lower_term;
            }

            let upper_pentagonal = lower_pentagonal + k;
            if upper_pentagonal <= n {
                let upper_term = BigInt::from(values[n - upper_pentagonal].clone());
                if sign_is_positive {
                    total += upper_term;
                } else {
                    total -= upper_term;
                }
            }
            lower_pentagonal += 3 * k + 1;
            k += 1;
        }
        // Euler's recurrence is nonnegative for every n; BigInt keeps the
        // alternating intermediate sum exact before converting its result.
        values.push(
            total
                .to_biguint()
                .expect("Euler's partition recurrence yields a nonnegative count"),
        );
    }
    Ok(values)
}

/// Streams unrestricted partitions in descending lexicographic order, including
/// one empty partition for zero. Callers control interruption between shapes.
pub fn partition_shapes(n: usize) -> impl Iterator<Item = Vec<usize>> {
    let first = if n == 0 { Vec::new() } else { vec![n] };
    std::iter::successors(Some(first), |shape| {
        let pivot = shape.iter().rposition(|&part| part > 1)?;
        let largest = shape[pivot] - 1;
        // Redistribute the pivot and trailing ones into the greatest smaller suffix.
        let mut remaining = shape[pivot] + (shape.len() - pivot - 1);
        let mut next = Vec::with_capacity(pivot + remaining.div_ceil(largest));
        next.extend_from_slice(&shape[..pivot]);
        while remaining != 0 {
            let part = remaining.min(largest);
            next.push(part);
            remaining -= part;
        }
        Some(next)
    })
}

/// A finite exact rational ordinary generating function modulo x^(d+1).
///
/// The coefficient vector represents every degree from zero through its
/// truncation order d, including omitted/zero coefficients. Operations are
/// exact over BigRational; arithmetic does not infer terms above the stored
/// order. [`MAX_OGF_DEGREE`] reflects the addressable coefficient storage.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OrdinaryGeneratingFunction {
    series: TruncatedPowerSeries<BigRational>,
}

impl OrdinaryGeneratingFunction {
    /// Builds a truncated series from coefficients indexed by degree.
    pub fn from_coefficients(coefficients: Vec<BigRational>) -> Result<Self, CombinatoricsError> {
        if coefficients.is_empty() {
            return Err(CombinatoricsError::EmptyCoefficientVector);
        }
        Ok(Self {
            series: TruncatedPowerSeries::new(coefficients),
        })
    }

    /// Creates the zero series through degree.
    pub fn zero(degree: usize) -> Result<Self, CombinatoricsError> {
        check_ogf_degree(degree)?;
        Self::from_coefficients(zero_coefficients(degree + 1)?)
    }

    /// Creates the multiplicative identity through degree.
    pub fn one(degree: usize) -> Result<Self, CombinatoricsError> {
        Self::monomial(degree, 0, BigRational::one())
    }

    /// Creates coefficient * x^exponent at the requested truncation order.
    pub fn monomial(
        degree: usize,
        exponent: usize,
        coefficient: BigRational,
    ) -> Result<Self, CombinatoricsError> {
        check_ogf_degree(degree)?;
        if exponent > degree {
            return Err(CombinatoricsError::MonomialBeyondPrecision { exponent, degree });
        }
        let mut coefficients = zero_coefficients(degree + 1)?;
        coefficients[exponent] = coefficient;
        Self::from_coefficients(coefficients)
    }

    /// Coefficients from degree zero through the truncation order.
    pub fn coefficients(&self) -> &[BigRational] {
        self.series.coefficients()
    }

    /// Coefficient at degree, or None above the stored truncation order.
    pub fn coefficient(&self, degree: usize) -> Option<&BigRational> {
        self.coefficients().get(degree)
    }

    /// Highest represented degree (the truncation order, not polynomial degree).
    pub fn order(&self) -> usize {
        self.series.precision() - 1
    }

    /// Adds two series with identical truncation order.
    pub fn add(&self, other: &Self) -> Result<Self, CombinatoricsError> {
        self.check_same_order(other)?;
        let series = self
            .series
            .add(&other.series, &CanonicalRing)
            .map_err(series_error(self.series.precision()))?;
        Ok(Self { series })
    }

    /// Multiplies by truncated coefficient convolution through the shared order.
    pub fn multiply(&self, other: &Self) -> Result<Self, CombinatoricsError> {
        self.check_same_order(other)?;
        let series = self
            .series
            .mul(&other.series, &CanonicalRing)
            .map_err(series_error(self.series.precision()))?;
        Ok(Self { series })
    }

    /// Scales every coefficient by an exact rational.
    pub fn scale(&self, scalar: &BigRational) -> Self {
        Self {
            series: self.series.scale_infallible(scalar, &CanonicalRing),
        }
    }

    /// Returns the unique formal inverse modulo x^(order + 1) when the
    /// constant coefficient is nonzero.
    pub fn inverse(&self) -> Result<Self, CombinatoricsError> {
        if self.coefficients()[0].is_zero() {
            return Err(CombinatoricsError::NonInvertibleConstantTerm);
        }
        let series = self
            .series
            .inv(&CanonicalField::new())
            .map_err(series_error(self.series.precision()))?;
        Ok(Self { series })
    }

    fn check_same_order(&self, other: &Self) -> Result<(), CombinatoricsError> {
        let left = self.order();
        let right = other.order();
        if left != right {
            return Err(CombinatoricsError::PrecisionMismatch { left, right });
        }
        Ok(())
    }
}

fn check_ogf_degree(degree: usize) -> Result<(), CombinatoricsError> {
    if degree > MAX_OGF_DEGREE {
        return Err(CombinatoricsError::OgfDegreeLimitExceeded {
            requested: degree,
            maximum: MAX_OGF_DEGREE,
        });
    }
    Ok(())
}

/// Returns the partition ordinary generating function through degree:
/// sum(p(n) * x^n, n=0..=degree).
pub fn partition_generating_function(
    degree: usize,
) -> Result<OrdinaryGeneratingFunction, CombinatoricsError> {
    partition_generating_function_with_limits(degree, &CombinatoricsLimits::default())
}

/// Returns the partition generating function subject to both OGF and
/// partition-degree resource bounds.
pub fn partition_generating_function_with_limits(
    degree: usize,
    limits: &CombinatoricsLimits,
) -> Result<OrdinaryGeneratingFunction, CombinatoricsError> {
    check_ogf_degree(degree)?;
    check_partition_degree(degree, limits)?;
    let values = partition_numbers_up_to(degree)?;
    let mut coefficients = coefficient_buffer(values.len())?;
    for value in values {
        crate::check_cancelled()?;
        coefficients.push(BigRational::from_integer(BigInt::from(value)));
    }
    OrdinaryGeneratingFunction::from_coefficients(coefficients)
}

#[cfg(test)]
mod tests {
    use num_bigint::{BigInt, BigUint};
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::{
        CombinatoricsError, CombinatoricsLimits, MAX_OGF_DEGREE, OrdinaryGeneratingFunction,
        integer_partitions, integer_partitions_with_limits, partition_generating_function,
        partition_number, partition_number_with_limits,
    };

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    #[test]
    fn partition_counts_cover_recurrence_values_and_boundaries() {
        let expected = [1u32, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42];
        for (n, value) in expected.into_iter().enumerate() {
            assert_eq!(partition_number(n).unwrap(), BigUint::from(value));
        }
        assert_eq!(partition_number(50).unwrap(), BigUint::from(204_226u32));
        assert_eq!(partition_number(25).unwrap(), BigUint::from(1_958u32));
        assert_eq!(
            partition_number(100).unwrap(),
            BigUint::from(190_569_292u32)
        );
        assert_eq!(
            partition_number(200).unwrap(),
            BigUint::from(3_972_999_029_388u64)
        );
    }

    #[test]
    fn dense_ordinary_series_accept_orders_above_1024() {
        let series = partition_generating_function(1_025).unwrap();
        assert_eq!(series.order(), 1_025);
        let unit = OrdinaryGeneratingFunction::one(series.order()).unwrap();
        assert_eq!(unit.multiply(&series).unwrap(), series);
    }

    #[test]
    fn partition_budgets_are_not_clamped_to_old_defaults() {
        // Coefficient of x^10001 in the product of geometric series.
        assert_eq!(
            partition_number(10_001).unwrap().to_string(),
            "36630435083889749861175902086410352861101217561238055248548846790342097284990173208162356018376089602297563"
        );
        let limits = CombinatoricsLimits::default().with_max_enumerated_partitions(105_558);
        let shapes = integer_partitions_with_limits(46, &limits).unwrap();
        assert_eq!(shapes.len(), 105_558);
        assert!(shapes.windows(2).all(|pair| pair[0] > pair[1]));
        assert_eq!(shapes.last().unwrap().as_slice(), &[1; 46]);
    }

    #[test]
    fn unbounded_partitions_reject_unrepresentable_storage() {
        assert_eq!(
            CombinatoricsLimits::default(),
            CombinatoricsLimits::unbounded()
        );
        const LIMITS: CombinatoricsLimits = CombinatoricsLimits::unbounded();
        for degree in [usize::MAX, usize::MAX - 1, (1 << 30) / size_of::<BigUint>()] {
            assert_eq!(
                partition_number_with_limits(degree, &LIMITS),
                Err(CombinatoricsError::PartitionCapacity { degree })
            );
        }
        assert!(matches!(
            integer_partitions_with_limits(500, &LIMITS),
            Err(CombinatoricsError::EnumerationLimitExceeded {
                maximum: usize::MAX,
                ..
            })
        ));
    }

    #[test]
    fn partition_enumeration_is_complete_canonical_and_bounded() {
        let partitions = integer_partitions(4).unwrap();
        assert_eq!(
            partitions,
            vec![
                vec![4],
                vec![3, 1],
                vec![2, 2],
                vec![2, 1, 1],
                vec![1, 1, 1, 1]
            ]
        );
        assert_eq!(integer_partitions(0).unwrap(), vec![vec![]]);
        for n in 0..=12 {
            let values = integer_partitions(n).unwrap();
            assert_eq!(BigUint::from(values.len()), partition_number(n).unwrap());
            assert!(values.iter().all(|parts| {
                parts.iter().sum::<usize>() == n
                    && parts.iter().zip(parts.iter().skip(1)).all(|(a, b)| a >= b)
                    && parts.iter().all(|part| *part > 0)
            }));
        }

        let error = integer_partitions_with_limits(
            10,
            &CombinatoricsLimits {
                max_partition_degree: 10,
                max_enumerated_partitions: 20,
            },
        )
        .unwrap_err();
        assert_eq!(
            error,
            CombinatoricsError::EnumerationLimitExceeded {
                requested: BigUint::from(42u32),
                maximum: 20
            }
        );
    }

    #[test]
    fn partition_generating_function_matches_product_identity() {
        let order = 12;
        let partitions = partition_generating_function(order).unwrap();
        let expected = [1u32, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42, 56, 77];
        for (degree, value) in expected.into_iter().enumerate() {
            assert_eq!(
                partitions.coefficient(degree),
                Some(&BigRational::from_integer(BigInt::from(value)))
            );
        }

        // Euler's product identity: P(x) * product_{k>=1}(1 - x^k) = 1
        // modulo x^(order + 1). Only factors through order can affect these
        // coefficients, so this independently checks the partition recurrence.
        let mut product = OrdinaryGeneratingFunction::one(order).unwrap();
        for k in 1..=order {
            let mut factor = vec![BigRational::zero(); order + 1];
            factor[0] = BigRational::one();
            factor[k] = -BigRational::one();
            product = product
                .multiply(&OrdinaryGeneratingFunction::from_coefficients(factor).unwrap())
                .unwrap();
        }
        assert_eq!(
            partitions.multiply(&product).unwrap(),
            OrdinaryGeneratingFunction::one(order).unwrap()
        );
    }

    #[test]
    fn rational_ogf_arithmetic_is_exact_and_truncated() {
        let order = 4;
        let geometric_denominator = OrdinaryGeneratingFunction::from_coefficients(vec![
            BigRational::one(),
            -BigRational::one(),
            BigRational::zero(),
            BigRational::zero(),
            BigRational::zero(),
        ])
        .unwrap();
        let geometric_series = geometric_denominator.inverse().unwrap();
        assert!(
            geometric_series
                .coefficients()
                .iter()
                .all(|coefficient| coefficient.is_one())
        );
        assert_eq!(
            geometric_denominator.multiply(&geometric_series).unwrap(),
            OrdinaryGeneratingFunction::one(order).unwrap()
        );

        let half = OrdinaryGeneratingFunction::monomial(order, 2, rational(1, 2)).unwrap();
        let quarter = half.scale(&rational(1, 2));
        assert_eq!(quarter.coefficient(2), Some(&rational(1, 4)));
        assert_eq!(quarter.coefficient(5), None);

        let inverse = OrdinaryGeneratingFunction::from_coefficients(vec![
            rational(2, 1),
            BigRational::one(),
            BigRational::zero(),
            BigRational::zero(),
            BigRational::zero(),
        ])
        .unwrap()
        .inverse()
        .unwrap();
        assert_eq!(inverse.coefficient(0), Some(&rational(1, 2)));
        assert_eq!(inverse.coefficient(1), Some(&rational(-1, 4)));
        assert_eq!(inverse.coefficient(2), Some(&rational(1, 8)));
        assert_eq!(inverse.coefficient(3), Some(&rational(-1, 16)));
    }

    #[test]
    fn limits_and_invalid_series_operations_are_typed() {
        assert!(matches!(
            partition_number_with_limits(
                6,
                &CombinatoricsLimits {
                    max_partition_degree: 5,
                    max_enumerated_partitions: 100,
                }
            ),
            Err(CombinatoricsError::PartitionDegreeLimitExceeded {
                requested: 6,
                maximum: 5
            })
        ));
        assert!(matches!(
            OrdinaryGeneratingFunction::from_coefficients(vec![]),
            Err(CombinatoricsError::EmptyCoefficientVector)
        ));
        assert!(matches!(
            OrdinaryGeneratingFunction::zero(MAX_OGF_DEGREE + 1),
            Err(CombinatoricsError::OgfDegreeLimitExceeded { .. })
        ));
        assert!(matches!(
            OrdinaryGeneratingFunction::monomial(2, 3, BigRational::one()),
            Err(CombinatoricsError::MonomialBeyondPrecision {
                exponent: 3,
                degree: 2
            })
        ));
        assert!(matches!(
            OrdinaryGeneratingFunction::zero(2).unwrap().inverse(),
            Err(CombinatoricsError::NonInvertibleConstantTerm)
        ));
        assert!(matches!(
            OrdinaryGeneratingFunction::zero(1)
                .unwrap()
                .add(&OrdinaryGeneratingFunction::zero(2).unwrap()),
            Err(CombinatoricsError::PrecisionMismatch { left: 1, right: 2 })
        ));
    }
}
