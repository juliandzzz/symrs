//! Exact integer partitions and finite rational ordinary generating functions.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

/// Largest argument accepted by the exact partition-count recurrence.
pub const MAX_PARTITION_DEGREE: usize = 10_000;
/// Largest number of explicit partitions returned by one enumeration.
pub const MAX_ENUMERATED_PARTITIONS: usize = 100_000;
/// Largest truncation order for quadratic-time ordinary-series operations.
pub const MAX_OGF_DEGREE: usize = 1_024;

/// Caller-selected limits for partition counting and explicit enumeration.
///
/// The public constants above remain hard ceilings even if a caller configures
/// larger values. Lower values are useful for predictable application budgets.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CombinatoricsLimits {
    /// Largest n accepted by partition counting and partition generation.
    pub max_partition_degree: usize,
    /// Largest number of partition vectors returned by an enumeration.
    pub max_enumerated_partitions: usize,
}

impl Default for CombinatoricsLimits {
    fn default() -> Self {
        Self {
            max_partition_degree: MAX_PARTITION_DEGREE,
            max_enumerated_partitions: MAX_ENUMERATED_PARTITIONS,
        }
    }
}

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
    /// A finite ordinary generating function has no coefficients.
    #[error("an ordinary generating function needs at least its constant coefficient")]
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
}

/// Returns the exact number p(n) of unrestricted integer partitions of n.
///
/// Uses Euler's generalized-pentagonal recurrence with arbitrary-precision
/// integer coefficients. The argument is a usize, so negative integers are
/// outside this API's domain.
pub fn partition_number(n: usize) -> Result<BigUint, CombinatoricsError> {
    partition_number_with_limits(n, &CombinatoricsLimits::default())
}

/// Returns p(n) subject to caller-selected and hard partition-degree bounds.
pub fn partition_number_with_limits(
    n: usize,
    limits: &CombinatoricsLimits,
) -> Result<BigUint, CombinatoricsError> {
    check_partition_degree(n, limits)?;
    Ok(partition_numbers_up_to(n)[n].clone())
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
    check_partition_degree(n, limits)?;
    let count = partition_numbers_up_to(n)[n].clone();
    let maximum = limits
        .max_enumerated_partitions
        .min(MAX_ENUMERATED_PARTITIONS);
    if count > BigUint::from(maximum) {
        return Err(CombinatoricsError::EnumerationLimitExceeded {
            requested: count,
            maximum,
        });
    }

    let mut result = Vec::new();
    let mut prefix = Vec::new();
    enumerate_partitions(n, n, &mut prefix, &mut result);
    Ok(result)
}

fn check_partition_degree(
    n: usize,
    limits: &CombinatoricsLimits,
) -> Result<(), CombinatoricsError> {
    let maximum = limits.max_partition_degree.min(MAX_PARTITION_DEGREE);
    if n > maximum {
        return Err(CombinatoricsError::PartitionDegreeLimitExceeded {
            requested: n,
            maximum,
        });
    }
    Ok(())
}

fn partition_numbers_up_to(maximum: usize) -> Vec<BigUint> {
    let mut values = vec![BigUint::zero(); maximum + 1];
    values[0] = BigUint::one();
    for n in 1..=maximum {
        let mut total = BigInt::zero();
        let mut k = 1usize;
        loop {
            let lower_pentagonal = k * (3 * k - 1) / 2;
            if lower_pentagonal > n {
                break;
            }
            let sign_is_positive = k % 2 == 1;
            let lower_term = BigInt::from(values[n - lower_pentagonal].clone());
            if sign_is_positive {
                total += lower_term;
            } else {
                total -= lower_term;
            }

            let upper_pentagonal = k * (3 * k + 1) / 2;
            if upper_pentagonal <= n {
                let upper_term = BigInt::from(values[n - upper_pentagonal].clone());
                if sign_is_positive {
                    total += upper_term;
                } else {
                    total -= upper_term;
                }
            }
            k += 1;
        }
        // Euler's recurrence is nonnegative for every n; BigInt keeps the
        // alternating intermediate sum exact before converting its result.
        values[n] = total
            .to_biguint()
            .expect("Euler's partition recurrence yields a nonnegative count");
    }
    values
}

fn enumerate_partitions(
    remaining: usize,
    largest_allowed: usize,
    prefix: &mut Vec<usize>,
    result: &mut Vec<Vec<usize>>,
) {
    if remaining == 0 {
        result.push(prefix.clone());
        return;
    }
    for part in (1..=remaining.min(largest_allowed)).rev() {
        prefix.push(part);
        enumerate_partitions(remaining - part, part, prefix, result);
        prefix.pop();
    }
}

/// A finite exact rational ordinary generating function modulo x^(d+1).
///
/// The coefficient vector represents every degree from zero through its
/// truncation order d, including omitted/zero coefficients. Operations are
/// exact over BigRational; arithmetic does not infer terms above the stored
/// order. Construction and quadratic-time operations are capped by
/// [MAX_OGF_DEGREE].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OrdinaryGeneratingFunction {
    coefficients: Vec<BigRational>,
}

impl OrdinaryGeneratingFunction {
    /// Builds a truncated series from coefficients indexed by degree.
    pub fn from_coefficients(coefficients: Vec<BigRational>) -> Result<Self, CombinatoricsError> {
        let Some(degree) = coefficients.len().checked_sub(1) else {
            return Err(CombinatoricsError::EmptyCoefficientVector);
        };
        check_ogf_degree(degree)?;
        Ok(Self { coefficients })
    }

    /// Creates the zero series through degree.
    pub fn zero(degree: usize) -> Result<Self, CombinatoricsError> {
        check_ogf_degree(degree)?;
        Ok(Self {
            coefficients: vec![BigRational::zero(); degree + 1],
        })
    }

    /// Creates the multiplicative identity through degree.
    pub fn one(degree: usize) -> Result<Self, CombinatoricsError> {
        check_ogf_degree(degree)?;
        let mut coefficients = vec![BigRational::zero(); degree + 1];
        coefficients[0] = BigRational::one();
        Ok(Self { coefficients })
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
        let mut coefficients = vec![BigRational::zero(); degree + 1];
        coefficients[exponent] = coefficient;
        Ok(Self { coefficients })
    }

    /// Coefficients from degree zero through the truncation order.
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Coefficient at degree, or None above the stored truncation order.
    pub fn coefficient(&self, degree: usize) -> Option<&BigRational> {
        self.coefficients.get(degree)
    }

    /// Highest represented degree (the truncation order, not polynomial degree).
    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }

    /// Adds two series with identical truncation order.
    pub fn add(&self, other: &Self) -> Result<Self, CombinatoricsError> {
        self.check_same_order(other)?;
        let coefficients = self
            .coefficients
            .iter()
            .zip(&other.coefficients)
            .map(|(left, right)| left + right)
            .collect();
        Ok(Self { coefficients })
    }

    /// Multiplies by truncated coefficient convolution through the shared order.
    pub fn multiply(&self, other: &Self) -> Result<Self, CombinatoricsError> {
        self.check_same_order(other)?;
        let degree = self.order();
        let mut coefficients = vec![BigRational::zero(); degree + 1];
        for left_degree in 0..=degree {
            for right_degree in 0..=degree - left_degree {
                coefficients[left_degree + right_degree] +=
                    &self.coefficients[left_degree] * &other.coefficients[right_degree];
            }
        }
        Ok(Self { coefficients })
    }

    /// Scales every coefficient by an exact rational.
    pub fn scale(&self, scalar: &BigRational) -> Self {
        Self {
            coefficients: self
                .coefficients
                .iter()
                .map(|coefficient| coefficient * scalar)
                .collect(),
        }
    }

    /// Returns the unique formal inverse modulo x^(order + 1) when the
    /// constant coefficient is nonzero.
    pub fn inverse(&self) -> Result<Self, CombinatoricsError> {
        let constant = &self.coefficients[0];
        if constant.is_zero() {
            return Err(CombinatoricsError::NonInvertibleConstantTerm);
        }
        let degree = self.order();
        let mut inverse = vec![BigRational::zero(); degree + 1];
        inverse[0] = constant.recip();
        for n in 1..=degree {
            let mut sum = BigRational::zero();
            for k in 1..=n {
                sum += &self.coefficients[k] * &inverse[n - k];
            }
            inverse[n] = -sum / constant;
        }
        Ok(Self {
            coefficients: inverse,
        })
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
    let coefficients = partition_numbers_up_to(degree)
        .into_iter()
        .map(|value| BigRational::from_integer(BigInt::from(value)))
        .collect();
    Ok(OrdinaryGeneratingFunction { coefficients })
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
