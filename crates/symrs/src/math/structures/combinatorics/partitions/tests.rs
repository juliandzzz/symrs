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
