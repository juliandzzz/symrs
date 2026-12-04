use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use super::*;
use crate::math::permutation_group::Permutation;
use crate::math::structures::combinatorics::integer_partitions;

#[test]
fn orthogonal_entry_supports_an_axial_square_above_u64() {
    let distance = (1_i128 << 32) + 1;
    let reciprocal = BigRational::new(1.into(), distance.into());
    let expected = BigRational::one() - &reciprocal * &reciprocal;
    assert_eq!(
        super::surd::positive_off_diagonal(distance).square(),
        QuadraticSurd::from_rational(expected),
    );
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn cycle(degree: usize, points: &[usize]) -> Permutation {
    let mut images = (0..degree).collect::<Vec<_>>();
    for (&from, &to) in points.iter().zip(points.iter().cycle().skip(1)) {
        images[from] = to;
    }
    Permutation::new(images).unwrap()
}

fn assert_standard(tableau: &StandardTableau, degree: usize) {
    let rows = tableau.rows();
    assert_eq!(rows.iter().map(Vec::len).sum::<usize>(), degree);
    let mut seen = vec![false; degree];
    for (row, cells) in rows.iter().enumerate() {
        assert!(cells.windows(2).all(|pair| pair[0] < pair[1]));
        for (column, &label) in cells.iter().enumerate() {
            assert!((1..=degree).contains(&label));
            assert!(!std::mem::replace(&mut seen[label - 1], true));
            if row + 1 < rows.len() && column < rows[row + 1].len() {
                assert!(label < rows[row + 1][column]);
            }
        }
    }
    assert!(seen.iter().all(|&value| value));
}

fn identity_matrix(size: usize) -> Vec<Vec<BigRational>> {
    let mut matrix = vec![vec![BigRational::zero(); size]; size];
    for (position, row) in matrix.iter_mut().enumerate() {
        row[position] = BigRational::one();
    }
    matrix
}

fn multiply(left: &[Vec<BigRational>], right: &[Vec<BigRational>]) -> Vec<Vec<BigRational>> {
    let size = left.len();
    let mut product = vec![vec![BigRational::zero(); size]; size];
    for row in 0..size {
        for column in 0..size {
            let mut value = BigRational::zero();
            for middle in 0..size {
                if !left[row][middle].is_zero() && !right[middle][column].is_zero() {
                    value += &left[row][middle] * &right[middle][column];
                }
            }
            product[row][column] = value;
        }
    }
    product
}

#[test]
fn standard_tableaux_are_standard_and_lexicographically_ordered() {
    let cases = vec![
        (vec![], 1usize),
        (vec![1], 1),
        (vec![2], 1),
        (vec![3, 1], 3),
        (vec![3, 2], 5),
        (vec![3, 2, 1], 16),
        (vec![5, 3], 28),
        (vec![4, 3, 2], 168),
    ];
    for (partition, expected) in cases {
        let tableaux = standard_tableaux(&partition).unwrap();
        assert_eq!(tableaux.len(), expected);
        assert!(tableaux.windows(2).all(|pair| pair[0] < pair[1]));
        let degree = partition.iter().sum::<usize>();
        for tableau in &tableaux {
            assert_eq!(tableau.shape(), partition);
            assert_eq!(tableau.size(), degree);
            assert_standard(tableau, degree);
        }
        let module = SpechtModule::new(&partition).unwrap();
        assert_eq!(module.dimension(), expected);
        assert_eq!(module.tableaux(), tableaux.as_slice());
        assert_eq!(module.partition(), partition.as_slice());
    }
}

#[test]
fn limits_bound_degree_and_dimension_without_artificial_maxima() {
    assert!(matches!(
        SpechtModule::new(&[13]),
        Err(SpechtError::DegreeLimit {
            degree: 13,
            limit: 12
        })
    ));
    let long_row =
        SpechtModule::with_limits(&[25], SpechtLimits::default().with_max_degree(25)).unwrap();
    assert_eq!(long_row.dimension(), 1);
    assert_eq!(
        long_row.character_of_cycle_type(&[25]).unwrap(),
        BigInt::from(1)
    );

    let very_long_row =
        SpechtModule::with_limits(&[512], SpechtLimits::default().with_max_degree(512)).unwrap();
    assert_eq!(very_long_row.dimension(), 1);
    assert_eq!(
        very_long_row
            .character(&Permutation::identity(512))
            .unwrap(),
        BigInt::from(1)
    );
    assert!(matches!(
        SpechtModule::with_limits(&[3, 1], SpechtLimits::default().with_max_dimension(1)),
        Err(SpechtError::DimensionLimit { limit: 1, .. })
    ));
    assert!(matches!(standard_tableaux(&[2, 1]), Ok(tableaux) if tableaux.len() == 2));
    assert!(matches!(
        standard_tableaux(&[2, 3]),
        Err(SpechtError::NotNonincreasing { .. })
    ));
    assert!(matches!(
        standard_tableaux(&[2, 0]),
        Err(SpechtError::ZeroPart { .. })
    ));
}

#[test]
fn seminormal_generators_satisfy_coxeter_relations() {
    for degree in 2..=6 {
        for partition in integer_partitions(degree).unwrap() {
            let module = SpechtModule::new(&partition).unwrap();
            let generators = (1..degree)
                .map(|adjacent| module.seminormal_generator(adjacent).unwrap())
                .collect::<Vec<_>>();
            let identity = identity_matrix(module.dimension());
            for generator in &generators {
                assert_eq!(multiply(generator, generator), identity);
            }
            for index in 0..generators.len().saturating_sub(1) {
                let left = multiply(
                    &multiply(&generators[index], &generators[index + 1]),
                    &generators[index],
                );
                let right = multiply(
                    &multiply(&generators[index + 1], &generators[index]),
                    &generators[index + 1],
                );
                assert_eq!(left, right);
            }
            for left in 0..generators.len() {
                for right in left + 2..generators.len() {
                    assert_eq!(
                        multiply(&generators[left], &generators[right]),
                        multiply(&generators[right], &generators[left])
                    );
                }
            }
        }
    }
}

#[test]
fn orthogonal_generators_are_orthogonal_and_diagonal_conjugates() {
    for degree in 2..=6 {
        for partition in integer_partitions(degree).unwrap() {
            let module = SpechtModule::new(&partition).unwrap();
            for adjacent in 1..degree {
                let orthogonal = module.orthogonal_generator(adjacent).unwrap();
                let seminormal = module.seminormal_generator(adjacent).unwrap();
                for row in 0..module.dimension() {
                    assert_eq!(
                        orthogonal[row][row],
                        QuadraticSurd::from_rational(seminormal[row][row].clone())
                    );
                    let mut norm = orthogonal[row][row].square().rational_part().clone();
                    for column in 0..module.dimension() {
                        if column == row {
                            continue;
                        }
                        let entry = &orthogonal[row][column];
                        if entry.rational_part().is_zero() && entry.radical_part().is_zero() {
                            continue;
                        }
                        assert_eq!(entry, &orthogonal[column][row]);
                        assert!(entry.rational_part().is_zero());
                        assert!(entry.radical_part() > &BigRational::zero());
                        assert_eq!(
                            entry.square(),
                            QuadraticSurd::from_rational(
                                &seminormal[row][column] * &seminormal[column][row]
                            )
                        );
                        norm += entry.square().rational_part().clone();
                    }
                    assert_eq!(norm, BigRational::one());
                }
            }
        }
    }
}

#[test]
fn characters_reproduce_symmetric_group_tables() {
    let classes4 = [
        Permutation::identity(4),
        cycle(4, &[0, 1]),
        Permutation::new(vec![1, 0, 3, 2]).unwrap(),
        cycle(4, &[0, 1, 2]),
        cycle(4, &[0, 1, 2, 3]),
    ];
    let cycle_types4 = [
        vec![1, 1, 1, 1],
        vec![2, 1, 1],
        vec![2, 2],
        vec![3, 1],
        vec![4],
    ];
    let expected4 = vec![
        (vec![4], vec![1, 1, 1, 1, 1]),
        (vec![3, 1], vec![3, 1, -1, 0, -1]),
        (vec![2, 2], vec![2, 0, 2, -1, 0]),
        (vec![2, 1, 1], vec![3, -1, -1, 0, 1]),
        (vec![1, 1, 1, 1], vec![1, -1, 1, 1, -1]),
    ];
    for (partition, expected) in expected4 {
        let module = SpechtModule::new(&partition).unwrap();
        let actual = classes4
            .iter()
            .map(|permutation| module.character(permutation).unwrap().to_i64().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        let by_cycle_type = cycle_types4
            .iter()
            .map(|cycle_type| {
                module
                    .character_of_cycle_type(cycle_type)
                    .unwrap()
                    .to_i64()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(by_cycle_type, expected);
    }

    let classes5 = [
        Permutation::identity(5),
        cycle(5, &[0, 1]),
        Permutation::new(vec![1, 0, 3, 2, 4]).unwrap(),
        cycle(5, &[0, 1, 2]),
        Permutation::new(vec![1, 2, 0, 4, 3]).unwrap(),
        cycle(5, &[0, 1, 2, 3, 4]),
        cycle(5, &[0, 1, 2, 3]),
    ];
    let expected5 = vec![
        (vec![5], vec![1, 1, 1, 1, 1, 1, 1]),
        (vec![4, 1], vec![4, 2, 0, 1, -1, -1, 0]),
        (vec![3, 2], vec![5, 1, 1, -1, 1, 0, -1]),
        (vec![3, 1, 1], vec![6, 0, -2, 0, 0, 1, 0]),
        (vec![2, 2, 1], vec![5, -1, 1, -1, -1, 0, 1]),
        (vec![2, 1, 1, 1], vec![4, -2, 0, 1, 1, -1, 0]),
        (vec![1, 1, 1, 1, 1], vec![1, -1, 1, 1, -1, 1, -1]),
    ];
    for (partition, expected) in expected5 {
        let module = SpechtModule::new(&partition).unwrap();
        let actual = classes5
            .iter()
            .map(|permutation| module.character(permutation).unwrap().to_i64().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
}

#[test]
fn identity_transposition_and_cycle_traces_match_closed_forms() {
    for degree in 1..=7 {
        for partition in integer_partitions(degree).unwrap() {
            let module = SpechtModule::new(&partition).unwrap();
            assert_eq!(
                module.character(&Permutation::identity(degree)).unwrap(),
                BigInt::from(module.dimension())
            );
            if degree >= 2 {
                let content_sum = partition
                    .iter()
                    .enumerate()
                    .map(|(row, &length)| {
                        (length * length.saturating_sub(1) / 2) as i64 - (row * length) as i64
                    })
                    .sum::<i64>();
                let expected = BigRational::from_integer(BigInt::from(module.dimension()))
                    * ratio(content_sum, (degree * (degree - 1) / 2) as i64);
                assert!(expected.is_integer());
                assert_eq!(
                    module.character(&cycle(degree, &[0, 1])).unwrap(),
                    expected.to_integer()
                );
            }
            let long_cycle = (0..degree).collect::<Vec<_>>();
            let hook = partition.iter().skip(1).all(|&part| part == 1);
            let expected_cycle = if hook {
                BigInt::from(if (partition.len() - 1) % 2 == 0 {
                    1
                } else {
                    -1
                })
            } else {
                BigInt::from(0)
            };
            assert_eq!(
                module.character(&cycle(degree, &long_cycle)).unwrap(),
                expected_cycle
            );
        }
    }
}
