use std::convert::Infallible;

use num_bigint::BigUint;
use num_traits::ToPrimitive;
use symrs_algebra::SparseMatrixZp64;
use symrs_algebra::linear::exact_field::FieldError;
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs_algebra::modular::Zp64;
use symrs_algebra::ntheory::modular::primitive_root;

use super::class_partition::ClassPartition;
use super::cyclotomic::{Cyclotomic, CyclotomicField};

type SpectrumResult<T> = Result<T, FieldError<Infallible>>;

pub(super) fn splitting_field(order: usize, exponent: usize, max_prime: u64) -> Option<Zp64> {
    let exponent = exponent as u64;
    (order as u64 / exponent..=max_prime.saturating_sub(1) / exponent)
        .find_map(|multiplier| Zp64::new(multiplier * exponent + 1))
}

/// Dixon splitting over a prime field, followed by integer multiplicity lifting.
pub(super) fn irreducibles(
    classes: &ClassPartition,
    powers: &[Vec<usize>],
    field: Zp64,
    exact: &CyclotomicField,
) -> SpectrumResult<Vec<Vec<Cyclotomic>>> {
    let sizes: Vec<_> = classes.sizes().map(|size| size as u64).collect();
    let order = sizes.iter().sum();
    let p = field.characteristic();
    let root = primitive_root(&BigUint::from(p))
        .and_then(|root| root.to_u64())
        .expect("primitive root of a word-sized prime");
    let zeta = field.pow(root, (p - 1) / exact.conductor() as u64);
    let inverse_sizes: Vec<_> = sizes
        .iter()
        .map(|&size| {
            field
                .inv(size)
                .expect("class size is smaller than characteristic")
        })
        .collect();
    let inverse_classes: Vec<_> = powers.iter().map(|map| map[map.len() - 1]).collect();
    let mut rows: Vec<_> = joint_eigenvectors(classes, field)?
        .into_iter()
        .map(|vector| {
            let norm = (0..sizes.len()).fold(0, |sum, i| {
                field.add(
                    sum,
                    field.mul(
                        field.mul(vector[i], vector[inverse_classes[i]]),
                        inverse_sizes[i],
                    ),
                )
            });
            // The vector is normalized by its identity entry, so it records
            // |C| chi(C) / chi(1). Orthogonality recovers chi(1)^2 < p.
            let squared = field
                .div(order, norm)
                .expect("nonzero central character norm");
            let degree = squared.isqrt();
            assert_eq!(degree * degree, squared);
            let modular: Vec<_> = vector
                .iter()
                .zip(&inverse_sizes)
                .map(|(&w, &s)| field.mul(field.mul(w, s), degree))
                .collect();
            let row = powers
                .iter()
                .map(|map| lift_value(map, &modular, zeta, field, exact))
                .collect();
            (degree, row)
        })
        .collect();
    rows.sort_by_key(|(degree, _)| *degree);
    Ok(rows.into_iter().map(|(_, row)| row).collect())
}

fn lift_value(
    powers: &[usize],
    modular: &[u64],
    zeta: u64,
    field: Zp64,
    exact: &CyclotomicField,
) -> Cyclotomic {
    let period = powers.len();
    let inv_period = field
        .inv(period as u64)
        .expect("element order is smaller than characteristic");
    let inv_root = field.pow(zeta, (exact.conductor() / period * (period - 1)) as u64);
    let mut at = 1;
    // The inverse DFT gives nonnegative integer eigenvalue multiplicities
    // smaller than p, so reduction modulo p has lost no information.
    let multiplicities: Vec<_> = (0..period)
        .map(|_| {
            let value = powers.iter().rev().fold(0, |total, &class| {
                field.add(field.mul(total, at), modular[class])
            });
            at = field.mul(at, inv_root);
            field.mul(value, inv_period)
        })
        .collect();
    assert_eq!(multiplicities.iter().sum::<u64>(), modular[0]);
    exact.root_sum(&multiplicities)
}

fn joint_eigenvectors(classes: &ClassPartition, field: Zp64) -> SpectrumResult<Vec<Vec<u64>>> {
    let size = classes.sizes().len();
    let identity_basis = (0..size).map(|i| unit_vector(size, i)).collect();
    let mut spaces = vec![identity_basis];
    for matrix in classes.multiplication_matrices() {
        if spaces.len() == size {
            break;
        }

        let eigenvalues = spectrum(&matrix, field)?;
        if eigenvalues.len() > 1 {
            let mut refined = Vec::new();
            for basis in spaces {
                refined.extend(split_space(basis, &matrix, &eigenvalues, field)?);
            }
            spaces = refined;
        }
    }
    assert_eq!(spaces.len(), size);
    Ok(spaces
        .into_iter()
        .map(|space| {
            let [mut vector]: [Vec<u64>; 1] =
                space.try_into().expect("one-dimensional joint eigenspace");
            let inverse = field
                .inv(vector[0])
                .expect("central character sends identity to one");
            for value in &mut vector {
                *value = field.mul(*value, inverse);
            }
            vector
        })
        .collect())
}

fn spectrum(matrix: &[Vec<u64>], field: Zp64) -> SpectrumResult<Vec<u64>> {
    let polynomial = annihilator(matrix, field)?;
    let degree = polynomial.len() - 1;
    let eigenvalues: Vec<_> = (0..field.characteristic())
        .filter(|&value| dot_eval(&polynomial, value, field) == 0)
        .take(degree)
        .collect();
    assert_eq!(eigenvalues.len(), degree);
    Ok(eigenvalues)
}

fn annihilator(matrix: &[Vec<u64>], field: Zp64) -> SpectrumResult<Vec<u64>> {
    // The first linear dependence of 1, K, K^2, ... gives the minimal
    // polynomial of multiplication by the class sum K.
    let mut basis = OnlineBasis::new(field, PivotDirection::Ascending);
    let size = matrix.len();
    let mut power = unit_vector(size, 0);
    for degree in 0..=size {
        let vector = power
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, c)| c != 0)
            .collect();
        if let Some(coordinates) = basis.insert_with_coordinates(vector)? {
            let mut relation = unit_vector(degree + 1, degree);
            for (index, coefficient) in coordinates {
                relation[index] = field.neg(coefficient);
            }
            return Ok(relation);
        }
        power = linear_combination(&power, matrix, field);
    }
    unreachable!("class algebra has finite dimension")
}

fn split_space(
    basis: Vec<Vec<u64>>,
    matrix: &[Vec<u64>],
    eigenvalues: &[u64],
    field: Zp64,
) -> SpectrumResult<Vec<Vec<Vec<u64>>>> {
    if basis.len() == 1 {
        return Ok(vec![basis]);
    }
    let images: Vec<Vec<_>> = basis
        .iter()
        .map(|v| {
            matrix
                .iter()
                .map(|row| {
                    row.iter()
                        .zip(v)
                        .fold(0, |sum, (&a, &b)| field.add(sum, field.mul(a, b)))
                })
                .collect()
        })
        .collect();
    let mut spaces = Vec::new();
    for &root in eigenvalues {
        let entries = images
            .iter()
            .zip(&basis)
            .enumerate()
            .flat_map(|(col, (im, vector))| {
                im.iter()
                    .zip(vector)
                    .enumerate()
                    .map(move |(row, (&value, &x))| {
                        (row, col, field.sub(value, field.mul(root, x)))
                    })
            });
        let kernel = SparseMatrixZp64::from_triplets(field, matrix.len(), basis.len(), entries)
            .expect("eigenspace equation shape")
            .try_nullspace()?
            .expect("finite-group eigenspace matrix fits in memory");
        if !kernel.is_empty() {
            spaces.push(
                kernel
                    .iter()
                    .map(|v| linear_combination(v, &basis, field))
                    .collect(),
            );
        }
    }
    Ok(spaces)
}

fn linear_combination(coefficients: &[u64], vectors: &[Vec<u64>], field: Zp64) -> Vec<u64> {
    let mut result = vec![0; vectors[0].len()];
    for (&scale, vector) in coefficients.iter().zip(vectors) {
        if scale != 0 {
            add_scaled(&mut result, scale, vector, field);
        }
    }
    result
}

fn add_scaled(result: &mut [u64], scale: u64, vector: &[u64], field: Zp64) {
    for (out, &input) in result.iter_mut().zip(vector) {
        *out = field.add(*out, field.mul(scale, input));
    }
}

fn dot_eval(coefficients: &[u64], at: u64, field: Zp64) -> u64 {
    coefficients
        .iter()
        .rev()
        .fold(0, |value, &c| field.add(field.mul(value, at), c))
}

fn unit_vector(size: usize, position: usize) -> Vec<u64> {
    let mut result = vec![0; size];
    result[position] = 1;
    result
}
