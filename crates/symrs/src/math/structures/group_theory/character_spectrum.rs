use num_bigint::BigUint;
use num_traits::ToPrimitive;
use symrs_algebra::SparseMatrixZp64;
use symrs_algebra::modular::Zp64;
use symrs_algebra::ntheory::modular::primitive_root;

use super::class_partition::ClassPartition;
use super::cyclotomic::{Cyclotomic, CyclotomicField};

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
) -> Vec<Vec<Cyclotomic>> {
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
    let mut rows: Vec<_> = joint_eigenvectors(classes, field)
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
    rows.into_iter().map(|(_, row)| row).collect()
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

fn joint_eigenvectors(classes: &ClassPartition, field: Zp64) -> Vec<Vec<u64>> {
    let size = classes.sizes().len();
    let identity_basis = (0..size).map(|i| unit_vector(size, i)).collect();
    let mut spaces = vec![identity_basis];
    for matrix in classes.multiplication_matrices() {
        if spaces.len() == size {
            break;
        }

        let eigenvalues = spectrum(&matrix, field);
        if eigenvalues.len() > 1 {
            spaces = spaces
                .into_iter()
                .flat_map(|basis: Vec<Vec<u64>>| split_space(basis, &matrix, &eigenvalues, field))
                .collect();
        }
    }
    assert_eq!(spaces.len(), size);
    spaces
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
        .collect()
}

fn spectrum(matrix: &[Vec<u64>], field: Zp64) -> Vec<u64> {
    let polynomial = annihilator(matrix, field);
    let degree = polynomial.len() - 1;
    let eigenvalues: Vec<_> = (0..field.characteristic())
        .filter(|&value| dot_eval(&polynomial, value, field) == 0)
        .take(degree)
        .collect();
    assert_eq!(eigenvalues.len(), degree);
    eigenvalues
}

fn annihilator(matrix: &[Vec<u64>], field: Zp64) -> Vec<u64> {
    // The first linear dependence of 1, K, K^2, ... gives the minimal
    // polynomial of multiplication by the class sum K.
    type Pivot = (Vec<u64>, Vec<u64>);
    let size = matrix.len();
    let mut power = unit_vector(size, 0);
    let mut pivots = vec![None::<Pivot>; size];
    for degree in 0..=size {
        let mut relation = unit_vector(size + 1, degree);
        let mut residue = power.clone();
        let mut pivot = None;
        for (position, stored) in pivots.iter().enumerate() {
            let coefficient = residue[position];
            if coefficient == 0 {
                continue;
            }
            if let Some((vector, defining_relation)) = stored {
                let scale = field.neg(coefficient);
                add_scaled(&mut residue, scale, vector, field);
                add_scaled(&mut relation, scale, defining_relation, field);
            } else {
                pivot = Some(position);
                break;
            }
        }
        let Some(pivot) = pivot else {
            relation.truncate(degree + 1);
            return relation;
        };
        let normalize = field.inv(residue[pivot]).expect("nonzero pivot");
        for entry in residue.iter_mut().chain(&mut relation) {
            *entry = field.mul(*entry, normalize);
        }
        pivots[pivot] = Some((residue, relation));
        power = linear_combination(&power, matrix, field);
    }
    unreachable!("class algebra has finite dimension")
}

fn split_space(
    basis: Vec<Vec<u64>>,
    matrix: &[Vec<u64>],
    eigenvalues: &[u64],
    field: Zp64,
) -> Vec<Vec<Vec<u64>>> {
    if basis.len() == 1 {
        return vec![basis];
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
    eigenvalues
        .iter()
        .filter_map(|&root| {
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
                .nullspace();
            (!kernel.is_empty()).then(|| {
                kernel
                    .iter()
                    .map(|v| linear_combination(v, &basis, field))
                    .collect()
            })
        })
        .collect()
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
