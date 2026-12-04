use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormError, NormalFormLimits, integer_row_hermite_form, integer_smith_form,
};

use crate::{AntError, Result};

pub(super) fn row_hermite(rows: Vec<Vec<BigInt>>, width: usize) -> Result<Vec<Vec<BigInt>>> {
    let input = integer_matrix(rows, width);
    let (form, _) = integer_row_hermite_form(&input).map_err(normal_form_error)?;
    Ok(form
        .as_slice()
        .chunks_exact(width)
        .take_while(|row| row.iter().any(|entry| !entry.is_zero()))
        .map(<[BigInt]>::to_vec)
        .collect())
}

pub(super) fn check_transform_size(rows: usize) -> Result<()> {
    NormalFormLimits::default()
        .check_shape(rows, rows)
        .map_err(normal_form_error)
}

pub(super) fn integer_kernel(rows: Vec<Vec<BigInt>>, width: usize) -> Result<Vec<Vec<BigInt>>> {
    let input = integer_matrix(rows, width);
    let (form, _, right) = integer_smith_form(&input).map_err(normal_form_error)?;
    let rank = (0..form.rows().min(width))
        .take_while(|&i| !form[(i, i)].is_zero())
        .count();
    Ok((rank..width)
        .map(|column| (0..width).map(|row| right[(row, column)].clone()).collect())
        .collect())
}

pub(super) fn congruence_kernel(
    rows: Vec<Vec<BigInt>>,
    width: usize,
    modulus: &BigInt,
) -> Result<Vec<Vec<BigInt>>> {
    let input = integer_matrix(rows, width);
    let (form, _, right) = integer_smith_form(&input).map_err(normal_form_error)?;
    Ok((0..width)
        .map(|column| {
            let scale = modulus / modulus.gcd(&form[(column, column)]);
            (0..width)
                .map(|row| &right[(row, column)] * &scale)
                .collect()
        })
        .collect())
}

pub(super) fn integer_basis(
    width: usize,
    scalar: &BigInt,
) -> impl Iterator<Item = Vec<BigInt>> + '_ {
    (0..width).map(move |i| {
        let mut row = vec![BigInt::zero(); width];
        row[i] = scalar.clone();
        row
    })
}

pub(super) fn rational_rows(rows: &[Vec<BigInt>]) -> Vec<Vec<BigRational>> {
    rows.iter()
        .map(|row| row.iter().cloned().map(BigRational::from_integer).collect())
        .collect()
}

pub(super) fn coordinates(
    basis: &[Vec<BigRational>],
    mut value: Vec<BigRational>,
) -> Vec<BigRational> {
    for (i, row) in basis.iter().enumerate() {
        value[i] /= &row[i];
        let (prefix, suffix) = value.split_at_mut(i + 1);
        for (next, basis_entry) in suffix.iter_mut().zip(&row[i + 1..]) {
            *next -= &prefix[i] * basis_entry;
        }
    }
    value
}

pub(super) fn integer_coordinates(coordinates: Vec<BigRational>) -> Option<Vec<BigInt>> {
    coordinates
        .into_iter()
        .map(|value| value.is_integer().then(|| value.to_integer()))
        .collect()
}

pub(super) fn combination(basis: &[Vec<BigRational>], weights: &[BigInt]) -> Vec<BigRational> {
    let mut result = vec![BigRational::zero(); weights.len()];
    for (row, weight) in basis
        .iter()
        .zip(weights)
        .filter(|(_, weight)| !weight.is_zero())
    {
        for (entry, coefficient) in result.iter_mut().zip(row) {
            *entry += coefficient * weight;
        }
    }
    result
}

pub(super) fn hnf_index(rows: &[Vec<BigInt>]) -> BigInt {
    rows.iter()
        .enumerate()
        .fold(BigInt::one(), |index, (i, row)| index * &row[i])
}

fn integer_matrix(rows: Vec<Vec<BigInt>>, width: usize) -> DenseMatrix<BigInt> {
    DenseMatrix::new(rows.len(), width, rows.into_iter().flatten().collect())
        .expect("generated lattice matrix has the stated shape")
}

fn normal_form_error(error: NormalFormError) -> AntError {
    match error {
        NormalFormError::MatrixEntries { .. }
        | NormalFormError::Operations { .. }
        | NormalFormError::CoefficientBits { .. } => {
            AntError::ResourceLimit("integer lattice reduction")
        }
        _ => AntError::Arithmetic("integer lattice reduction"),
    }
}
