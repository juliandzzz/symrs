use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::lattice::{ExactReductionError, GramSchmidt, try_reduce_basis_exact};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormError, NormalFormLimits, integer_row_hermite_form, integer_smith_form,
};

use crate::{AntError, Result};

/// An exact LLL-reduced row basis, with its orthogonal rows and squared norms.
pub(crate) struct ReducedLattice {
    basis: Vec<Vec<BigInt>>,
    gso: GramSchmidt,
}

impl ReducedLattice {
    pub(crate) fn new(mut basis: Vec<Vec<BigInt>>) -> Result<Self> {
        let gso =
            try_reduce_basis_exact(&mut basis, nearest_integer).map_err(|error| match error {
                ExactReductionError::Cancelled(reason) => AntError::Cancelled(reason),
                ExactReductionError::InvalidRow(_) => {
                    AntError::Arithmetic("invalid number-field lattice basis")
                }
            })?;
        Ok(Self { basis, gso })
    }

    pub(super) fn into_basis(self) -> Vec<Vec<BigInt>> {
        self.basis
    }

    /// A nonzero lattice vector has a nonzero integral last GS coordinate.
    pub(crate) fn nonzero_norm_squared_lower(&self) -> &BigRational {
        self.gso
            .squared_norms()
            .iter()
            .min()
            .expect("nonempty lattice basis")
    }

    /// If every GS length exceeds 2R, nearest-plane rounding recovers any
    /// affine-lattice point within radius R, by descending induction.
    pub(crate) fn nearest_plane(&self, mut shift: Vec<BigInt>) -> Vec<BigInt> {
        for ((row, orthogonal), norm) in self
            .basis
            .iter()
            .zip(self.gso.orthogonal_rows())
            .zip(self.gso.squared_norms())
            .rev()
        {
            let shift_integer = nearest_integer(&(dot(&shift, orthogonal) / norm));
            for (entry, coefficient) in shift.iter_mut().zip(row) {
                *entry -= coefficient * &shift_integer;
            }
        }
        shift
    }
}

pub(crate) fn nearest_integer(value: &BigRational) -> BigInt {
    let (floor, remainder) = value.numer().div_mod_floor(value.denom());
    if &remainder * 2_u32 >= *value.denom() {
        floor + 1_u32
    } else {
        floor
    }
}

fn dot(lhs: &[BigInt], rhs: &[BigRational]) -> BigRational {
    lhs.iter().zip(rhs).map(|(x, y)| y * x).sum()
}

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
        NormalFormError::Cancelled(reason) => AntError::Cancelled(reason),
        NormalFormError::MatrixEntries { .. }
        | NormalFormError::Operations { .. }
        | NormalFormError::CoefficientBits { .. } => {
            AntError::ResourceLimit("integer lattice reduction")
        }
        _ => AntError::Arithmetic("integer lattice reduction"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_decomposition_is_not_an_invalid_lattice() {
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            ReducedLattice::new(vec![vec![1.into()]])
        });
        assert!(matches!(result, Err(AntError::Cancelled(reason)) if reason.is_timeout()));
    }

    #[test]
    fn exact_reduction_rounds_half_ties_toward_positive_infinity() {
        for x in [-3, -1, 1, 3] {
            let rows = vec![vec![2.into(), 0.into()], vec![x.into(), 2.into()]];
            let reduced = ReducedLattice::new(rows).unwrap();
            assert_eq!(
                reduced.nonzero_norm_squared_lower(),
                &BigRational::from_integer(4.into())
            );
            assert_eq!(
                reduced.into_basis()[1],
                vec![BigInt::from(-1), BigInt::from(2)]
            );
        }
    }
}
