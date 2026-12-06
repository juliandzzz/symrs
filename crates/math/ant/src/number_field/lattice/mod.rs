use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormError, NormalFormLimits, integer_row_hermite_form, integer_smith_form,
};

use crate::{AntError, Result};

/// An exact LLL-reduced row basis, with its orthogonal rows and squared norms.
pub(crate) struct ReducedLattice {
    basis: Vec<Vec<BigInt>>,
    orthogonal: Vec<Vec<BigRational>>,
    norms: Vec<BigRational>,
}

impl ReducedLattice {
    pub(crate) fn new(mut basis: Vec<Vec<BigInt>>) -> Self {
        let mut gs = Orthogonalization::new(&basis);
        let mut k = 1;
        let delta = BigRational::new(3.into(), 4.into());
        while k < basis.len() {
            for j in (0..k).rev() {
                let q = nearest_integer(&gs.mu[k][j]);
                if !q.is_zero() {
                    let (earlier, later) = basis.split_at_mut(k);
                    for (dst, src) in later[0].iter_mut().zip(&earlier[j]) {
                        *dst -= &q * src;
                    }
                    for i in 0..j {
                        let adjustment = &gs.mu[j][i] * &q;
                        gs.mu[k][i] -= adjustment;
                    }
                    gs.mu[k][j] -= q;
                }
            }
            let mu = &gs.mu[k][k - 1];
            if gs.norms[k] >= (&delta - mu * mu) * &gs.norms[k - 1] {
                k += 1;
            } else {
                basis.swap(k, k - 1);
                gs = Orthogonalization::new(&basis);
                k = k.saturating_sub(1).max(1);
            }
        }
        Self {
            basis,
            orthogonal: gs.rows,
            norms: gs.norms,
        }
    }

    /// A nonzero lattice vector has a nonzero integral last GS coordinate.
    pub(crate) fn nonzero_norm_squared_lower(&self) -> &BigRational {
        self.norms.iter().min().expect("nonempty lattice basis")
    }

    /// If every GS length exceeds 2R, nearest-plane rounding recovers any
    /// affine-lattice point within radius R, by descending induction.
    pub(crate) fn nearest_plane(&self, mut shift: Vec<BigInt>) -> Vec<BigInt> {
        for ((row, orthogonal), norm) in self
            .basis
            .iter()
            .zip(&self.orthogonal)
            .zip(&self.norms)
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

struct Orthogonalization {
    rows: Vec<Vec<BigRational>>,
    mu: Vec<Vec<BigRational>>,
    norms: Vec<BigRational>,
}

impl Orthogonalization {
    fn new(basis: &[Vec<BigInt>]) -> Self {
        let mut rows: Vec<Vec<BigRational>> = Vec::with_capacity(basis.len());
        let mut norms: Vec<BigRational> = Vec::with_capacity(basis.len());
        let mut mu = Vec::with_capacity(basis.len());
        for row in basis {
            let mut u: Vec<_> = row.iter().cloned().map(BigRational::from_integer).collect();
            let mut coefficients = Vec::with_capacity(rows.len() + 1);
            for (v, norm) in rows.iter().zip(&norms) {
                let c = dot(row, v) / norm;
                for (u_i, v_i) in u.iter_mut().zip(v) {
                    *u_i -= &c * v_i;
                }
                coefficients.push(c);
            }
            coefficients.push(BigRational::one());
            norms.push(u.iter().map(|x| x * x).sum());
            rows.push(u);
            mu.push(coefficients);
        }
        Self { rows, mu, norms }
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
        NormalFormError::MatrixEntries { .. }
        | NormalFormError::Operations { .. }
        | NormalFormError::CoefficientBits { .. } => {
            AntError::ResourceLimit("integer lattice reduction")
        }
        _ => AntError::Arithmetic("integer lattice reduction"),
    }
}
