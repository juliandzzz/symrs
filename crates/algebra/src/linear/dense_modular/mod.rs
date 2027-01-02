//! Certified dense elimination after clearing rational row denominators.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use rayon::prelude::*;
use symrs_core::{ActiveCancellation, Cancelled, check_cancelled};

pub mod blocked;
mod dixon;
mod gemm;
mod hadamard;
mod rational;
use super::normal_forms::DenseMatrix;
use crate::modular::{Zp64, crt_merge};
use blocked::{Echelon, RowOrder};
pub use blocked::{
    determinant_mod_p_residues, invert_mod_p, nullspace_mod_p_residues, rref_mod_p_residues,
};
pub use gemm::multiply_mod_p_residues;
pub use rational::{
    determinant_rational, inverse_rational, nullspace_rational, rref_rational, solve_rational,
};

/// Nonzero entries of a rational reduced row echelon form, with zero-based indices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntegerRref {
    pub pivots: Vec<usize>,
    pub entries: Vec<(usize, usize, BigRational)>,
}

/// Solve `A X = B` exactly for a nonsingular square integer `A`.
/// Returns `None` for singular or incompatible inputs, or exhausted primes.
pub fn solve_integer(
    a: &DenseMatrix<BigInt>,
    rhs: &DenseMatrix<BigInt>,
) -> Result<Option<DenseMatrix<BigRational>>, Cancelled> {
    check_cancelled()?;
    let n = a.rows();
    if n != a.cols() || rhs.rows() != n {
        return Ok(None);
    }
    if n == 0 {
        return Ok(DenseMatrix::new(0, rhs.cols(), Vec::new()).ok());
    }
    if super::dense_entry_count::<BigRational>(n, rhs.cols()).is_none() {
        return Ok(None);
    }
    let bound = squared_bound(a, None)?;
    if bound.is_zero() {
        return Ok(None);
    }
    let mut bad = BigInt::one();
    for field in image_fields(n) {
        let image = Echelon::compute(a, field)?;
        if !image.full_column_rank() {
            // Each failed prime divides the determinant. Above Hadamard,
            // their product proves singularity without a retry limit.
            bad *= field.characteristic();
            if &bad * &bad > bound {
                return Ok(None);
            }
            continue;
        }
        let Some(columns) = dixon::lift(a, rhs, image.inverse(RowOrder::Original)?, field)? else {
            return Ok(None);
        };
        let mut entries = vec![BigRational::zero(); rhs.as_slice().len()];
        for (j, col) in columns.into_iter().enumerate() {
            check_cancelled()?;
            for (i, x) in col.fractions().enumerate() {
                entries[i * rhs.cols() + j] = x;
            }
        }
        return Ok(DenseMatrix::new(n, rhs.cols(), entries).ok());
    }
    Ok(None)
}

/// Inverse over the rationals, using one modular factorization for all columns.
pub fn inverse_integer(
    a: &DenseMatrix<BigInt>,
) -> Result<Option<DenseMatrix<BigRational>>, Cancelled> {
    if a.rows() != a.cols() {
        return Ok(None);
    }
    let id =
        DenseMatrix::from_fn(a.rows(), a.cols(), |i, j| BigInt::from(i == j)).expect("same shape");
    solve_integer(a, &id)
}

/// Basis of the right kernel in increasing free-column order.
pub fn nullspace_integer(
    a: &DenseMatrix<BigInt>,
) -> Result<Option<Vec<Vec<BigRational>>>, Cancelled> {
    let Some(reduced) = rref(a)? else {
        return Ok(None);
    };
    if super::dense_entry_count::<BigRational>(a.cols() - reduced.pivots.len(), a.cols()).is_none()
    {
        return Ok(None);
    }
    let free = free_columns(&reduced.pivots, a.cols());
    let mut basis = Vec::with_capacity(free.len());
    for &j in &free {
        check_cancelled()?;
        let mut v = vec![BigRational::zero(); a.cols()];
        v[j] = BigRational::one();
        basis.push(v);
    }
    for (i, j, x) in reduced.entries {
        if let Ok(k) = free.binary_search(&j) {
            basis[k][reduced.pivots[i]] = -x;
        }
    }
    Ok(Some(basis))
}

/// Signed determinant, with a certified Dixon denominator divisor for large
/// matrices. Returns `None` for nonsquare inputs or exhausted primes.
pub fn determinant(a: &DenseMatrix<BigInt>) -> Result<Option<BigInt>, Cancelled> {
    check_cancelled()?;
    if a.rows() != a.cols() {
        return Ok(None);
    }
    if a.rows() == 0 {
        return Ok(Some(BigInt::one()));
    }
    let bound = squared_bound(a, None)?;
    if bound.is_zero() {
        return Ok(Some(BigInt::zero()));
    }
    if a.rows() < 48 {
        return determinant_crt(a, &bound, &BigInt::one(), None);
    }
    let Some(field) = image_fields(a.rows()).next() else {
        return Ok(None);
    };
    let image = Echelon::compute(a, field)?;
    let active = ActiveCancellation::snapshot();
    let (divisor, refined) = rayon::join(
        || active.enter(|| determinant_divisor(a, &image)),
        || active.enter(|| hadamard::refined_bound(a)),
    );
    let bound = match refined? {
        Some(tighter) => bound.min(tighter),
        None => bound,
    };
    if bound.is_zero() {
        return Ok(Some(BigInt::zero()));
    }
    determinant_crt(a, &bound, &divisor?, Some(&image))
}

fn determinant_divisor(a: &DenseMatrix<BigInt>, image: &Echelon) -> Result<BigInt, Cancelled> {
    if !image.full_column_rank() {
        return Ok(BigInt::one());
    }
    dixon::determinant_divisor(a, image.inverse(RowOrder::Original)?, image.field)
}

fn squared_bound(
    a: &DenseMatrix<BigInt>,
    rhs: Option<&DenseMatrix<BigInt>>,
) -> Result<BigInt, Cancelled> {
    let mut product = BigInt::one();
    for (i, row) in a.as_slice().chunks_exact(a.cols()).enumerate() {
        check_cancelled()?;
        let mut norm = row.iter().map(|x| x * x).sum::<BigInt>();
        if let Some(b) = rhs {
            for j in 0..b.cols() {
                norm += &b[(i, j)] * &b[(i, j)];
            }
        }
        if norm.is_zero() {
            return Ok(BigInt::zero());
        }
        product *= norm;
    }
    Ok(product)
}

fn determinant_crt(
    matrix: &DenseMatrix<BigInt>,
    bound: &BigInt,
    divisor: &BigInt,
    first: Option<&Echelon>,
) -> Result<Option<BigInt>, Cancelled> {
    // Unique centered reconstruction once M > 2 Hadamard(A) / d.
    let required = (bound << 2_usize).sqrt() / divisor;
    let mut fields = Vec::new();
    let mut modulus = BigInt::one();
    for field in image_fields(matrix.rows()) {
        check_cancelled()?;
        let Some(inverse) = field.inv(field.reduce_bigint(divisor)) else {
            continue;
        };
        fields.push((field, inverse));
        modulus *= field.characteristic();
        if modulus > required {
            break;
        }
    }
    if modulus <= required {
        return if divisor.is_one() {
            Ok(None)
        } else {
            determinant_crt(matrix, bound, &BigInt::one(), first)
        };
    }
    let image = |&(field, inverse): &(Zp64, u64)| {
        let d = if let Some(known) = first.filter(|initial| initial.field == field) {
            known.determinant
        } else {
            Echelon::compute(matrix, field)?.determinant
        };
        let det = field.mul(d, inverse);
        Ok((BigInt::from(det), BigInt::from(field.characteristic())))
    };

    let images = if matrix.rows() >= 32 && fields.len() > 1 {
        let active = ActiveCancellation::snapshot();
        fields
            .par_iter()
            .map(|f| active.enter(|| image(f)))
            .collect::<Result<Vec<_>, Cancelled>>()?
    } else {
        fields
            .iter()
            .map(image)
            .collect::<Result<Vec<_>, Cancelled>>()?
    };
    let (residue, modulus) = balanced_crt(&images)?;
    Ok(Some(center(residue, &modulus) * divisor))
}

/// Reconstruct exact RREF from a modular basis and verified column relations.
/// Returns `None` only if all available primes fail to certify the result.
pub fn rref(matrix: &DenseMatrix<BigInt>) -> Result<Option<IntegerRref>, Cancelled> {
    check_cancelled()?;
    if matrix.as_slice().iter().all(Zero::is_zero) {
        return Ok(Some(IntegerRref::identity(&[])));
    }
    let mut rejected = Vec::new();
    for field in image_fields(matrix.rows().min(matrix.cols())) {
        let image = Echelon::compute(matrix, field)?;
        // A nonzero minor mod p is nonzero over Q. No lifting is needed
        // for full column rank, even if the matrix has extra rows.
        if image.full_column_rank() {
            return Ok(Some(IntegerRref::identity(&image.pivots)));
        }
        // Reduction can only lower prefix ranks. Never solve another minor
        // for a rejected profile, or for one worse than it.
        if image.rank() < rejected.len()
            || (image.rank() == rejected.len() && image.pivots >= rejected)
        {
            continue;
        }
        if let Some(reduced) = lift_minor(matrix, &image)? {
            return Ok(Some(reduced));
        }
        rejected = image.pivots;
    }
    Ok(None)
}

impl IntegerRref {
    fn identity(pivots: &[usize]) -> Self {
        let entries = pivots
            .iter()
            .enumerate()
            .map(|(i, &j)| (i, j, BigRational::one()))
            .collect();
        Self {
            pivots: pivots.to_vec(),
            entries,
        }
    }
}

fn free_columns(pivots: &[usize], n: usize) -> Vec<usize> {
    (0..n)
        .filter(|c| pivots.binary_search(c).is_err())
        .collect()
}

fn lift_minor(
    matrix: &DenseMatrix<BigInt>,
    image: &Echelon,
) -> Result<Option<IntegerRref>, Cancelled> {
    let free = free_columns(&image.pivots, matrix.cols());
    let (a, rhs) = image.pivot_system(matrix, &free);
    let Some(solution) = dixon::lift(&a, &rhs, image.inverse(RowOrder::Pivot)?, image.field)?
    else {
        return Ok(None);
    };
    let mut result = IntegerRref::identity(&image.pivots);
    for (col, x) in free.into_iter().zip(solution) {
        // Dixon already verified the equations on the selected rows.
        if !x.certifies(matrix, &image.pivots, image.remaining_rows(), col)? {
            return Ok(None);
        }
        result.entries.extend(
            x.fractions()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
                .map(|(i, c)| (i, col, c)),
        );
    }
    Ok(Some(result))
}

fn image_fields(k: usize) -> impl Iterator<Item = Zp64> {
    // Prefer primes allowing a whole row of delayed products; after those
    // are exhausted, continue over the rest of the full-width prime pool.
    let upper = (u64::MAX / (k as u64).saturating_add(1)).isqrt();
    (2..=upper.div_ceil(2))
        .rev()
        .map(|i| 2 * i - 1)
        .chain(std::iter::once(2))
        .chain((upper + 1..=u64::MAX).filter(|x| x % 2 == 1))
        .filter_map(Zp64::new)
}

fn balanced_crt(images: &[(BigInt, BigInt)]) -> Result<(BigInt, BigInt), Cancelled> {
    check_cancelled()?;
    if let [pair] = images {
        return Ok(pair.clone());
    }
    let (left, right) = images.split_at(images.len() / 2);
    let (a, m) = balanced_crt(left)?;
    let (b, n) = balanced_crt(right)?;
    Ok(crt_merge(&a, &m, &b, &n).expect("disjoint products of distinct primes"))
}

fn center(residue: BigInt, modulus: &BigInt) -> BigInt {
    if &residue + &residue > *modulus {
        residue - modulus
    } else {
        residue
    }
}

#[cfg(test)]
mod tests;
