//! Clear each equation once, including all its right-hand sides.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Cancelled, check_cancelled};

use super::{DenseMatrix, IntegerRref, determinant, nullspace_integer, rref, solve_integer};
use crate::RationalField;
use crate::integer_lcm;
use crate::linear::exact_field::{ExactFieldRref, FieldError, MatrixField, UncertifiedRational};

type MatrixResult<T> = Result<T, FieldError<UncertifiedRational>>;

impl MatrixField<BigRational> for RationalField {
    fn rank(&self, a: &DenseMatrix<BigRational>) -> MatrixResult<usize> {
        Ok(certified_rref(a)?.pivots.len())
    }

    fn rref(&self, a: &DenseMatrix<BigRational>) -> MatrixResult<ExactFieldRref<BigRational>> {
        let reduced = certified_rref(a)?;
        let mut matrix = DenseMatrix::from_fn(a.rows(), a.cols(), |_, _| BigRational::zero())?;
        for (i, j, x) in reduced.entries {
            check_cancelled()?;
            matrix[(i, j)] = x;
        }
        Ok(ExactFieldRref {
            matrix,
            pivots: reduced.pivots,
        })
    }

    fn nullspace(&self, a: &DenseMatrix<BigRational>) -> MatrixResult<Vec<Vec<BigRational>>> {
        nullspace_rational(a)?.ok_or(FieldError::Arithmetic(UncertifiedRational))
    }

    fn determinant(&self, a: &DenseMatrix<BigRational>) -> MatrixResult<Option<BigRational>> {
        check_cancelled()?;
        if a.rows() != a.cols() {
            return Ok(None);
        }
        determinant_rational(a)?
            .map(Some)
            .ok_or(FieldError::Arithmetic(UncertifiedRational))
    }

    fn solve(
        &self,
        a: &DenseMatrix<BigRational>,
        rhs: &DenseMatrix<BigRational>,
    ) -> MatrixResult<Option<DenseMatrix<BigRational>>> {
        check_cancelled()?;
        Ok(solve_rational(a, rhs)?)
    }

    fn inverse(
        &self,
        a: &DenseMatrix<BigRational>,
    ) -> MatrixResult<Option<DenseMatrix<BigRational>>> {
        check_cancelled()?;
        Ok(inverse_rational(a)?)
    }
}

fn certified_rref(a: &DenseMatrix<BigRational>) -> MatrixResult<IntegerRref> {
    rref_rational(a)?.ok_or(FieldError::Arithmetic(UncertifiedRational))
}

/// Exact rational determinant, undoing the product of the row scales.
pub fn determinant_rational(
    a: &DenseMatrix<BigRational>,
) -> Result<Option<BigRational>, Cancelled> {
    if a.rows() != a.cols() {
        return Ok(None);
    }
    let Some(system) = clear_rows(a, None)? else {
        return Ok(None);
    };
    Ok(determinant(&system.a)?
        .map(|value| BigRational::new(value, system.scales.into_iter().product())))
}

/// Reduced row echelon form over the rationals.
pub fn rref_rational(a: &DenseMatrix<BigRational>) -> Result<Option<IntegerRref>, Cancelled> {
    let Some(system) = clear_rows(a, None)? else {
        return Ok(None);
    };
    rref(&system.a)
}

/// Certified solution of `A X = B` for square, nonsingular `A`.
pub fn solve_rational(
    a: &DenseMatrix<BigRational>,
    rhs: &DenseMatrix<BigRational>,
) -> Result<Option<DenseMatrix<BigRational>>, Cancelled> {
    if a.rows() != a.cols() || rhs.rows() != a.rows() {
        return Ok(None);
    }
    let Some(system) = clear_rows(a, Some(rhs))? else {
        return Ok(None);
    };
    solve_integer(&system.a, &system.b)
}

/// Two-sided inverse if it exists.
pub fn inverse_rational(
    a: &DenseMatrix<BigRational>,
) -> Result<Option<DenseMatrix<BigRational>>, Cancelled> {
    if a.rows() != a.cols() {
        return Ok(None);
    }
    let Some(system) = clear_rows(a, None)? else {
        return Ok(None);
    };
    let b = DenseMatrix::from_fn(a.rows(), a.cols(), |i, j| {
        if i == j {
            system.scales[i].clone()
        } else {
            BigInt::zero()
        }
    })
    .expect("same shape");
    solve_integer(&system.a, &b)
}

/// Basis of the right kernel in increasing free-column order.
pub fn nullspace_rational(
    a: &DenseMatrix<BigRational>,
) -> Result<Option<Vec<Vec<BigRational>>>, Cancelled> {
    let Some(system) = clear_rows(a, None)? else {
        return Ok(None);
    };
    nullspace_integer(&system.a)
}

struct IntegerSystem {
    a: DenseMatrix<BigInt>,
    b: DenseMatrix<BigInt>,
    scales: Vec<BigInt>,
}

fn clear_rows(
    a: &DenseMatrix<BigRational>,
    rhs: Option<&DenseMatrix<BigRational>>,
) -> Result<Option<IntegerSystem>, Cancelled> {
    check_cancelled()?;
    let cols = rhs.map_or(0, DenseMatrix::cols);
    let mut scales = Vec::new();
    let mut left = Vec::with_capacity(a.as_slice().len());
    let mut right = Vec::with_capacity(rhs.map_or(0, |b| b.as_slice().len()));
    if a.cols() != 0 || cols != 0 {
        for i in 0..a.rows() {
            check_cancelled()?;
            let row = &a.as_slice()[i * a.cols()..(i + 1) * a.cols()];
            let b = rhs.map_or(&[][..], |b| &b.as_slice()[i * cols..(i + 1) * cols]);
            let mut d = BigInt::one();
            for x in row.iter().chain(b) {
                if x.denom().is_zero() {
                    return Ok(None);
                }
                if !x.denom().is_one() {
                    d = integer_lcm(&d, x.denom());
                }
            }
            let scale = |x: &BigRational| x.numer() * (&d / x.denom());
            left.extend(row.iter().map(scale));
            right.extend(b.iter().map(scale));
            scales.push(d);
        }
    }
    let a = DenseMatrix::new(a.rows(), a.cols(), left).expect("same shape");
    let b = DenseMatrix::new(a.rows(), cols, right).expect("same shape");
    Ok(Some(IntegerSystem { a, b, scales }))
}
