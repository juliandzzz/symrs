//! Hermitian triangular factorizations and multiple-right-hand-side solves.

use super::{
    DenseMatrix, MatrixView, MatrixViewMut, NumericDecompositionError as Error, Scalar, validate,
    validate_square,
};

/// Lower triangular `L` with positive real diagonal such that `A = L L*`.
pub fn cholesky<T: Scalar>(matrix: MatrixView<'_, T>) -> Result<DenseMatrix<T>, Error> {
    let mut lower = DenseMatrix::new(matrix.rows(), matrix.cols(), matrix.as_slice().to_vec())?;
    cholesky_in_place(lower.view_mut())?;
    Ok(lower)
}

/// Overwrite a Hermitian positive definite matrix by its Cholesky factor.
/// The buffer may be partially overwritten on failure.
pub fn cholesky_in_place<T: Scalar>(matrix: MatrixViewMut<'_, T>) -> Result<(), Error> {
    factor(matrix, None)
}

/// Unpivoted `A = L diag(d) L*` for Hermitian matrices, with unit diagonal `L`.
/// Negative pivots are legal. A zero pivot with a nonzero remaining column
/// requires pivoting and returns `Singular`; a zero column needs no elimination.
pub fn ldl<T: Scalar>(matrix: MatrixView<'_, T>) -> Result<(DenseMatrix<T>, Vec<f64>), Error> {
    let mut lower = DenseMatrix::new(matrix.rows(), matrix.cols(), matrix.as_slice().to_vec())?;
    let mut diagonal = Vec::new();
    factor(lower.view_mut(), Some(&mut diagonal))?;
    Ok((lower, diagonal))
}

/// Solve `L X = B` in place, reading the lower triangle of `L`.
pub fn solve_lower_in_place<T: Scalar>(
    lower: MatrixView<'_, T>,
    mut rhs: MatrixViewMut<'_, T>,
) -> Result<(), Error> {
    validate_system(lower, rhs.as_view())?;
    substitute(lower, &mut rhs, false)
}

/// Solve `L L* X = B` in place with a precomputed Cholesky factor.
pub fn solve_cholesky_in_place<T: Scalar>(
    lower: MatrixView<'_, T>,
    mut rhs: MatrixViewMut<'_, T>,
) -> Result<(), Error> {
    validate_system(lower, rhs.as_view())?;
    substitute(lower, &mut rhs, false)?;
    substitute(lower, &mut rhs, true)
}

/// Return `(L*)⁻¹` for a nonsingular lower triangular matrix.
pub fn inverse_lower_adjoint<T: Scalar>(lower: MatrixView<'_, T>) -> Result<DenseMatrix<T>, Error> {
    let n = validate_square(lower)?;
    let mut inverse = DenseMatrix::from_fn(
        n,
        n,
        |i, j| if i == j { T::from(1.0) } else { T::default() },
    )?;
    substitute(lower, &mut inverse.view_mut(), true)?;
    Ok(inverse)
}

/// Largest fraction-to-boundary step up to one for a block-diagonal positive
/// definite cone. `matrix` and `direction` concatenate square row-major blocks.
/// Bisection resolves the returned step to the requested absolute tolerance.
pub fn positive_definite_step<T: Scalar>(
    blocks: &[usize],
    matrix: &[T],
    direction: &[T],
    fraction: f64,
    tolerance: f64,
) -> Result<f64, Error> {
    symrs_core::check_cancelled()?;
    if !(fraction > 0. && fraction <= 1. && tolerance > 0. && tolerance.is_finite()) {
        return Err(Error::InvalidTolerance);
    }
    let count = blocks
        .iter()
        .try_fold(0usize, |total, &n| total.checked_add(n.checked_mul(n)?));
    if count != Some(matrix.len()) || direction.len() != matrix.len() {
        return Err(Error::DimensionMismatch);
    }
    let size = blocks.iter().max().copied().unwrap_or(0);
    let mut scratch = vec![T::default(); size * size];
    let mut feasible = |step: f64| -> Result<bool, Error> {
        let mut start = 0;
        for &n in blocks {
            let end = start + n * n;
            let trial = &mut scratch[..n * n];
            trial.copy_from_slice(&matrix[start..end]);
            super::axpy(trial, T::from(step / fraction), &direction[start..end]);
            match cholesky_in_place(MatrixViewMut::new(n, n, trial)?) {
                Ok(()) => {}
                Err(Error::NotPositiveDefinite | Error::NonFiniteFactor) => return Ok(false),
                Err(error) => return Err(error),
            }
            start = end;
        }
        Ok(true)
    };
    if feasible(1.)? {
        return Ok(1.);
    }
    let (mut lo, mut hi) = (0., 1.);
    while hi - lo > tolerance {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if feasible(mid)? {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(lo)
}

fn factor<T: Scalar>(
    mut a: MatrixViewMut<'_, T>,
    mut diagonal: Option<&mut Vec<f64>>,
) -> Result<(), Error> {
    let n = validate_square(a.as_view())?;
    for i in 0..n {
        symrs_core::check_cancelled()?;
        if (0..=i).any(|j| a[(i, j)] != a[(j, i)].conj()) {
            return Err(Error::NotHermitian);
        }
    }
    for k in 0..n {
        symrs_core::check_cancelled()?;
        let pivot = a[(k, k)].real();
        if !pivot.is_finite() {
            return Err(Error::NonFiniteFactor);
        }
        let (divisor, weight) = if let Some(d) = diagonal.as_mut() {
            d.push(pivot);
            a[(k, k)] = T::from(1.0);
            (pivot, pivot)
        } else {
            if pivot <= 0.0 {
                return Err(Error::NotPositiveDefinite);
            }
            a[(k, k)] = T::from(pivot.sqrt());
            (pivot.sqrt(), 1.0)
        };
        for j in k + 1..n {
            a[(k, j)] = T::default();
        }
        if divisor == 0.0 {
            if (k + 1..n).any(|i| a[(i, k)] != T::default()) {
                return Err(Error::Singular);
            }
            continue;
        }
        for i in k + 1..n {
            let entry = a[(i, k)] / divisor;
            if !entry.is_finite() {
                return Err(Error::NonFiniteFactor);
            }
            a[(i, k)] = entry;
            for j in k + 1..=i {
                a[(i, j)] = a[(i, j)].subtract_product(entry * weight, a[(j, k)].conj());
            }
        }
    }
    Ok(())
}

fn validate_system<T: Scalar>(
    lower: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
) -> Result<(), Error> {
    if validate_square(lower)? != rhs.rows() {
        return Err(Error::DimensionMismatch);
    }
    validate(rhs)
}

fn substitute<T: Scalar>(
    lower: MatrixView<'_, T>,
    rhs: &mut MatrixViewMut<'_, T>,
    adjoint: bool,
) -> Result<(), Error> {
    let n = lower.rows();
    for step in 0..n {
        symrs_core::check_cancelled()?;
        let row = if adjoint { n - 1 - step } else { step };
        let pivot = lower[(row, row)];
        if pivot == T::default() {
            return Err(Error::Singular);
        }
        let previous = if adjoint { row + 1..n } else { 0..row };
        for k in previous {
            let coefficient = if adjoint {
                lower[(k, row)].conj()
            } else {
                lower[(row, k)]
            };
            for col in 0..rhs.cols() {
                rhs[(row, col)] = rhs[(row, col)].subtract_product(coefficient, rhs[(k, col)]);
            }
        }
        let divisor = if adjoint { pivot.conj() } else { pivot };
        for col in 0..rhs.cols() {
            let value = rhs[(row, col)] / divisor;
            if !value.is_finite() {
                return Err(Error::NonFiniteFactor);
            }
            rhs[(row, col)] = value;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::Complex64 as C;
    use super::*;

    #[test]
    fn block_cone_step_checks_sizes_and_uses_the_first_boundary() {
        let x = [1., 2., 0., 0., 1.];
        let dx = [-1., 0., 0., 0., -2.];
        let step = positive_definite_step(&[1, 2], &x, &dx, 0.9, 1e-12).unwrap();
        assert!(step < 0.45 && 0.45 - step <= 1e-12);
        assert_eq!(
            positive_definite_step(&[usize::MAX], &x, &dx, 1., 1e-12),
            Err(Error::DimensionMismatch)
        );
        assert_eq!(
            positive_definite_step(&[1, 2], &x, &dx, 1., 0.),
            Err(Error::InvalidTolerance)
        );
    }

    #[test]
    fn triangular_solve_checks_dimensions_and_nonfinite_data() {
        let lower = MatrixView::new(1, 1, &[2.]).unwrap();
        let mut rhs = [1., 2.];
        assert_eq!(
            solve_lower_in_place(lower, MatrixViewMut::new(2, 1, &mut rhs).unwrap()),
            Err(Error::DimensionMismatch)
        );
        assert_eq!(
            cholesky(MatrixView::new(1, 1, &[f64::NAN]).unwrap()),
            Err(Error::NonFiniteInput { row: 0, col: 0 })
        );
        assert!(matches!(
            symrs_core::with_timeout(std::time::Duration::ZERO, || ldl(lower)),
            Err(Error::Cancelled(_))
        ));
    }

    #[test]
    fn hermitian_factors_and_multiple_rhs() {
        let a = DenseMatrix::new(
            2,
            2,
            vec![C::from(4.), C::new(2., -2.), C::new(2., 2.), C::from(11.)],
        )
        .unwrap();
        let lower = cholesky(a.view()).unwrap();
        assert_eq!(
            lower.as_slice(),
            &[C::from(2.), C::default(), C::new(1., 1.), C::from(3.)]
        );
        let mut rhs = a.clone();
        solve_cholesky_in_place(lower.view(), rhs.view_mut()).unwrap();
        assert_eq!(
            rhs.as_slice(),
            &[C::from(1.), C::default(), C::default(), C::from(1.)]
        );
        let inverse = inverse_lower_adjoint(lower.view()).unwrap();
        assert!((inverse[(0, 1)] - C::new(-1., 1.) / 6.).abs() < 1e-14);
        let (unit, d) = ldl(a.view()).unwrap();
        assert_eq!(d, [4., 9.]);
        assert_eq!(unit[(1, 0)], C::new(0.5, 0.5));
    }

    #[test]
    fn ldl_allows_negative_and_structural_zero_pivots() {
        let a = MatrixView::new(2, 2, &[-2., 4., 4., -8.]).unwrap();
        assert_eq!(cholesky(a), Err(Error::NotPositiveDefinite));
        let (l, d) = ldl(a).unwrap();
        assert_eq!(d, [-2., 0.]);
        assert_eq!(l.as_slice(), &[1., 0., -2., 1.]);
        assert_eq!(
            ldl(MatrixView::new(2, 2, &[0., 1., 1., 0.]).unwrap()),
            Err(Error::Singular)
        );
        assert_eq!(
            cholesky(MatrixView::new(2, 2, &[1., 0., 1., 1.]).unwrap()),
            Err(Error::NotHermitian)
        );
    }
}
