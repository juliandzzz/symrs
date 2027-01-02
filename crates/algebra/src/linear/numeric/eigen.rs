//! Cyclic Jacobi diagonalization for real symmetric and complex Hermitian matrices.

use super::{
    DenseMatrix, MatrixViewMut, NumericDecompositionError as Error, Scalar, validate_square,
};

/// Orthonormal eigensystem of a Hermitian matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct HermitianEigen<T> {
    /// Real eigenvalues in ascending order, repeated according to multiplicity.
    pub values: Vec<f64>,
    /// Column `j` belongs to `values[j]`.
    pub vectors: DenseMatrix<T>,
}

/// Unitary plane rotation annihilating the off-diagonal of a Hermitian 2×2 block.
#[derive(Clone, Copy, Debug)]
struct JacobiRotation<T> {
    cosine: f64,
    sine: T,
    shift: f64,
}

impl<T: Scalar> HermitianEigen<T> {
    /// Diagonalizes a real symmetric or complex Hermitian matrix to machine precision.
    /// The input is overwritten with the final Jacobi iterate before sorting.
    ///
    /// # Errors
    /// Rejects nonsquare, nonfinite or non-Hermitian input, nonfinite factors and cancellation.
    pub fn factor(matrix: MatrixViewMut<'_, T>) -> Result<Self, Error> {
        Self::factor_with_tolerance(matrix, 0.0)
    }

    /// As [`Self::factor`], but also skips entries of magnitude at most `tolerance`.
    /// This absolute cutoff applies to each off-diagonal entry, not a matrix norm.
    ///
    /// # Errors
    /// In addition to [`Self::factor`] errors, rejects negative or nonfinite tolerances.
    pub fn factor_with_tolerance(
        mut matrix: MatrixViewMut<'_, T>,
        tolerance: f64,
    ) -> Result<Self, Error> {
        let n = validate_square(matrix.as_view())?;
        if tolerance < 0.0 || !tolerance.is_finite() {
            return Err(Error::InvalidTolerance);
        }
        let mut scale = 0.0_f64;
        for i in 0..n {
            symrs_core::check_cancelled()?;
            for j in i..n {
                let entry = matrix[(i, j)];
                if entry != matrix[(j, i)].conj() {
                    return Err(Error::NotHermitian);
                }
                scale = scale.max(entry.abs());
            }
        }
        if !scale.is_finite() {
            return Err(Error::NonFiniteFactor);
        }
        // Only lift tiny matrices: dividing all inputs by their largest entry
        // would erase representable small eigenvalues of mixed-scale diagonals.
        let lift = scale > 0.0 && scale < f64::MIN_POSITIVE / f64::EPSILON;
        let cutoff = if lift {
            for x in matrix.as_mut_slice() {
                *x = *x / scale;
            }
            (tolerance / scale).max(f64::EPSILON)
        } else {
            tolerance.max(f64::EPSILON * scale)
        };
        let mut vectors = DenseMatrix::from_fn(n, n, |i, j| T::from(f64::from(i == j)))?;
        while sweep(&mut matrix, &mut vectors, cutoff)? {}
        if lift {
            for x in matrix.as_mut_slice() {
                *x = *x * scale;
            }
        }
        let mut values: Vec<_> = (0..n).map(|i| matrix[(i, i)].real()).collect();
        // At most n column swaps, without allocating a second eigenbasis.
        for i in 0..n {
            symrs_core::check_cancelled()?;
            let mut lowest = i;
            for j in i + 1..n {
                if values[j].total_cmp(&values[lowest]).is_lt() {
                    lowest = j;
                }
            }
            if lowest != i {
                values.swap(i, lowest);
                vectors.swap_cols(i, lowest);
            }
        }
        Ok(Self { values, vectors })
    }
}

/// Unitary polar factor `U V*` from a one-sided Jacobi SVD of a square
/// matrix. Works on the columns directly rather than forming `A* A` and
/// squaring the condition number. Rejects singular values at or below
/// `minimum` in the input units. The input serves as workspace.
pub fn polar_factor<T: Scalar>(
    mut a: MatrixViewMut<T>,
    minimum: f64,
) -> Result<DenseMatrix<T>, Error> {
    let n = validate_square(a.as_view())?;
    if !minimum.is_finite() || minimum < 0.0 {
        return Err(Error::InvalidTolerance);
    }
    let mut right = DenseMatrix::from_fn(n, n, |i, j| T::from(f64::from(i == j)))?;
    loop {
        let mut rotated = false;
        for p in 0..n {
            symrs_core::check_cancelled()?;
            for q in p + 1..n {
                let x = column_norm(&a, p, minimum)?;
                let y = column_norm(&a, q, minimum)?;
                let correlation = (0..n).fold(T::default(), |z, i| {
                    z + (a[(i, p)] / x).conj() * (a[(i, q)] / y)
                });
                if correlation.abs() <= 8.0 * f64::EPSILON * n as f64 {
                    continue;
                }
                let scale = x.max(y);
                let (x, y) = (x / scale, y / scale);
                let z = correlation * (x * y);
                if z == T::default() {
                    return Err(Error::Singular);
                }
                let rotation = JacobiRotation::new(x * x, y * y, z)?;
                for i in 0..n {
                    (a[(i, p)], a[(i, q)]) = rotation.mix(a[(i, p)], a[(i, q)]);
                    (right[(i, p)], right[(i, q)]) = rotation.mix(right[(i, p)], right[(i, q)]);
                }
                rotated = true;
            }
        }
        if !rotated {
            break;
        }
    }
    for j in 0..n {
        symrs_core::check_cancelled()?;
        let length = column_norm(&a, j, minimum)?;
        for i in 0..n {
            a[(i, j)] = a[(i, j)] / length;
        }
    }
    let mut polar = DenseMatrix::from_fn(n, n, |_, _| T::default())?;
    for i in 0..n {
        symrs_core::check_cancelled()?;
        let left = &a.as_slice()[i * n..(i + 1) * n];
        for (j, row) in right.as_slice().chunks_exact(n).enumerate() {
            polar[(i, j)] = super::dot(row, left);
        }
    }
    Ok(polar)
}

fn column_norm<T: Scalar>(a: &MatrixViewMut<T>, column: usize, minimum: f64) -> Result<f64, Error> {
    let length = (0..a.rows()).fold(0.0_f64, |norm, i| norm.hypot(a[(i, column)].abs()));
    if !length.is_finite() {
        return Err(Error::NonFiniteFactor);
    }
    // Each column norm bounds the smallest singular value from above.
    if length <= minimum {
        return Err(Error::Singular);
    }
    Ok(length)
}

impl<T: Scalar> JacobiRotation<T> {
    /// Rotation for diagonal entries `a`, `d` and upper-right entry `off`.
    /// A zero off-diagonal gives the identity.
    ///
    /// # Errors
    /// Returns an error if the block or off-diagonal magnitude is not finite.
    fn new(a: f64, d: f64, off: T) -> Result<Self, Error> {
        let magnitude = off.abs();
        if !a.is_finite() || !d.is_finite() || !magnitude.is_finite() {
            return Err(Error::NonFiniteFactor);
        }
        if magnitude == 0.0 {
            return Ok(Self {
                cosine: 1.0,
                sine: T::default(),
                shift: 0.0,
            });
        }
        // Form the half-gap without overflowing opposite large diagonals.
        // Normalize before adding the hypotenuse so the denominator also fits.
        let gap = if (d - a).is_finite() {
            (d - a) * 0.5
        } else {
            d * 0.5 - a * 0.5
        };
        let scale = gap.abs().max(magnitude);
        let x = gap / scale;
        let y = magnitude / scale;
        let tangent = (y / (x.abs() + x.hypot(y))).copysign(x);
        let cosine = tangent.hypot(1.0).recip();
        Ok(Self {
            cosine,
            sine: (off / magnitude) * (tangent * cosine),
            shift: tangent * magnitude,
        })
    }

    /// Right-multiplies two entries of a row by the rotation.
    #[must_use]
    fn mix(self, x: T, y: T) -> (T, T) {
        (
            x * self.cosine - self.sine.conj() * y,
            self.sine * x + y * self.cosine,
        )
    }
}

fn sweep<T: Scalar>(
    matrix: &mut MatrixViewMut<'_, T>,
    vectors: &mut DenseMatrix<T>,
    cutoff: f64,
) -> Result<bool, Error> {
    let n = vectors.rows();
    let mut rotated = false;
    for p in 0..n {
        symrs_core::check_cancelled()?;
        for q in p + 1..n {
            let off = matrix[(p, q)];
            if off.abs() <= cutoff {
                continue;
            }
            let a = matrix[(p, p)].real();
            let d = matrix[(q, q)].real();
            let rotation = JacobiRotation::new(a, d, off)?;
            let (left, right) = (a - rotation.shift, d + rotation.shift);
            if !left.is_finite() || !right.is_finite() {
                return Err(Error::NonFiniteFactor);
            }
            for i in 0..n {
                if i != p && i != q {
                    let (x, y) = rotation.mix(matrix[(i, p)], matrix[(i, q)]);
                    matrix[(i, p)] = x;
                    matrix[(i, q)] = y;
                    matrix[(p, i)] = x.conj();
                    matrix[(q, i)] = y.conj();
                }
                (vectors[(i, p)], vectors[(i, q)]) = rotation.mix(vectors[(i, p)], vectors[(i, q)]);
            }
            matrix[(p, p)] = T::from(left);
            matrix[(q, q)] = T::from(right);
            matrix[(p, q)] = T::default();
            matrix[(q, p)] = T::default();
            rotated = true;
        }
    }
    Ok(rotated)
}

#[cfg(test)]
mod tests {
    use super::super::Complex64;
    use super::*;
    use symrs_core::{CancellationToken, with_cancellation};

    fn check_basis<T: Scalar>(matrix: &DenseMatrix<T>, eigen: &HermitianEigen<T>) {
        let n = matrix.rows();
        let v = &eigen.vectors;
        assert!(eigen.values.windows(2).all(|pair| pair[0] <= pair[1]));
        for i in 0..n {
            for j in 0..n {
                let av = (0..n).fold(T::default(), |sum, k| sum + matrix[(i, k)] * v[(k, j)]);
                let inner = (0..n).fold(T::default(), |sum, k| sum + v[(k, i)].conj() * v[(k, j)]);
                assert!((av - v[(i, j)] * eigen.values[j]).abs() < 1e-11);
                assert!((inner - T::from(f64::from(i == j))).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn polar_factor_uses_absolute_singular_value_threshold() {
        for scale in [1e-250, 1., 1e250] {
            let mut a =
                DenseMatrix::new(2, 2, vec![-scale, -3. * scale, 2. * scale, scale]).unwrap();
            let q = polar_factor(a.view_mut(), scale).unwrap();
            for (&x, y) in q.as_slice().iter().zip([0., -1., 1., 0.]) {
                assert!((x - y).abs() < 1e-14);
            }
        }
        let mut a = DenseMatrix::new(2, 2, vec![1., 0., 0., 0.25]).unwrap();
        assert_eq!(polar_factor(a.view_mut(), 0.25), Err(Error::Singular));
    }

    #[test]
    fn symmetric_and_hermitian_eigenpairs_are_sorted_and_orthonormal() {
        for n in [0, 1, 5, 33] {
            let real = DenseMatrix::from_fn(n, n, |i, j| ((i + j) as f64).cos()).unwrap();
            let complex = DenseMatrix::from_fn(n, n, |i, j| {
                Complex64::new(real[(i, j)], (i as f64 - j as f64).sin())
            })
            .unwrap();
            check_basis(
                &real,
                &HermitianEigen::factor(real.clone().view_mut()).unwrap(),
            );
            check_basis(
                &complex,
                &HermitianEigen::factor(complex.clone().view_mut()).unwrap(),
            );
        }
    }

    #[test]
    fn extreme_scales_keep_representable_eigenvalues() {
        for x in [f64::from_bits(1), 1e-250, 1e250, f64::MAX] {
            let mut a = DenseMatrix::new(2, 2, vec![0.0, x, x, 0.0]).unwrap();
            assert_eq!(
                HermitianEigen::factor(a.view_mut()).unwrap().values,
                [-x, x]
            );
        }
        let mut diagonal = DenseMatrix::new(2, 2, vec![1e300, 0.0, 0.0, 1e-300]).unwrap();
        assert_eq!(
            HermitianEigen::factor(diagonal.view_mut()).unwrap().values,
            [1e-300, 1e300]
        );
        let mut overflow = DenseMatrix::new(2, 2, vec![f64::MAX; 4]).unwrap();
        assert_eq!(
            HermitianEigen::factor(overflow.view_mut()).unwrap_err(),
            Error::NonFiniteFactor
        );
    }

    #[test]
    fn rejects_invalid_blocks_and_honors_cancellation() {
        let mut a = DenseMatrix::new(2, 2, vec![0.0, 1.0, -1.0, 0.0]).unwrap();
        assert_eq!(
            HermitianEigen::factor(a.view_mut()).unwrap_err(),
            Error::NotHermitian
        );
        let mut b = DenseMatrix::new(1, 1, vec![Complex64::new(0.0, 1.0)]).unwrap();
        assert_eq!(
            HermitianEigen::factor(b.view_mut()).unwrap_err(),
            Error::NotHermitian
        );
        a[(1, 0)] = 1.0;
        let token = CancellationToken::new();
        token.cancel();
        let result = with_cancellation(&token, || HermitianEigen::factor(a.view_mut()));
        assert!(matches!(result, Err(Error::Cancelled(_))));
    }
}
