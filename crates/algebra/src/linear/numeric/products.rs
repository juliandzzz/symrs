//! Dense vector and matrix operations for real and complex scalars.

use super::{
    MatrixView, MatrixViewMut, NumericDecompositionError as Error, Scalar, validate,
    validate_square,
};

/// Hermitian inner product `a* b`.
///
/// # Panics
/// Panics if the input lengths differ.
pub fn dot<T: Scalar>(a: &[T], b: &[T]) -> T {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(T::default(), |sum, (&x, &y)| sum + x.conj() * y)
}

/// Euclidean vector norm (Frobenius norm for flattened matrices).
pub fn norm<T: Scalar>(values: &[T]) -> f64 {
    values.iter().fold(0.0, |length, x| length.hypot(x.abs()))
}

/// Accumulate `y += alpha x`.
///
/// # Panics
/// Panics if the input lengths differ.
pub fn axpy<T: Scalar>(y: &mut [T], alpha: T, x: &[T]) {
    assert_eq!(y.len(), x.len());
    for (out, &entry) in y.iter_mut().zip(x) {
        *out = out.subtract_product(-alpha, entry);
    }
}

/// Overwrite a square matrix with `(A + A*) / 2`.
pub fn hermitian_part_in_place<T: Scalar>(mut a: MatrixViewMut<'_, T>) -> Result<(), Error> {
    let n = validate_square(a.as_view())?;
    for i in 0..n {
        symrs_core::check_cancelled()?;
        a[(i, i)] = T::from(a[(i, i)].real());
        for j in 0..i {
            let average = a[(i, j)] * 0.5 + a[(j, i)].conj() * 0.5;
            a[(i, j)] = average;
            a[(j, i)] = average.conj();
        }
    }
    Ok(())
}

/// Overwrite a caller-owned buffer with `A B`, skipping zero coefficients.
pub fn multiply_into<T: Scalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    mut out: MatrixViewMut<'_, T>,
) -> Result<(), Error> {
    if a.cols() != b.rows() || out.rows() != a.rows() || out.cols() != b.cols() {
        return Err(Error::DimensionMismatch);
    }
    validate(a)?;
    validate(b)?;
    let width = out.cols();
    out.as_mut_slice().fill(T::default());
    if width == 0 || a.cols() == 0 {
        return Ok(());
    }
    for (row, target) in a
        .as_slice()
        .chunks_exact(a.cols())
        .zip(out.as_mut_slice().chunks_exact_mut(width))
    {
        symrs_core::check_cancelled()?;
        for (&scale, source) in row.iter().zip(b.as_slice().chunks_exact(width)) {
            if scale != T::default() {
                axpy(target, scale, source);
            }
        }
        if target.iter().any(|entry| !entry.is_finite()) {
            return Err(Error::NonFiniteFactor);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::Complex64 as C;
    use super::*;

    #[test]
    fn overwrite_rectangular_product_and_project_hermitian() {
        let left = MatrixView::new(2, 1, &[1., 2.]).unwrap();
        let right = MatrixView::new(1, 2, &[3., 4.]).unwrap();
        let mut output = [f64::NAN; 4];
        multiply_into(left, right, MatrixViewMut::new(2, 2, &mut output).unwrap()).unwrap();
        assert_eq!(output, [3., 4., 6., 8.]);
        let mut a = [C::new(1., 2.), C::new(3., 4.), C::new(1., 2.), C::default()];
        hermitian_part_in_place(MatrixViewMut::new(2, 2, &mut a).unwrap()).unwrap();
        assert_eq!(
            a,
            [C::from(1.), C::new(2., 1.), C::new(2., -1.), C::default()]
        );
    }
}
