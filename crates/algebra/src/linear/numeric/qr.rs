//! Column-equilibrated Householder QR. Reflectors and R share transposed storage.

use super::{
    DenseMatrix, MatrixView, NumericDecompositionError as Error, Scalar, dot, norm, validate,
};

/// Compact `A = Q R` with `min(m,n)` orthonormal columns in `Q`.
#[derive(Clone, Debug)]
pub struct HouseholderQr<T> {
    columns: DenseMatrix<T>,
    tau: Vec<f64>,
    lengths: Vec<f64>,
}

/// Factor a rectangular matrix, including wide and rank-deficient inputs.
pub fn householder_qr<T: Scalar>(matrix: MatrixView<'_, T>) -> Result<HouseholderQr<T>, Error> {
    symrs_core::check_cancelled()?;
    let columns = DenseMatrix::from_fn(matrix.cols(), matrix.rows(), |j, i| matrix[(i, j)])?;
    HouseholderQr::from_columns(columns)
}

/// Minimize `‖A x − b‖₂` for a full-column-rank matrix without forming `A* A`.
pub fn least_squares<T: Scalar>(matrix: MatrixView<'_, T>, rhs: &[T]) -> Result<Vec<T>, Error> {
    householder_qr(matrix)?.least_squares(rhs)
}

impl<T: Scalar> HouseholderQr<T> {
    /// Consume `Aᵀ` (not `A*`), so each column is contiguous and can be
    /// overwritten by its reflector and the corresponding column of `R`.
    pub fn from_columns(mut columns: DenseMatrix<T>) -> Result<Self, Error> {
        symrs_core::check_cancelled()?;
        let rows = columns.cols();
        let count = rows.min(columns.rows());
        let mut lengths = Vec::new();
        let mut tau = Vec::with_capacity(count);
        if rows != 0 {
            let mut view = columns.view_mut();
            for (j, column) in view.as_mut_slice().chunks_exact_mut(rows).enumerate() {
                symrs_core::check_cancelled()?;
                if let Some(row) = column.iter().position(|x| !x.is_finite()) {
                    return Err(Error::NonFiniteInput { row, col: j });
                }
                let length = norm(column);
                if !length.is_finite() {
                    return Err(Error::NonFiniteFactor);
                }
                lengths.push(length);
                if length > 0.0 {
                    for entry in column {
                        *entry = *entry / length;
                    }
                }
            }
            for i in 0..count {
                symrs_core::check_cancelled()?;
                let (done, rest) = view.as_mut_slice().split_at_mut((i + 1) * rows);
                let reflector = &mut done[i * rows + i..];
                let t = make_reflector(reflector);
                tau.push(t);
                for next in rest.chunks_exact_mut(rows) {
                    reflect(reflector, t, &mut next[i..]);
                }
            }
        }
        Ok(Self {
            columns,
            tau,
            lengths,
        })
    }

    /// Materialize the thin orthonormal factor.
    pub fn q(&self) -> Result<DenseMatrix<T>, Error> {
        let rows = self.columns.cols();
        let mut qt = DenseMatrix::from_fn(self.tau.len(), rows, |i, j| {
            if i == j { T::from(1.) } else { T::default() }
        })?;
        for column in qt.view_mut().as_mut_slice().chunks_exact_mut(rows.max(1)) {
            self.apply_q(column)?;
        }
        Ok(qt.transpose())
    }

    /// Materialize the upper trapezoidal factor in the original column units.
    pub fn r(&self) -> Result<DenseMatrix<T>, Error> {
        symrs_core::check_cancelled()?;
        let r = DenseMatrix::from_fn(self.tau.len(), self.columns.rows(), |i, j| {
            if i <= j {
                self.columns[(j, i)] * self.lengths[j]
            } else {
                T::default()
            }
        })?;
        finite(r.as_slice())?;
        Ok(r)
    }

    /// Least-squares solution, rejecting wide or numerically dependent columns.
    pub fn least_squares(&self, rhs: &[T]) -> Result<Vec<T>, Error> {
        self.validate_rhs(rhs, self.columns.cols())?;
        let mut work = rhs.to_vec();
        for (i, &tau) in self.tau.iter().enumerate() {
            symrs_core::check_cancelled()?;
            reflect(&self.column(i)[i..], tau, &mut work[i..]);
        }
        work.truncate(self.tau.len());
        self.back_substitute(&mut work)?;
        Ok(work)
    }

    /// Solve `A* A y = b`, returning both `y` and `A y`. The image is
    /// evaluated via `Q` to avoid cancellation in ill-conditioned systems.
    pub fn solve_gram(&self, rhs: &[T]) -> Result<(Vec<T>, Vec<T>), Error> {
        self.validate_rhs(rhs, self.columns.rows())?;
        let mut image =
            DenseMatrix::from_fn(self.columns.cols(), 1, |_, _| T::default())?.into_entries();
        for (i, &b) in rhs.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let column = self.column(i);
            image[i] = (b / self.lengths[i] - dot(&column[..i], &image[..i])) / column[i].conj();
        }
        let mut y = image[..rhs.len()].to_vec();
        self.back_substitute(&mut y)?;
        self.apply_q(&mut image)?;
        Ok((y, image))
    }

    fn validate_rhs(&self, rhs: &[T], expected: usize) -> Result<(), Error> {
        if rhs.len() != expected || self.columns.rows() > self.columns.cols() {
            return Err(Error::DimensionMismatch);
        }
        validate(MatrixView::new(expected, 1, rhs)?)?;
        let threshold = f64::EPSILON * self.columns.cols() as f64;
        if (0..self.tau.len()).any(|i| self.columns[(i, i)].abs() <= threshold) {
            return Err(Error::Singular);
        }
        Ok(())
    }

    fn back_substitute(&self, y: &mut [T]) -> Result<(), Error> {
        for i in (0..y.len()).rev() {
            symrs_core::check_cancelled()?;
            let column = self.column(i);
            let value = y[i] / column[i];
            for (prev, &r) in y[..i].iter_mut().zip(column) {
                *prev = prev.subtract_product(value, r);
            }
            y[i] = value / self.lengths[i];
        }
        finite(y)
    }

    fn apply_q(&self, vector: &mut [T]) -> Result<(), Error> {
        for (i, &tau) in self.tau.iter().enumerate().rev() {
            symrs_core::check_cancelled()?;
            reflect(&self.column(i)[i..], tau, &mut vector[i..]);
        }
        finite(vector)
    }

    fn column(&self, index: usize) -> &[T] {
        let rows = self.columns.cols();
        &self.columns.as_slice()[index * rows..(index + 1) * rows]
    }
}

fn make_reflector<T: Scalar>(x: &mut [T]) -> f64 {
    if x[1..].iter().all(|&v| v == T::default()) {
        return 0.;
    }
    let length = norm(x);
    let lead = x[0].abs();
    let phase = if lead == 0. { T::from(1.) } else { x[0] / lead };
    let tau = 1. + lead / length;
    for entry in &mut x[1..] {
        *entry = (*entry / length) * phase.conj() / tau;
    }
    x[0] = -phase * length;
    tau
}

fn reflect<T: Scalar>(reflector: &[T], tau: f64, vector: &mut [T]) {
    if tau == 0. {
        return;
    }
    let amount = (vector[0] + dot(&reflector[1..], &vector[1..])) * tau;
    vector[0] = vector[0] - amount;
    for (x, &v) in vector[1..].iter_mut().zip(&reflector[1..]) {
        *x = x.subtract_product(amount, v);
    }
}

fn finite<T: Scalar>(values: &[T]) -> Result<(), Error> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::NonFiniteFactor)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Complex64 as C;
    use super::*;

    #[test]
    fn qr_resolves_columns_that_round_to_a_singular_normal_matrix() {
        let a = MatrixView::new(2, 2, &[1., 1., 0., 1e-10]).unwrap();
        let qr = householder_qr(a).unwrap();
        let (y, image) = qr.solve_gram(&[0., 1e-10]).unwrap();
        assert!((y[1] * 1e-10 - 1.).abs() < 1e-14);
        assert!(image[0].abs() < 1e-14 && (image[1] - 1.).abs() < 1e-14);
        let bad = MatrixView::new(2, 2, &[1., f64::INFINITY, 0., 1.]).unwrap();
        assert!(matches!(
            householder_qr(bad),
            Err(Error::NonFiniteInput { row: 0, col: 1 })
        ));
    }

    #[test]
    fn complex_qr_reconstructs_and_solves_gram() {
        let a = DenseMatrix::new(
            3,
            2,
            vec![
                C::new(1., 1.),
                C::from(2.),
                C::new(0., 2.),
                C::from(1.),
                C::from(-1.),
                C::new(0., 1.),
            ],
        )
        .unwrap();
        let qr = householder_qr(a.view()).unwrap();
        let (q, r) = (qr.q().unwrap(), qr.r().unwrap());
        let qt = q.transpose();
        assert!(dot(&qt.as_slice()[..3], &qt.as_slice()[3..]).abs() < 1e-14);
        for i in 0..3 {
            for j in 0..2 {
                assert!((q[(i, 0)] * r[(0, j)] + q[(i, 1)] * r[(1, j)] - a[(i, j)]).abs() < 1e-14);
            }
        }
        let rhs = [C::new(0., 1.), C::from(3.)];
        let (y, image) = qr.solve_gram(&rhs).unwrap();
        for (i, &v) in image.iter().enumerate() {
            assert!((a[(i, 0)] * y[0] + a[(i, 1)] * y[1] - v).abs() < 1e-14);
        }
        for (column, b) in a.transpose().as_slice().as_chunks::<3>().0.iter().zip(rhs) {
            assert!((dot(column, &image) - b).abs() < 1e-14);
        }
        let fit = qr.least_squares(&image).unwrap();
        assert!(fit.iter().zip(y).all(|(&x, v)| (x - v).abs() < 1e-14));
    }

    #[test]
    fn least_squares_residual_scaling_and_dependent_columns() {
        let a = MatrixView::new(3, 2, &[1e200, 0., 0., 1e-200, 1e200, 0.]).unwrap();
        let x = least_squares(a, &[2., 4., 6.]).unwrap();
        assert!((x[0] * 1e200 - 4.).abs() < 1e-13 && (x[1] * 1e-200 - 4.).abs() < 1e-13);
        let a = MatrixView::new(2, 2, &[1., 2., 3., 6.]).unwrap();
        assert_eq!(least_squares(a, &[1., 2.]), Err(Error::Singular));
        let a = MatrixView::new(1, 2, &[2., 3.]).unwrap();
        let qr = householder_qr(a).unwrap();
        assert_eq!(qr.r().unwrap().as_slice(), a.as_slice());
        assert_eq!(qr.least_squares(&[1.]), Err(Error::DimensionMismatch));
    }

    #[test]
    fn empty_gram_keeps_image_dimension() {
        let qr = householder_qr(MatrixView::<f64>::new(6, 0, &[]).unwrap()).unwrap();
        assert_eq!(qr.solve_gram(&[]).unwrap(), (vec![], vec![0.; 6]));
    }
}
