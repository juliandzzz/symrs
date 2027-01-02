//! Sparse symmetric equality operators in the dense SDP coordinate system.

use symrs_algebra::linear::numeric::{NumericDecompositionError, multiply_into};
use symrs_algebra::linear::{DenseMatrix, MatrixView};

pub(super) type Matrix = DenseMatrix<f64>;

/// Independent upper-triangular coordinates of a symmetric coefficient matrix.
#[derive(Debug)]
pub(super) struct Coefficients(pub(super) Vec<(usize, usize, f64)>);

pub(super) fn scaled_identity(n: usize, value: f64) -> Matrix {
    Matrix::from_fn(n, n, |i, j| if i == j { value } else { 0.0 }).expect("validated SDP dimension")
}

pub(super) fn symmetric(n: usize, data: &[f64]) -> Option<Matrix> {
    let matrix = MatrixView::new(n, n, data).ok()?;
    if data.iter().any(|entry| !entry.is_finite())
        || (0..n).any(|i| (0..i).any(|j| matrix[(i, j)] != matrix[(j, i)]))
    {
        return None;
    }
    Matrix::new(n, n, data.to_vec()).ok()
}

impl Coefficients {
    pub(super) fn from_matrix(matrix: &Matrix) -> Self {
        let n = matrix.rows();
        Self(
            (0..n)
                .flat_map(|i| {
                    (i..n).filter_map(move |j| {
                        let value = matrix[(i, j)];
                        (value != 0.0).then_some((i, j, value))
                    })
                })
                .collect(),
        )
    }

    pub(super) fn apply(&self, matrix: &Matrix) -> f64 {
        self.0
            .iter()
            .map(|&(i, j, v)| {
                v * if i == j {
                    matrix[(i, j)]
                } else {
                    matrix[(i, j)] + matrix[(j, i)]
                }
            })
            .sum()
    }

    pub(super) fn accumulate(&self, alpha: f64, matrix: &mut Matrix) {
        for &(i, j, v) in &self.0 {
            matrix[(i, j)] += alpha * v;
            if i != j {
                matrix[(j, i)] += alpha * v;
            }
        }
    }

    pub(super) fn sandwich(
        &self,
        left: &Matrix,
        right: &Matrix,
    ) -> Result<Matrix, NumericDecompositionError> {
        let n = left.rows();
        let mut image = scaled_identity(n, 0.0);
        if self.0.len() > n {
            self.accumulate(1.0, &mut image);
            let mut work = scaled_identity(n, 0.0);
            multiply_into(left.transpose().view(), image.view(), work.view_mut())?;
            multiply_into(work.view(), right.view(), image.view_mut())?;
            return Ok(image);
        }
        for &(i, j, w) in &self.0 {
            for r in 0..n {
                for c in 0..n {
                    let upper = left[(i, r)] * right[(j, c)];
                    let lower = if i == j {
                        0.0
                    } else {
                        left[(j, r)] * right[(i, c)]
                    };
                    image[(r, c)] += w * (upper + lower);
                }
            }
        }
        Ok(image)
    }
}
