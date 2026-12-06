use std::ops::{Index, IndexMut};

#[derive(Clone, Debug)]
pub(super) struct Matrix {
    n: usize,
    data: Vec<f64>,
}

/// Independent upper-triangular coordinates of a symmetric coefficient matrix.
#[derive(Debug)]
pub(super) struct Coefficients(pub(super) Vec<(usize, usize, f64)>);

/// Lower-triangular Cholesky factor of a symmetric positive definite matrix.
pub(super) struct Cholesky(Matrix);

impl Matrix {
    pub(super) fn zero(n: usize) -> Self {
        Self {
            n,
            data: vec![0.0; n * n],
        }
    }

    pub(super) fn eye(n: usize, value: f64) -> Self {
        let mut matrix = Self::zero(n);
        for i in 0..n {
            matrix[(i, i)] = value;
        }
        matrix
    }

    pub(super) fn symmetric(n: usize, data: &[f64]) -> Option<Self> {
        if data.len() != n * n || data.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let matrix = Self {
            n,
            data: data.to_vec(),
        };
        (0..n)
            .all(|row| (0..row).all(|col| matrix[(row, col)] == matrix[(col, row)]))
            .then_some(matrix)
    }

    pub(super) fn order(&self) -> usize {
        self.n
    }

    pub(super) fn into_data(self) -> Vec<f64> {
        self.data
    }

    pub(super) fn from_data(n: usize, data: Vec<f64>) -> Self {
        Self { n, data }
    }

    pub(super) fn transpose(&self) -> Self {
        let mut out = Self::zero(self.n);
        for row in 0..self.n {
            for col in 0..self.n {
                out[(col, row)] = self[(row, col)];
            }
        }
        out
    }

    pub(super) fn symmetric_part(&mut self) {
        for i in 0..self.n {
            for j in 0..i {
                let average = 0.5 * (self[(i, j)] + self[(j, i)]);
                self[(i, j)] = average;
                self[(j, i)] = average;
            }
        }
    }

    pub(super) fn frobenius_norm(&self) -> f64 {
        norm(&self.data)
    }

    pub(super) fn dot(&self, rhs: &Self) -> f64 {
        self.data.iter().zip(&rhs.data).map(|(a, b)| a * b).sum()
    }

    pub(super) fn axpy(&mut self, alpha: f64, other: &Self) {
        for (lhs, rhs) in self.data.iter_mut().zip(&other.data) {
            *lhs = rhs.mul_add(alpha, *lhs);
        }
    }

    pub(super) fn mul(&self, other: &Self) -> Self {
        let mut out = Self::zero(self.n);
        for i in 0..self.n {
            for k in 0..self.n {
                for j in 0..self.n {
                    out[(i, j)] += self[(i, k)] * other[(k, j)];
                }
            }
        }
        out
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;
    fn index(&self, (row, col): (usize, usize)) -> &f64 {
        &self.data[row * self.n + col]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut f64 {
        &mut self.data[row * self.n + col]
    }
}

impl Coefficients {
    pub(super) fn from_matrix(matrix: &Matrix) -> Self {
        let n = matrix.order();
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

    /// Compute Lᵀ A R from the rank-one terms of a sparse symmetric A.
    pub(super) fn sandwich(&self, left: &Matrix, right: &Matrix) -> Matrix {
        let n = left.order();
        if self.0.len() > n {
            let mut dense = Matrix::zero(n);
            self.accumulate(1.0, &mut dense);
            return left.transpose().mul(&dense).mul(right);
        }
        let mut image = Matrix::zero(n);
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
        image
    }
}

impl Cholesky {
    pub(super) fn factor(mut matrix: Matrix) -> Option<Self> {
        for i in 0..matrix.n {
            for j in 0..=i {
                let mut value = matrix[(i, j)];
                for k in 0..j {
                    value = (-matrix[(i, k)]).mul_add(matrix[(j, k)], value);
                }
                if i == j {
                    if value <= 0.0 || !value.is_finite() {
                        return None;
                    }
                    matrix[(i, j)] = value.sqrt();
                } else {
                    matrix[(i, j)] = value / matrix[(j, j)];
                }
            }
        }
        Some(Self(matrix))
    }

    pub(super) fn lower(&self) -> Matrix {
        let n = self.0.n;
        let mut out = Matrix::zero(n);
        for i in 0..n {
            for j in 0..=i {
                out[(i, j)] = self.0[(i, j)];
            }
        }
        out
    }

    pub(super) fn inverse_transposed(&self) -> Matrix {
        let n = self.0.n;
        let mut out = Matrix::zero(n);
        for col in 0..n {
            out[(col, col)] = self.0[(col, col)].recip();
            for row in (0..col).rev() {
                let tail: f64 = (row + 1..=col)
                    .map(|k| self.0[(k, row)] * out[(k, col)])
                    .sum();
                out[(row, col)] = -tail / self.0[(row, row)];
            }
        }
        out
    }
}

pub(super) fn norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |acc, value| acc.hypot(*value))
}
