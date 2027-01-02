use std::ops::{Index, IndexMut};

use symrs_algebra::linear::{
    DenseMatrix, MatrixViewMut,
    numeric::{NumericDecompositionError, multiply_into},
};

use super::{Complex64, DiscreteTopologyError};

#[derive(Debug)]
pub(super) struct Matrix(DenseMatrix<Complex64>);

impl Matrix {
    pub(super) fn try_square(
        size: usize,
        mut entry: impl FnMut(usize, usize) -> Complex64,
    ) -> Result<Self, DiscreteTopologyError> {
        let length = size
            .checked_mul(size)
            .filter(|_| size > 0)
            .ok_or(DiscreteTopologyError::InvalidDimension(size))?;
        let mut data = Vec::new();
        data.try_reserve_exact(length)
            .map_err(|_| DiscreteTopologyError::InvalidDimension(size))?;
        data.resize(length, Complex64::default());
        for col in 0..size {
            for row in 0..size {
                let z = entry(row, col);
                if !z.is_finite() {
                    return Err(DiscreteTopologyError::NonFiniteEntry { row, column: col });
                }
                data[row * size + col] = z;
            }
        }
        DenseMatrix::new(size, size, data)
            .map(Self)
            .map_err(|_| DiscreteTopologyError::InvalidDimension(size))
    }

    pub(super) fn from_fn(
        rows: usize,
        columns: usize,
        entry: impl FnMut(usize, usize) -> Complex64,
    ) -> Self {
        Self(
            DenseMatrix::from_fn(rows, columns, entry)
                .expect("frame dimensions fit the validated Bloch matrix"),
        )
    }

    pub(super) fn identity(size: usize) -> Self {
        Self::from_fn(size, size, |i, j| f64::from(i == j).into())
    }

    pub(super) fn shape(&self) -> (usize, usize) {
        (self.0.rows(), self.0.cols())
    }

    pub(super) fn view_mut(&mut self) -> MatrixViewMut<'_, Complex64> {
        self.0.view_mut()
    }

    pub(super) fn gram_entry(&self, other: &Self, col: usize, other_col: usize) -> Complex64 {
        (0..self.0.rows()).fold(Complex64::default(), |sum, row| {
            sum + self[(row, col)].conj() * other[(row, other_col)]
        })
    }

    pub(super) fn adjoint_mul(&self, rhs: &Self) -> Self {
        Self::from_fn(self.0.cols(), rhs.0.cols(), |i, j| {
            self.gram_entry(rhs, i, j)
        })
    }

    pub(super) fn mul(&self, rhs: &Self) -> Result<Self, NumericDecompositionError> {
        let mut out = Self::from_fn(self.0.rows(), rhs.0.cols(), |_, _| Complex64::default());
        multiply_into(self.0.view(), rhs.0.view(), out.view_mut())?;
        Ok(out)
    }
}

impl From<DenseMatrix<Complex64>> for Matrix {
    fn from(value: DenseMatrix<Complex64>) -> Self {
        Self(value)
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = Complex64;

    fn index(&self, (row, col): (usize, usize)) -> &Complex64 {
        &self.0[(row, col)]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Complex64 {
        &mut self.0[(row, col)]
    }
}
