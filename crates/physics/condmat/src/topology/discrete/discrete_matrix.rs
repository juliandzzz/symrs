use std::ops::{Add, Div, Index, IndexMut, Mul, Sub};

use super::discrete_error::DiscreteTopologyError;

/// Double-precision scalar used by the discrete Bloch and Wilson solvers.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex64 {
    real: f64,
    imaginary: f64,
}

#[derive(Debug)]
pub(super) struct Matrix {
    rows: usize,
    columns: usize,
    data: Vec<Complex64>,
}

impl Complex64 {
    pub const fn new(real: f64, imaginary: f64) -> Self {
        Self { real, imaginary }
    }

    pub const fn parts(self) -> (f64, f64) {
        (self.real, self.imaginary)
    }

    pub const fn conj(self) -> Self {
        Self::new(self.real, -self.imaginary)
    }

    pub fn abs(self) -> f64 {
        self.real.hypot(self.imaginary)
    }

    pub(super) fn phase(self) -> f64 {
        self.imaginary.atan2(self.real)
    }

    pub(super) fn abs_squared(self) -> f64 {
        self.real * self.real + self.imaginary * self.imaginary
    }

    pub(super) fn max_component(self) -> f64 {
        self.real.abs().max(self.imaginary.abs())
    }

    pub(super) fn is_finite(self) -> bool {
        self.real.is_finite() && self.imaginary.is_finite()
    }
}

impl From<f64> for Complex64 {
    fn from(value: f64) -> Self {
        Self::new(value, 0.0)
    }
}

impl Add for Complex64 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.real + rhs.real, self.imaginary + rhs.imaginary)
    }
}

impl Sub for Complex64 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.real - rhs.real, self.imaginary - rhs.imaginary)
    }
}

impl Mul for Complex64 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.real * rhs.real - self.imaginary * rhs.imaginary,
            self.real * rhs.imaginary + self.imaginary * rhs.real,
        )
    }
}

impl Mul<f64> for Complex64 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self::new(self.real * rhs, self.imaginary * rhs)
    }
}

impl Div<f64> for Complex64 {
    type Output = Self;

    fn div(self, rhs: f64) -> Self {
        Self::new(self.real / rhs, self.imaginary / rhs)
    }
}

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
        for col in 0..size {
            for row in 0..size {
                let z = entry(row, col);
                if !z.is_finite() {
                    return Err(DiscreteTopologyError::NonFiniteEntry { row, column: col });
                }
                data.push(z);
            }
        }
        Ok(Self {
            rows: size,
            columns: size,
            data,
        })
    }

    pub(super) fn from_fn(
        rows: usize,
        columns: usize,
        mut entry: impl FnMut(usize, usize) -> Complex64,
    ) -> Self {
        let data = (0..columns)
            .flat_map(|col| (0..rows).map(move |row| (row, col)))
            .map(|(row, col)| entry(row, col))
            .collect();
        Self {
            rows,
            columns,
            data,
        }
    }

    pub(super) fn identity(size: usize) -> Self {
        Self::from_fn(size, size, |i, j| f64::from(i == j).into())
    }

    pub(super) fn shape(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }

    pub(super) fn column(&self, col: usize) -> Option<&[Complex64]> {
        self.data.chunks_exact(self.rows).nth(col)
    }

    pub(super) fn select_columns(&self, indices: &[usize]) -> Self {
        Self::from_fn(self.rows, indices.len(), |i, j| self[(i, indices[j])])
    }

    pub(super) fn column_norm_squared(&self, col: usize) -> f64 {
        (0..self.rows)
            .map(|row| self[(row, col)].abs_squared())
            .sum()
    }

    pub(super) fn gram_entry(&self, other: &Self, col: usize, other_col: usize) -> Complex64 {
        dot((0..self.rows).map(|row| (self[(row, col)].conj(), other[(row, other_col)])))
    }

    pub(super) fn adjoint_mul(&self, rhs: &Self) -> Self {
        Self::from_fn(self.columns, rhs.columns, |i, j| self.gram_entry(rhs, i, j))
    }

    pub(super) fn mul_adjoint(&self, rhs: &Self) -> Self {
        Self::from_fn(self.rows, rhs.rows, |i, j| {
            dot((0..self.columns).map(|k| (self[(i, k)], rhs[(j, k)].conj())))
        })
    }

    pub(super) fn mul(&self, rhs: &Self) -> Self {
        Self::from_fn(self.rows, rhs.columns, |i, j| {
            dot((0..self.columns).map(|k| (self[(i, k)], rhs[(k, j)])))
        })
    }

    pub(super) fn max_component(&self) -> f64 {
        self.data
            .iter()
            .map(|z| z.max_component())
            .fold(0.0, f64::max)
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = Complex64;

    fn index(&self, (row, col): (usize, usize)) -> &Complex64 {
        &self.data[col * self.rows + row]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Complex64 {
        &mut self.data[col * self.rows + row]
    }
}

fn dot(terms: impl Iterator<Item = (Complex64, Complex64)>) -> Complex64 {
    terms.fold(Complex64::default(), |sum, (a, b)| sum + a * b)
}
