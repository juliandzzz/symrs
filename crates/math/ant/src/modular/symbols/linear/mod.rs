//! Exact row-vector coordinates for quotients, kernels, and restricted operators.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormLimits, integer_row_hermite_form_with_limits,
    polynomial_hermite_form_with_limits,
};

use crate::{AntError, Result};

#[derive(Clone, Debug)]
pub(super) struct Quotient {
    relations: Echelon,
    free: Vec<usize>,
}

impl Quotient {
    pub(super) fn new(matrix: DenseMatrix<BigInt>, limits: NormalFormLimits) -> Result<Self> {
        let relations = Echelon::new(&matrix, limits)?;
        let free = (0..matrix.cols())
            .filter(|col| relations.pivots.binary_search(col).is_err())
            .collect();
        Ok(Self { relations, free })
    }

    pub(super) fn generators(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.free.iter().copied()
    }

    pub(super) fn reduce(&self, coefficients: Vec<BigInt>) -> Vec<BigRational> {
        let mut row: Vec<_> = coefficients
            .into_iter()
            .map(BigRational::from_integer)
            .collect();
        self.relations.reduce(&mut row).for_each(drop);
        self.free
            .iter()
            .map(|&j| std::mem::take(&mut row[j]))
            .collect()
    }
}

#[derive(Clone, Debug)]
pub(super) struct Subspace(Echelon);

impl Subspace {
    pub(super) fn kernel(
        matrix: &DenseMatrix<BigRational>,
        limits: NormalFormLimits,
    ) -> Result<Self> {
        check_shape(limits, matrix.rows(), matrix.rows())?;
        let scales: Vec<_> = (0..matrix.rows())
            .map(|i| {
                row(matrix, i)
                    .iter()
                    .fold(BigInt::one(), |d, x| d.lcm(x.denom()))
            })
            .collect();
        let integral = dense(matrix.rows(), matrix.cols(), |i, j| {
            let entry = &matrix[(i, j)];
            entry.numer() * (&scales[i] / entry.denom())
        });
        let (form, transform) = hermite(&integral, limits)?;
        let null_rows: Vec<_> = (0..form.rows())
            .filter(|&i| row(&form, i).iter().all(BigInt::is_zero))
            .collect();
        let basis = dense(null_rows.len(), matrix.rows(), |i, j| {
            &transform[(null_rows[i], j)] * &scales[j]
        });
        Ok(Self(Echelon::new(&basis, limits)?))
    }

    pub(super) const fn basis(&self) -> &DenseMatrix<BigRational> {
        &self.0.rows
    }

    pub(super) fn restrict(&self, operator: &DenseMatrix<BigRational>) -> DenseMatrix<BigRational> {
        let images = multiply(self.basis(), operator);
        let rows = (0..images.rows()).map(|i| {
            let mut image = row(&images, i).to_vec();
            let coordinates: Vec<_> = self.0.reduce(&mut image).collect();
            assert!(
                image.iter().all(BigRational::is_zero),
                "operator preserves its restricted subspace"
            );
            coordinates
        });
        from_rows(images.rows(), images.rows(), rows)
    }
}

pub(super) fn characteristic_polynomial(
    matrix: &DenseMatrix<BigRational>,
    limits: NormalFormLimits,
) -> Result<UniPolynomial> {
    let size = matrix.rows();
    let pencil = dense(size, size, |i, j| {
        let constant = -&matrix[(i, j)];
        if i == j {
            UniPolynomial::from_coefficients([constant, BigRational::one()])
        } else {
            UniPolynomial::constant(constant)
        }
    });
    let (form, _) = polynomial_hermite_form_with_limits(&pencil, limits)
        .map_err(|_| AntError::ResourceLimit("modular-symbol characteristic polynomial"))?;
    Ok((0..size).map(|i| &form[(i, i)]).product())
}

pub(super) fn dense<T>(
    rows: usize,
    cols: usize,
    entry: impl FnMut(usize, usize) -> T,
) -> DenseMatrix<T> {
    DenseMatrix::from_fn(rows, cols, entry).expect("bounded modular-symbol matrix shape")
}

pub(super) fn from_rows<T>(
    rows: usize,
    cols: usize,
    values: impl IntoIterator<Item = Vec<T>>,
) -> DenseMatrix<T> {
    DenseMatrix::new(rows, cols, values.into_iter().flatten().collect())
        .expect("modular-symbol rows have the declared shape")
}

pub(super) fn multiply(
    left: &DenseMatrix<BigRational>,
    right: &DenseMatrix<BigRational>,
) -> DenseMatrix<BigRational> {
    left.multiply(right)
        .expect("composable modular-symbol matrix shapes")
}

pub(super) fn row<T>(matrix: &DenseMatrix<T>, index: usize) -> &[T] {
    let offset = index * matrix.cols();
    &matrix.as_slice()[offset..offset + matrix.cols()]
}

pub(super) fn check_shape(limits: NormalFormLimits, rows: usize, cols: usize) -> Result<()> {
    limits
        .check_shape(rows, cols)
        .map_err(|_| AntError::ResourceLimit("modular-symbol linear algebra"))
}

#[derive(Clone, Debug)]
struct Echelon {
    rows: DenseMatrix<BigRational>,
    pivots: Vec<usize>,
}

impl Echelon {
    fn new(matrix: &DenseMatrix<BigInt>, limits: NormalFormLimits) -> Result<Self> {
        let (form, _) = hermite(matrix, limits)?;
        let pivots: Vec<_> = (0..form.rows())
            .map_while(|i| row(&form, i).iter().position(|x| !x.is_zero()))
            .collect();
        let rows = dense(pivots.len(), form.cols(), |i, j| {
            BigRational::new(form[(i, j)].clone(), form[(i, pivots[i])].clone())
        });
        Ok(Self { rows, pivots })
    }

    fn reduce<'a>(
        &'a self,
        value: &'a mut [BigRational],
    ) -> impl Iterator<Item = BigRational> + 'a {
        self.pivots.iter().enumerate().map(move |(i, &pivot)| {
            let coefficient = std::mem::take(&mut value[pivot]);
            if !coefficient.is_zero() {
                for (entry, relation) in value[pivot + 1..]
                    .iter_mut()
                    .zip(&row(&self.rows, i)[pivot + 1..])
                {
                    *entry -= relation * &coefficient;
                }
            }
            coefficient
        })
    }
}

fn hermite(
    matrix: &DenseMatrix<BigInt>,
    limits: NormalFormLimits,
) -> Result<(DenseMatrix<BigInt>, DenseMatrix<BigInt>)> {
    integer_row_hermite_form_with_limits(matrix, limits)
        .map_err(|_| AntError::ResourceLimit("modular-symbol linear algebra"))
}
