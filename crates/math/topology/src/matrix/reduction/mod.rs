use symrs_algebra::linear::normal_forms::{DenseMatrix, MatrixShapeError};

use crate::Result;
use crate::matrix::{checked_entry_count, matrix};

use crate::field::ExactField;

pub(crate) fn product<F: ExactField>(
    field: F,
    left: &DenseMatrix<F::Scalar>,
    right: &DenseMatrix<F::Scalar>,
) -> Result<DenseMatrix<F::Scalar>> {
    if left.cols() != right.rows() {
        return Err(MatrixShapeError::ProductDimension {
            left_cols: left.cols(),
            right_rows: right.rows(),
        }
        .into());
    }
    matrix(left.rows(), right.cols(), |row, col| {
        (0..left.cols()).fold(field.zero(), |sum, k| {
            let term = field.mul(&left[(row, k)], &right[(k, col)]);
            field.add(&sum, &term)
        })
    })
}

pub(crate) fn rank<F: ExactField>(field: F, input: &DenseMatrix<F::Scalar>) -> usize {
    rref(field, input.clone()).1.len()
}

pub(crate) fn nullspace<F: ExactField>(
    field: F,
    input: &DenseMatrix<F::Scalar>,
) -> Result<DenseMatrix<F::Scalar>> {
    let (reduced, pivots) = rref(field, input.clone());
    let nullity = input.cols() - pivots.len();
    checked_entry_count::<F::Scalar>(input.cols(), nullity)?;
    let free_columns: Vec<_> = (0..input.cols())
        .filter(|col| pivots.binary_search(col).is_err())
        .collect();
    matrix(input.cols(), free_columns.len(), |row, col| {
        let free = free_columns[col];
        match pivots.binary_search(&row) {
            Ok(pivot_row) => field.sub(&field.zero(), &reduced[(pivot_row, free)]),
            Err(_) if row == free => field.one(),
            Err(_) => field.zero(),
        }
    })
}

pub(crate) fn rref<F: ExactField>(
    field: F,
    mut input: DenseMatrix<F::Scalar>,
) -> (DenseMatrix<F::Scalar>, Vec<usize>) {
    let mut pivots = Vec::new();
    for col in 0..input.cols() {
        let row = pivots.len();
        if row == input.rows() {
            break;
        }
        let Some(pivot) = (row..input.rows()).find(|&r| !field.is_zero(&input[(r, col)])) else {
            continue;
        };
        let inverse = field
            .inv(&input[(pivot, col)])
            .expect("nonzero field pivot");
        for c in 0..input.cols() {
            let entry = field.mul(&input[(pivot, c)], &inverse);
            input[(pivot, c)] = input[(row, c)].clone();
            input[(row, c)] = entry;
        }
        for target in (0..input.rows()).filter(|&r| r != row) {
            let factor = input[(target, col)].clone();
            if !field.is_zero(&factor) {
                for c in 0..input.cols() {
                    let change = field.mul(&factor, &input[(row, c)]);
                    input[(target, c)] = field.sub(&input[(target, c)], &change);
                }
            }
        }
        pivots.push(col);
    }
    (input, pivots)
}

/// Incremental column elimination, retaining coordinates in the original columns.
pub(crate) struct FieldBasis<F: ExactField> {
    field: F,
    ambient: usize,
    vectors: Vec<Vec<F::Scalar>>,
    echelon: Vec<Pivot<F::Scalar>>,
}

struct Pivot<S> {
    row: usize,
    vector: Vec<S>,
    coordinates: Vec<S>,
}

impl<F: ExactField> FieldBasis<F> {
    pub(crate) fn new(field: F, ambient: usize) -> Self {
        Self {
            field,
            ambient,
            vectors: Vec::new(),
            echelon: Vec::new(),
        }
    }

    pub(crate) fn dimension(&self) -> usize {
        self.echelon.len()
    }

    pub(crate) fn basis_matrix(&self, first_column: usize) -> Result<DenseMatrix<F::Scalar>> {
        matrix(self.ambient, self.dimension() - first_column, |row, col| {
            self.vectors[first_column + col][row].clone()
        })
    }

    pub(crate) fn insert_columns(&mut self, data: &DenseMatrix<F::Scalar>) {
        assert_eq!(self.ambient, data.rows());
        for col in 0..data.cols() {
            self.insert(
                (0..data.rows())
                    .map(|row| data[(row, col)].clone())
                    .collect(),
            );
        }
    }

    pub(crate) fn coordinates(&self, vector: &[F::Scalar]) -> Option<Vec<F::Scalar>> {
        let (residual, coordinates) = self.reduce(vector);
        residual
            .iter()
            .all(|value| self.field.is_zero(value))
            .then_some(coordinates)
    }

    fn insert(&mut self, vector: Vec<F::Scalar>) -> bool {
        let (residual, coordinates) = self.reduce(&vector);
        self.extend(vector, residual, &coordinates)
    }

    fn reduce(&self, vector: &[F::Scalar]) -> (Vec<F::Scalar>, Vec<F::Scalar>) {
        assert_eq!(vector.len(), self.ambient);
        let mut residual = vector.to_vec();
        let mut coordinates = vec![self.field.zero(); self.echelon.len()];
        for pivot in &self.echelon {
            let factor = residual[pivot.row].clone();
            if self.field.is_zero(&factor) {
                continue;
            }
            for (entry, direction) in residual.iter_mut().zip(&pivot.vector) {
                *entry = self.field.sub(entry, &self.field.mul(&factor, direction));
            }
            for (entry, direction) in coordinates.iter_mut().zip(&pivot.coordinates) {
                *entry = self.field.add(entry, &self.field.mul(&factor, direction));
            }
        }
        (residual, coordinates)
    }

    fn extend(
        &mut self,
        vector: Vec<F::Scalar>,
        residual: Vec<F::Scalar>,
        coordinates: &[F::Scalar],
    ) -> bool {
        let Some(row) = residual.iter().position(|value| !self.field.is_zero(value)) else {
            return false;
        };
        let inverse = self.field.inv(&residual[row]).expect("nonzero field pivot");
        let normalized = residual
            .iter()
            .map(|value| self.field.mul(&inverse, value))
            .collect();
        let mut normalized_coordinates: Vec<_> = coordinates
            .iter()
            .map(|coefficient| {
                self.field
                    .sub(&self.field.zero(), &self.field.mul(&inverse, coefficient))
            })
            .collect();
        normalized_coordinates.push(inverse);
        self.echelon.push(Pivot {
            row,
            vector: normalized,
            coordinates: normalized_coordinates,
        });
        self.vectors.push(vector);
        true
    }
}

#[cfg(test)]
mod tests;
