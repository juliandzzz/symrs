use std::collections::BTreeMap;
use std::convert::Infallible;

use symrs_algebra::linear::exact_field::{FieldError, MatrixField};
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};

use crate::field::ExactField;
use crate::matrix::matrix;
use crate::{Result, TopologyError};

pub(crate) fn product<F: ExactField>(
    field: F,
    left: &DenseMatrix<F::Scalar>,
    right: &DenseMatrix<F::Scalar>,
) -> Result<DenseMatrix<F::Scalar>> {
    Ok(field.matrix_product(left, right)?)
}

pub(crate) fn rank<F: ExactField>(field: F, input: &DenseMatrix<F::Scalar>) -> Result<usize> {
    Ok(field.matrix_context().rank(input)?)
}

pub(crate) fn nullspace<F: ExactField>(
    field: F,
    input: &DenseMatrix<F::Scalar>,
) -> Result<DenseMatrix<F::Scalar>> {
    let basis = field.matrix_context().nullspace(input)?;
    matrix(input.cols(), basis.len(), |row, col| {
        basis[col][row].clone()
    })
}

pub(crate) fn rref<F: ExactField>(
    field: F,
    input: DenseMatrix<F::Scalar>,
) -> Result<(DenseMatrix<F::Scalar>, Vec<usize>)> {
    let cols = input.cols();
    let reduced = field.matrix_context().rref_augmented(input, cols)?;
    Ok((reduced.matrix, reduced.pivots))
}

impl From<FieldError<Infallible>> for TopologyError {
    fn from(error: FieldError<Infallible>) -> Self {
        match error {
            FieldError::Cancelled(error) => Self::Cancelled(error),
            FieldError::Shape(error) => Self::MatrixShape(error),
            FieldError::NonUnit => Self::InvalidCoefficient,
            FieldError::Arithmetic(error) => match error {},
        }
    }
}

/// Coordinates in a quotient of two column spaces. The denominator enters
/// first, so the remaining accepted inputs are representatives in cycle order.
pub(crate) struct QuotientBasis<F: ExactField> {
    field: F,
    span: OnlineBasis<F::Scalar, F::Context>,
    pub(crate) representatives: DenseMatrix<F::Scalar>,
}

impl<F: ExactField> QuotientBasis<F> {
    pub(crate) fn new(
        field: F,
        denominator: impl IntoIterator<Item = DenseMatrix<F::Scalar>>,
        cycles: &DenseMatrix<F::Scalar>,
    ) -> Result<Self> {
        let mut span = OnlineBasis::new(field.matrix_context(), PivotDirection::Ascending);
        for block in denominator {
            assert_eq!(block.rows(), cycles.rows());
            for col in 0..block.cols() {
                span.insert(sparse(field, (0..block.rows()).map(|r| &block[(r, col)])))?;
            }
        }
        let mut selected = Vec::new();
        for col in 0..cycles.cols() {
            let column = sparse(field, (0..cycles.rows()).map(|r| &cycles[(r, col)]));
            if span.insert(column)?.is_some() {
                selected.push(col);
            }
        }
        let representatives = matrix(cycles.rows(), selected.len(), |r, c| {
            cycles[(r, selected[c])].clone()
        })?;
        Ok(Self {
            field,
            span,
            representatives,
        })
    }

    /// Express a linear map into this quotient in its chosen representatives.
    pub(crate) fn project_columns(
        &self,
        images: &DenseMatrix<F::Scalar>,
    ) -> Result<DenseMatrix<F::Scalar>> {
        let mut result = matrix(self.representatives.cols(), images.cols(), |_, _| {
            self.field.zero()
        })?;
        for col in 0..images.cols() {
            let image = (0..images.rows()).map(|r| &images[(r, col)]);
            let values = self.project(image)?.expect("map takes cycles to cycles");
            for (row, value) in values.into_iter().enumerate() {
                result[(row, col)] = value;
            }
        }
        Ok(result)
    }

    pub(crate) fn project<'a>(
        &self,
        vector: impl ExactSizeIterator<Item = &'a F::Scalar>,
    ) -> Result<Option<Vec<F::Scalar>>>
    where
        F::Scalar: 'a,
    {
        assert_eq!(vector.len(), self.representatives.rows());
        let Some(coordinates) = self.span.coordinates(sparse(self.field, vector))? else {
            return Ok(None);
        };
        let dimension = self.representatives.cols();
        let offset = self.span.rank() - dimension;
        let mut result = vec![self.field.zero(); dimension];
        for (index, value) in coordinates {
            if index >= offset {
                result[index - offset] = value;
            }
        }
        Ok(Some(result))
    }
}

fn sparse<'a, F: ExactField>(
    field: F,
    entries: impl Iterator<Item = &'a F::Scalar>,
) -> BTreeMap<usize, F::Scalar>
where
    F::Scalar: 'a,
{
    entries
        .enumerate()
        .filter(|(_, x)| !field.is_zero(x))
        .map(|(i, x)| (i, x.clone()))
        .collect()
}

#[cfg(test)]
mod tests;
