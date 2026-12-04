//! Incremental exact echelon basis with coordinates in insertion order.

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{SIZE_OVERFLOW, Vector, zero_vector};
use crate::{Budget, LogicError};

#[derive(Default)]
pub(super) struct Span {
    pivots: Vec<Pivot>,
}

impl Span {
    pub(super) fn len(&self) -> usize {
        self.pivots.len()
    }

    pub(super) fn vector(&self, index: usize) -> &[BigRational] {
        &self.pivots[index].vector
    }

    pub(super) fn vectors(&self) -> impl ExactSizeIterator<Item = &[BigRational]> {
        self.pivots.iter().map(|pivot| pivot.vector.as_slice())
    }

    pub(super) fn insert(
        &mut self,
        mut vector: Vector,
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        self.eliminate(&mut vector, None, budget)?;
        budget.charge(vector.len())?;
        let Some(column) = vector.iter().position(|x| !x.is_zero()) else {
            return Ok(false);
        };
        let size = (self.len() + 1)
            .checked_mul(vector.len() + 1)
            .ok_or(SIZE_OVERFLOW)?;
        budget.nodes(size)?;
        budget.charge(vector.len() - column)?;
        let factor = std::mem::replace(&mut vector[column], BigRational::one());
        for value in &mut vector[column + 1..] {
            if !value.is_zero() {
                *value /= &factor;
            }
        }
        self.pivots.push(Pivot { column, vector });
        Ok(true)
    }

    pub(super) fn coordinates(
        &self,
        mut vector: Vector,
        budget: &mut Budget,
    ) -> Result<Vector, LogicError> {
        let mut coordinates = zero_vector(self.len(), budget)?;
        self.eliminate(&mut vector, Some(&mut coordinates), budget)?;
        debug_assert!(
            vector.iter().all(Zero::is_zero),
            "vector outside the closed span"
        );
        Ok(coordinates)
    }

    fn eliminate(
        &self,
        vector: &mut [BigRational],
        mut coordinates: Option<&mut [BigRational]>,
        budget: &mut Budget,
    ) -> Result<(), LogicError> {
        // Every later pivot vanishes at all earlier pivot columns, even when
        // the pivot columns are not in increasing order.
        for (i, pivot) in self.pivots.iter().enumerate() {
            budget.tick()?;
            let column = pivot.column;
            if vector[column].is_zero() {
                continue;
            }
            budget.charge(vector.len() - column)?;
            let factor = std::mem::take(&mut vector[column]);
            for (entry, base) in vector[column + 1..]
                .iter_mut()
                .zip(&pivot.vector[column + 1..])
            {
                if !base.is_zero() {
                    *entry -= &factor * base;
                }
            }
            if let Some(coordinates) = coordinates.as_deref_mut() {
                coordinates[i] = factor;
            }
        }
        Ok(())
    }
}

struct Pivot {
    column: usize,
    vector: Vector,
}
