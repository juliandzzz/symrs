use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::linear::normal_forms::DenseMatrix;

use super::matrix::{TropicalMatrix, TropicalMatrixError};
use super::scalar::{Tropical, orient};

/// One optimal perfect matching of matrix rows to columns.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TropicalAssignment {
    pub columns: Vec<usize>,
    pub value: BigRational,
}

impl<const MAX: bool> TropicalMatrix<MAX> {
    /// Finds an optimal assignment by the Hungarian primal-dual algorithm.
    /// Infinity entries forbid assignments; `None` means no perfect matching exists.
    pub fn optimal_assignment(&self) -> Result<Option<TropicalAssignment>, TropicalMatrixError> {
        let weights = self.minimization_weights()?;
        let n = weights.rows();
        let mut column_rows = vec![0; n + 1];
        let mut row_price = vec![BigRational::zero(); n + 1];
        let mut column_price = row_price.clone();
        for row in 1..=n {
            column_rows[0] = row;
            if !augment(
                &weights,
                &mut column_rows,
                &mut row_price,
                &mut column_price,
            ) {
                return Ok(None);
            }
        }
        let mut columns = vec![0; n];
        for (column, row) in column_rows.into_iter().skip(1).enumerate() {
            columns[row - 1] = column;
        }
        let value = row_price
            .into_iter()
            .chain(column_price.into_iter().skip(1))
            .sum();
        Ok(Some(TropicalAssignment {
            columns,
            value: orient::<MAX>(value),
        }))
    }

    /// The optimum permutation weight, or the additive identity if no permutation is finite.
    pub fn permanent(&self) -> Result<Tropical<MAX>, TropicalMatrixError> {
        Ok(self
            .optimal_assignment()?
            .map_or(Tropical::Infinity, |a| Tropical::Finite(a.value)))
    }

    /// The sign-free tropical determinant, equal to the tropical permanent.
    pub fn determinant(&self) -> Result<Tropical<MAX>, TropicalMatrixError> {
        self.permanent()
    }
}

fn augment(
    weights: &DenseMatrix<Option<BigRational>>,
    column_rows: &mut [usize],
    row_price: &mut [BigRational],
    column_price: &mut [BigRational],
) -> bool {
    let n = weights.rows();
    let mut used = vec![false; n + 1];
    let mut slack = vec![None; n + 1];
    let mut previous = vec![0; n + 1];
    let mut column = 0;
    while column_rows[column] != 0 {
        used[column] = true;
        let row = column_rows[column];
        for j in (1..=n).filter(|&j| !used[j]) {
            if let Some(weight) = &weights[(row - 1, j - 1)] {
                let reduced = weight - &row_price[row] - &column_price[j];
                if slack[j].as_ref().is_none_or(|old| &reduced < old) {
                    slack[j] = Some(reduced);
                    previous[j] = column;
                }
            }
        }
        let choice = (1..=n)
            .filter(|&j| !used[j])
            .filter_map(|j| slack[j].as_ref().map(|d| (j, d)))
            .min_by(|(_, a), (_, b)| a.cmp(b));
        let Some((next, delta)) = choice else {
            return false;
        };
        let delta = delta.clone();
        for j in 0..=n {
            if used[j] {
                row_price[column_rows[j]] += &delta;
                column_price[j] -= &delta;
            } else if let Some(value) = &mut slack[j] {
                *value -= &delta;
            }
        }
        column = next;
    }
    while column != 0 {
        let parent = previous[column];
        column_rows[column] = column_rows[parent];
        column = parent;
    }
    true
}
