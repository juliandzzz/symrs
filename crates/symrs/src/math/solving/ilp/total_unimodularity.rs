//! Bounded exact recognition of total unimodularity by two independent criteria.

use num_bigint::BigInt;
use num_traits::{Signed, Zero};
use symrs_algebra::linear::{dense_modular, normal_forms::DenseMatrix};
use thiserror::Error;

/// Selects one of two exponential exact recognition algorithms.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TuMethod {
    /// Compute every square minor by certified modular reconstruction.
    AllMinors,
    /// Find a signing of each row subset for which every column sum is in `{-1, 0, 1}`.
    GhouilaHouri,
}

/// Exact recognition result, with a witness on rejection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TotalUnimodularity {
    /// The selected criterion succeeded.
    Yes,
    /// The indexed entry is outside `{-1, 0, 1}`.
    NonUnitEntry {
        /// The row index.
        row: usize,
        /// The column index.
        column: usize,
    },
    /// A square submatrix has determinant outside `{-1, 0, 1}`.
    NonUnimodularMinor {
        /// The selected row indices.
        rows: Vec<usize>,
        /// The selected column indices.
        columns: Vec<usize>,
        /// The determinant of the selected square submatrix.
        determinant: BigInt,
    },
    /// No signing of these rows has every column sum in `{-1, 0, 1}`.
    UnsignableRows(Vec<usize>),
}

/// Optional dimension and combinatorial work limits for TU recognition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TuLimits {
    max_dimension: usize,
    max_checks: usize,
}

impl Default for TuLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl TuLimits {
    /// Removes configured resource ceilings; cancellation and checked arithmetic still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_dimension: usize::MAX,
            max_checks: usize::MAX,
        }
    }

    /// Bounds each matrix dimension separately.
    #[must_use]
    pub const fn with_max_dimension(mut self, max_dimension: usize) -> Self {
        self.max_dimension = max_dimension;
        self
    }

    /// Bounds the tested minors of order two or more, or the tested row signings.
    #[must_use]
    pub const fn with_max_checks(mut self, max_checks: usize) -> Self {
        self.max_checks = max_checks;
        self
    }
}

/// Invalid matrix dimensions or an exhausted recognition resource.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum TuError {
    /// The caller requested cancellation or a deadline expired.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// A row has a different length from the first row.
    #[error("matrix row {0} has a different length from the first row")]
    Ragged(usize),
    /// Exact reconstruction of a square minor exhausted the available primes.
    #[error("could not certify a minor determinant")]
    UncertifiedDeterminant,
    /// The selected minor cannot be represented as a dense matrix.
    #[error(transparent)]
    Shape(#[from] symrs_algebra::linear::normal_forms::MatrixShapeError),
    /// The matrix exceeds the allowed number of rows or columns.
    #[error("matrix dimension exceeds its limit ({limit})")]
    DimensionLimit {
        /// The configured dimension bound.
        limit: usize,
    },
    /// The recognition algorithm ran out of candidate checks.
    #[error("total-unimodularity recognition reached its check limit ({limit})")]
    CheckLimit {
        /// The configured number of checks allowed.
        limit: usize,
    },
}

/// Decides total unimodularity, or returns an exact obstruction or a typed resource limit.
///
/// # Errors
/// Returns an error for ragged input or if the selected recognition method exceeds its limits.
pub fn recognize_total_unimodularity(
    matrix: &[Vec<BigInt>],
    method: TuMethod,
    limits: TuLimits,
) -> Result<TotalUnimodularity, TuError> {
    crate::check_cancelled()?;
    let columns = matrix.first().map_or(0, Vec::len);
    if matrix.len().max(columns) > limits.max_dimension {
        return Err(TuError::DimensionLimit {
            limit: limits.max_dimension,
        });
    }
    for (row_index, row) in matrix.iter().enumerate() {
        if row.len() != columns {
            return Err(TuError::Ragged(row_index));
        }
    }
    for (i, row) in matrix.iter().enumerate() {
        crate::check_cancelled()?;
        for (j, value) in row.iter().enumerate() {
            if value.bits() > 1 {
                return Ok(TotalUnimodularity::NonUnitEntry { row: i, column: j });
            }
        }
    }
    if columns == 0 {
        return Ok(TotalUnimodularity::Yes);
    }
    let work = Checks {
        limit: limits.max_checks,
        used: 0,
    };
    match method {
        TuMethod::AllMinors => all_minors(matrix, columns, work),
        TuMethod::GhouilaHouri => ghouila_houri(matrix, columns, work),
    }
}

fn all_minors(
    matrix: &[Vec<BigInt>],
    columns: usize,
    mut work: Checks,
) -> Result<TotalUnimodularity, TuError> {
    for size in 2..=matrix.len().min(columns) {
        let mut rows: Vec<_> = (0..size).collect();
        loop {
            let mut selected: Vec<_> = (0..size).collect();
            loop {
                work.charge()?;
                let submatrix =
                    DenseMatrix::from_fn(size, size, |i, j| matrix[rows[i]][selected[j]].clone())?;
                let determinant = dense_modular::determinant(&submatrix)?
                    .ok_or(TuError::UncertifiedDeterminant)?;
                if determinant.bits() > 1 {
                    return Ok(TotalUnimodularity::NonUnimodularMinor {
                        rows,
                        columns: selected,
                        determinant,
                    });
                }
                if !next_subset(&mut selected, columns) {
                    break;
                }
            }
            if !next_subset(&mut rows, matrix.len()) {
                break;
            }
        }
    }
    Ok(TotalUnimodularity::Yes)
}

fn ghouila_houri(
    matrix: &[Vec<BigInt>],
    columns: usize,
    mut work: Checks,
) -> Result<TotalUnimodularity, TuError> {
    let matrix: Vec<Vec<i64>> = matrix
        .iter()
        .map(|row| {
            row.iter()
                .map(|x| {
                    if x.is_negative() {
                        -1
                    } else {
                        i64::from(!x.is_zero())
                    }
                })
                .collect()
        })
        .collect();
    for size in 2..=matrix.len() {
        let mut rows: Vec<_> = (0..size).collect();
        loop {
            if !has_signing(&matrix, &rows, columns, &mut work)? {
                return Ok(TotalUnimodularity::UnsignableRows(rows));
            }
            if !next_subset(&mut rows, matrix.len()) {
                break;
            }
        }
    }
    Ok(TotalUnimodularity::Yes)
}

fn has_signing(
    matrix: &[Vec<i64>],
    rows: &[usize],
    columns: usize,
    work: &mut Checks,
) -> Result<bool, TuError> {
    // Global sign reversal preserves the criterion, so keep the first sign positive.
    let mut positive = vec![true; rows.len()];
    loop {
        work.charge()?;
        if (0..columns).all(|j| {
            let sum: i64 = rows
                .iter()
                .zip(&positive)
                .map(|(&i, &positive)| {
                    if positive {
                        matrix[i][j]
                    } else {
                        -matrix[i][j]
                    }
                })
                .sum();
            (-1..=1).contains(&sum)
        }) {
            return Ok(true);
        }
        let mut overflow = true;
        for bit in positive[1..].iter_mut().rev() {
            *bit = !*bit;
            if !*bit {
                overflow = false;
                break;
            }
        }
        if overflow {
            return Ok(false);
        }
    }
}

fn next_subset(indices: &mut [usize], universe: usize) -> bool {
    let start = universe - indices.len();
    let Some(i) = indices
        .iter()
        .enumerate()
        .rposition(|(i, &index)| index < start + i)
    else {
        return false;
    };
    let first = indices[i] + 1;
    for (index, next) in indices[i..].iter_mut().zip(first..) {
        *index = next;
    }
    true
}

struct Checks {
    limit: usize,
    used: usize,
}

impl Checks {
    fn charge(&mut self) -> Result<(), TuError> {
        crate::check_cancelled()?;
        if self.used == self.limit {
            return Err(TuError::CheckLimit { limit: self.limit });
        }
        self.used += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;

    use super::{TotalUnimodularity, TuError, TuLimits, TuMethod, recognize_total_unimodularity};

    #[test]
    fn wide_unit_row_checks_dimensions_and_cancellation() {
        const LIMITS: TuLimits = TuLimits::unbounded();
        let a = matrix(&[[1; 64]]);
        for method in [TuMethod::AllMinors, TuMethod::GhouilaHouri] {
            assert_eq!(
                recognize_total_unimodularity(&a, method, TuLimits::default()),
                Ok(TotalUnimodularity::Yes)
            );
            assert_eq!(
                recognize_total_unimodularity(&a, method, LIMITS.with_max_dimension(32)),
                Err(TuError::DimensionLimit { limit: 32 })
            );
            let token = crate::CancellationToken::new();
            token.cancel();
            assert_eq!(
                crate::with_cancellation(&token, || recognize_total_unimodularity(
                    &a, method, LIMITS
                )),
                Err(TuError::Cancelled(crate::Cancelled::requested()))
            );
        }
    }

    #[test]
    fn directed_incidence_is_tu_and_odd_cycle_incidence_is_not() {
        let directed = matrix(&[[1, 0, -1], [-1, 1, 0], [0, -1, 1]]);
        let odd_cycle = matrix(&[[0, 1, 1], [1, 1, 0], [1, 0, 1]]);
        for method in [TuMethod::AllMinors, TuMethod::GhouilaHouri] {
            assert_eq!(
                recognize_total_unimodularity(&directed, method, TuLimits::default()).unwrap(),
                TotalUnimodularity::Yes
            );
        }
        assert_eq!(
            recognize_total_unimodularity(&odd_cycle, TuMethod::AllMinors, TuLimits::default())
                .unwrap(),
            TotalUnimodularity::NonUnimodularMinor {
                rows: vec![0, 1, 2],
                columns: vec![0, 1, 2],
                determinant: (-2).into()
            }
        );
        assert_eq!(
            recognize_total_unimodularity(&odd_cycle, TuMethod::GhouilaHouri, TuLimits::default())
                .unwrap(),
            TotalUnimodularity::UnsignableRows(vec![0, 1, 2])
        );
    }

    #[test]
    fn recognizers_agree_exhaustively_on_ternary_two_by_three_matrices() {
        for mut id in 0..3_usize.pow(6) {
            let mut entries = [[0; 3]; 2];
            for x in entries.iter_mut().flatten() {
                *x = [-1, 0, 1][id % 3];
                id /= 3;
            }
            let sample = matrix(&entries);
            let decide = |method| {
                recognize_total_unimodularity(&sample, method, TuLimits::default()).unwrap()
                    == TotalUnimodularity::Yes
            };
            assert_eq!(decide(TuMethod::AllMinors), decide(TuMethod::GhouilaHouri));
        }
    }

    #[test]
    fn input_shape_entry_and_budget_boundaries() {
        let a = matrix(&[[1, 0], [1, 1]]);
        let limits = TuLimits::default();
        for method in [TuMethod::AllMinors, TuMethod::GhouilaHouri] {
            assert_eq!(
                recognize_total_unimodularity(&a, method, limits.with_max_checks(0)),
                Err(TuError::CheckLimit { limit: 0 })
            );
            assert_eq!(
                recognize_total_unimodularity(&a, method, limits.with_max_dimension(1)),
                Err(TuError::DimensionLimit { limit: 1 })
            );
            assert_eq!(
                recognize_total_unimodularity(&[vec![1.into()], vec![]], method, limits),
                Err(TuError::Ragged(1))
            );
            let large: BigInt = BigInt::from(1) << 1000;
            assert_eq!(
                recognize_total_unimodularity(&[vec![large]], method, limits).unwrap(),
                TotalUnimodularity::NonUnitEntry { row: 0, column: 0 }
            );
            assert_eq!(
                recognize_total_unimodularity(&[Vec::new(), Vec::new()], method, limits).unwrap(),
                TotalUnimodularity::Yes
            );
        }
    }

    fn matrix<const N: usize>(a: &[[i64; N]]) -> Vec<Vec<BigInt>> {
        a.iter()
            .map(|row| row.iter().copied().map(BigInt::from).collect())
            .collect()
    }
}
