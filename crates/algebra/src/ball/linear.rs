//! Certified dense real interval linear algebra. A missing certificate does not
//! imply singularity; narrower input enclosures may suffice.

use super::{BinaryPrecision, Error, RealBall, Result};
use symrs_core::check_cancelled;

/// Encloses every solution of `A x = b`, or returns `None` if elimination
/// cannot certify nonsingularity for every matrix in the enclosure.
///
/// # Errors
/// Returns an error for inconsistent dimensions, allocation failure or cancellation.
pub fn solve(
    matrix: &[Vec<RealBall>],
    rhs: &[RealBall],
    precision: BinaryPrecision,
) -> Result<Option<Vec<RealBall>>> {
    if matrix.len() != rhs.len() {
        return Err(Error::DimensionMismatch);
    }
    let solutions = solve_columns(matrix, 1, |i, _| rhs[i].clone(), precision)?;
    Ok(solutions.map(|rows| rows.into_iter().flatten().collect()))
}

/// Encloses `A⁻¹` for every matrix in the square input, or returns `None`
/// when nonsingularity cannot be certified.
///
/// # Errors
/// Returns an error for a nonsquare matrix, allocation failure or cancellation.
pub fn inverse(
    matrix: &[Vec<RealBall>],
    precision: BinaryPrecision,
) -> Result<Option<Vec<Vec<RealBall>>>> {
    solve_columns(
        matrix,
        matrix.len(),
        |i, j| {
            if i == j {
                RealBall::one(precision)
            } else {
                RealBall::zero(precision)
            }
        },
        precision,
    )
}

/// Returns `A v` with a single outward rounding per dot product.
///
/// # Errors
/// Returns an error if a row length differs from `v.len()` or on cancellation.
pub fn matvec(
    matrix: &[Vec<RealBall>],
    vector: &[RealBall],
    precision: BinaryPrecision,
) -> Result<Vec<RealBall>> {
    check_cancelled()?;
    matrix
        .iter()
        .map(|row| {
            check_cancelled()?;
            RealBall::dot(row, vector, precision)
        })
        .collect()
}

/// Encloses the determinant without pivot exchanges. Returns `None` unless
/// every successive diagonal pivot is strictly positive, a sufficient test
/// for positive definiteness when the input is symmetric.
///
/// # Errors
/// Returns an error for a nonsquare matrix, allocation failure or cancellation.
pub fn positive_determinant(
    matrix: &[Vec<RealBall>],
    precision: BinaryPrecision,
) -> Result<Option<RealBall>> {
    let mut basis = RowBasis::square(matrix)?;
    let mut determinant = RealBall::one(precision);
    for row in matrix {
        let Some(pivot) = basis.insert(row.clone(), Pivot::PositiveDiagonal)? else {
            return Ok(None);
        };
        determinant = determinant.mul(&pivot);
    }
    Ok(Some(determinant))
}

/// An incremental certificate of row independence.
#[derive(Debug)]
pub struct RowBasis {
    width: usize,
    pivots: Vec<(usize, Vec<RealBall>)>,
}

impl RowBasis {
    /// Starts an empty basis for rows with `width` entries.
    #[must_use]
    pub const fn new(width: usize) -> Self {
        Self {
            width,
            pivots: Vec::new(),
        }
    }

    /// Accepts the row only if independence from all accepted rows is certified.
    /// An inconclusive row returns `false` without changing the basis.
    ///
    /// # Errors
    /// Returns an error for a wrong row width, allocation failure or cancellation.
    pub fn try_insert(&mut self, row: &[RealBall]) -> Result<bool> {
        if row.len() != self.width {
            return Err(Error::DimensionMismatch);
        }
        Ok(self.insert(row.to_vec(), Pivot::Largest)?.is_some())
    }

    fn square(matrix: &[Vec<RealBall>]) -> Result<Self> {
        check_cancelled()?;
        if matrix.iter().any(|row| row.len() != matrix.len()) {
            return Err(Error::DimensionMismatch);
        }
        Ok(Self::new(matrix.len()))
    }

    fn insert(&mut self, mut row: Vec<RealBall>, choice: Pivot) -> Result<Option<RealBall>> {
        check_cancelled()?;
        for (column, source) in &self.pivots {
            eliminate(&mut row, *column, source)?;
        }
        let column = match choice {
            Pivot::Largest => (0..self.width)
                .filter(|&j| !row[j].contains_zero())
                .max_by_key(|&j| row[j].abs().lower()),
            Pivot::PositiveDiagonal => {
                let j = self.pivots.len();
                row[j].is_strictly_positive().then_some(j)
            }
        };
        let Some(column) = column else {
            return Ok(None);
        };
        let pivot = row[column].clone();
        for (j, value) in row.iter_mut().enumerate() {
            *value = if j == column {
                RealBall::one(pivot.precision())
            } else {
                value.div(&pivot)?
            };
        }
        self.pivots
            .try_reserve(1)
            .map_err(|_| Error::Limit("ball matrix rows"))?;
        self.pivots.push((column, row));
        Ok(Some(pivot))
    }

    fn back_substitute(mut self, precision: BinaryPrecision) -> Result<Vec<Vec<RealBall>>> {
        let mut solution = vec![Vec::new(); self.width];
        // Work in pivot order, then undo the column permutation.
        while let Some((column, row)) = self.pivots.pop() {
            check_cancelled()?;
            for (_, target) in &mut self.pivots {
                eliminate(target, column, &row)?;
            }
            solution[column] = row
                .into_iter()
                .skip(self.width)
                .map(|value| {
                    if value.precision().bits() > precision.bits() {
                        value.rounded(precision)
                    } else {
                        value
                    }
                })
                .collect();
        }
        Ok(solution)
    }
}

enum Pivot {
    Largest,
    PositiveDiagonal,
}

fn eliminate(target: &mut [RealBall], column: usize, source: &[RealBall]) -> Result<()> {
    check_cancelled()?;
    // The eliminated coefficient is identically zero, even for wide intervals.
    let factor = target[column].clone();
    if factor.is_exact_zero() {
        return Ok(());
    }
    for (j, (value, x)) in target.iter_mut().zip(source).enumerate() {
        if j != column && !x.is_exact_zero() {
            *value = value.sub(&factor.mul(x));
        }
    }
    target[column] = RealBall::zero(factor.precision());
    Ok(())
}

fn solve_columns(
    matrix: &[Vec<RealBall>],
    count: usize,
    rhs: impl Fn(usize, usize) -> RealBall,
    precision: BinaryPrecision,
) -> Result<Option<Vec<Vec<RealBall>>>> {
    let mut basis = RowBasis::square(matrix)?;
    for (i, row) in matrix.iter().enumerate() {
        let mut augmented = row.clone();
        augmented
            .try_reserve_exact(count)
            .map_err(|_| Error::Limit("ball matrix columns"))?;
        augmented.extend((0..count).map(|j| rhs(i, j)));
        if basis.insert(augmented, Pivot::Largest)?.is_none() {
            return Ok(None);
        }
    }
    basis.back_substitute(precision).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational;

    fn precision() -> BinaryPrecision {
        BinaryPrecision::new(80).unwrap()
    }

    fn interval(lo: i32, hi: i32) -> RealBall {
        RealBall::from_bounds(
            BigRational::from_integer(lo.into()),
            BigRational::from_integer(hi.into()),
            precision(),
        )
        .unwrap()
    }

    #[test]
    fn permutation_and_interval_solve_enclose_endpoint_solutions() -> Result<()> {
        let p = precision();
        let matrix = [
            vec![interval(0, 0), interval(2, 3)],
            vec![interval(1, 1), interval(1, 1)],
        ];
        let rhs = [interval(6, 6), interval(7, 7)];
        let x = solve(&matrix, &rhs, p)?.unwrap();
        assert!(x[0].encloses(&interval(4, 5)));
        assert!(x[1].encloses(&interval(2, 3)));
        let inv = inverse(&matrix, p)?.unwrap();
        assert_eq!(inv[0][1], RealBall::one(p));
        assert_eq!(inv[1][1], RealBall::zero(p));
        let product = matvec(&inv, &rhs, p)?;
        assert!(product[0].encloses(&interval(4, 5)));
        assert!(product[1].encloses(&interval(2, 3)));
        Ok(())
    }

    #[test]
    fn solve_restores_column_order_after_many_pivots() -> Result<()> {
        let p = precision();
        let n = 32;
        let mut matrix = vec![vec![RealBall::zero(p); n]; n];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[(i + 1) % n] = RealBall::from_integer(2, p);
            if i + 1 < n {
                row[(i + 2) % n] = RealBall::from_integer(-1, p);
            }
        }
        let x: Vec<_> = (1..=n).map(|k| RealBall::from_integer(k, p)).collect();
        let rhs = matvec(&matrix, &x, p)?;
        assert_eq!(solve(&matrix, &rhs, p)?, Some(x));
        Ok(())
    }

    #[test]
    fn uncertified_pivots_do_not_update_basis_or_certify_a_solution() -> Result<()> {
        let p = precision();
        let matrix = [
            vec![interval(1, 1), interval(1, 1)],
            vec![interval(1, 1), interval(0, 2)],
        ];
        let mut basis = RowBasis::new(2);
        assert!(basis.try_insert(&matrix[0])?);
        assert!(!basis.try_insert(&matrix[1])?);
        assert!(basis.try_insert(&[interval(0, 0), interval(1, 1)])?);
        assert_eq!(solve(&matrix, &matrix[0], p)?, None);
        assert_eq!(inverse(&matrix, p)?, None);
        assert_eq!(positive_determinant(&matrix, p)?, None);
        Ok(())
    }

    #[test]
    fn determinant_requires_positive_pivots_not_just_positive_product() -> Result<()> {
        let p = precision();
        let mut matrix = [
            vec![interval(2, 2), interval(1, 1)],
            vec![interval(1, 1), interval(3, 4)],
        ];
        assert_eq!(positive_determinant(&matrix, p)?, Some(interval(5, 7)));
        matrix[0][0] = interval(-2, -2);
        matrix[1][1] = interval(-3, -3);
        assert_eq!(positive_determinant(&matrix, p)?, None);
        assert_eq!(positive_determinant(&[], p)?, Some(RealBall::one(p)));
        Ok(())
    }

    #[test]
    fn invalid_dimensions_and_cancellation_are_errors() {
        let p = precision();
        assert_eq!(inverse(&[vec![]], p), Err(Error::DimensionMismatch));
        assert_eq!(
            matvec(&[vec![]], &[RealBall::one(p)], p),
            Err(Error::DimensionMismatch)
        );
        assert_eq!(
            solve(&[], &[RealBall::one(p)], p),
            Err(Error::DimensionMismatch)
        );
        symrs_core::with_timeout(std::time::Duration::ZERO, || {
            assert!(matches!(
                inverse(&[vec![RealBall::one(p)]], p),
                Err(Error::Cancelled(_))
            ));
        });
    }
}
