//! Column-normalized Moser pencils and their rational rank-lowering gauges.

use std::cmp::Reverse;
use std::num::NonZeroUsize;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::{
    DenseMatrix,
    exact_field::{self, ExactFieldRref},
};
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionError, RationalFunctionMatrix};
use symrs_core::check_cancelled;

use super::{MoserRank, ReductionError};

/// `h[j]` is the pole order of Euler column j, or zero for a regular column.
/// Column j of `leading` is its coefficient at `z^(-h[j])`.
pub(super) struct Profile {
    heights: Vec<usize>,
    leading: DenseMatrix<BigRational>,
}

impl Profile {
    pub(super) fn new(matrix: &RationalFunctionMatrix) -> Result<Self, ReductionError> {
        let n = matrix.rows();
        let mut heights = vec![0; n];
        let mut leading = DenseMatrix::from_fn(n, n, |_, _| BigRational::zero())?;
        for j in 0..n {
            check_cancelled()?;
            let mut column = Vec::new();
            for i in 0..n {
                let entry = &matrix[(i, j)];
                if entry.is_zero() {
                    continue;
                }
                let (a, numerator) = lowest_term(entry.numerator());
                let (b, denominator) = lowest_term(entry.denominator());
                if let Some(height) = b.checked_sub(a) {
                    heights[j] = heights[j].max(height);
                    column.push((i, height, numerator, denominator));
                }
            }
            for (i, height, numerator, denominator) in column {
                if height == heights[j] {
                    leading[(i, j)] = numerator / denominator;
                }
            }
        }
        Ok(Self { heights, leading })
    }

    pub(super) fn poincare_rank(&self) -> usize {
        self.heights.iter().copied().max().unwrap_or_default()
    }

    pub(super) fn rank(&self) -> Result<MoserRank, ReductionError> {
        let poincare_rank = self.poincare_rank();
        let n = self.heights.len();
        let columns: Vec<_> = (0..n)
            .filter(|&j| self.heights[j] == poincare_rank)
            .collect();
        let leading = DenseMatrix::from_fn(n, columns.len(), |i, j| {
            self.leading[(i, columns[j])].clone()
        })?;
        Ok(MoserRank {
            poincare_rank,
            leading_rank: exact_field::rank(&leading)?,
            dimension: NonZeroUsize::new(n).expect("nonempty system"),
        })
    }

    pub(super) fn next_level(&self, k: usize) -> Option<usize> {
        // Between consecutive heights the pencil is constant: all low columns vanish.
        let below = k.checked_sub(1)?;
        self.heights
            .iter()
            .copied()
            .filter(|&h| h <= k)
            .max()
            .map(|h| h.min(below))
    }

    pub(super) fn balance(
        &self,
        k: usize,
        z: &RationalFunction,
    ) -> Result<Option<(RationalFunctionMatrix, RationalFunctionMatrix)>, ReductionError> {
        let pencil = Pencil::new(self, k);
        let Some(change) = pencil.singular_part()? else {
            return Ok(None);
        };
        Ok(Some(change.gauge(&self.heights, k, z)?))
    }
}

fn lowest_term(polynomial: &Polynomial) -> (usize, &BigRational) {
    let (powers, coefficient) = polynomial.terms().next().expect("nonzero polynomial");
    (powers.first().copied().unwrap_or(0) as usize, coefficient)
}

/// At level k, test the pencil `[H | L - lambda J]`. H consists of columns
/// with heights above k; L is the level-k coefficient on the other columns,
/// and J embeds those low coordinates. No polynomial determinant is expanded.
struct Pencil<'a> {
    profile: &'a Profile,
    k: usize,
    high: Vec<usize>,
    low: Vec<usize>,
}

impl<'a> Pencil<'a> {
    fn new(profile: &'a Profile, k: usize) -> Self {
        let (mut high, low): (Vec<_>, Vec<_>) =
            (0..profile.heights.len()).partition(|&j| profile.heights[j] > k);
        high.sort_by_key(|&j| Reverse(profile.heights[j]));
        Self {
            profile,
            k,
            high,
            low,
        }
    }

    fn singular_part(&self) -> Result<Option<Change>, ReductionError> {
        // With independent H, a polynomial kernel vector exists iff im(H)
        // meets J W nontrivially. Comparing successive coefficients gives
        // W_0 = 0, W_{s+1} = {u : L u in im(H) + J W_s}. This chain grows
        // strictly until an intersection or a fixed point certifies the test.
        let mut space = Vec::new();
        loop {
            check_cancelled()?;
            let echelon = self.staircase(&space)?;
            let split = self.high.len() + space.len();
            let independent = echelon
                .pivots
                .iter()
                .enumerate()
                .take_while(|(i, j)| *i == **j)
                .count();
            if independent < self.high.len() {
                let relations = self.relations(&echelon, &self.high, 0);
                return Ok(Some(Change::Normalize(relations)));
            }
            if independent < split {
                return Ok(Some(Change::Shear(space)));
            }
            let next = self.relations(&echelon, &self.low, split);
            if next.len() == space.len() {
                return Ok(None);
            }
            space = next;
        }
    }

    fn staircase(
        &self,
        space: &[Direction],
    ) -> Result<ExactFieldRref<BigRational>, ReductionError> {
        let n = self.profile.heights.len();
        let split = self.high.len() + space.len();
        let matrix = DenseMatrix::from_fn(n, n + space.len(), |i, j| {
            if j < self.high.len() {
                return self.profile.leading[(i, self.high[j])].clone();
            }
            if j < split {
                return if self.profile.heights[i] <= self.k {
                    space[j - self.high.len()].coefficients[i].clone()
                } else {
                    BigRational::zero()
                };
            }
            let col = self.low[j - split];
            if self.profile.heights[col] == self.k {
                self.profile.leading[(i, col)].clone()
            } else {
                BigRational::zero()
            }
        })?;
        Ok(exact_field::rref_with(&BigRational::zero(), matrix)?)
    }

    // Free columns give a basis already completed by the pivot coordinates.
    // Keep the high coefficients of each lift; the old W part is immaterial.
    fn relations(
        &self,
        echelon: &ExactFieldRref<BigRational>,
        columns: &[usize],
        offset: usize,
    ) -> Vec<Direction> {
        let mut basis = Vec::new();
        for (j, &column) in columns.iter().enumerate() {
            let free = j + offset;
            let Err(before) = echelon.pivots.binary_search(&free) else {
                continue;
            };
            let mut coefficients = vec![BigRational::zero(); self.profile.heights.len()];
            coefficients[column] = BigRational::one();
            for (row, &pivot) in echelon.pivots[..before].iter().enumerate() {
                if pivot < self.high.len() {
                    coefficients[self.high[pivot]] = -&echelon.matrix[(row, free)];
                } else if pivot >= offset {
                    coefficients[columns[pivot - offset]] = -&echelon.matrix[(row, free)];
                }
            }
            basis.push(Direction {
                column,
                coefficients,
            });
        }
        basis
    }
}

struct Direction {
    column: usize,
    coefficients: Vec<BigRational>,
}

enum Change {
    // Cancel dependent high columns with polynomial multiples of taller pivots.
    Normalize(Vec<Direction>),
    // Keep W fixed and multiply its complement by z. Invariance of W modulo
    // im(H) bounds the low columns by k, and projecting H off W loses rank,
    // so a height drops immediately or at the next normalization.
    Shear(Vec<Direction>),
}

impl Change {
    /// Materialize both G and theta(G) directly from their monomial entries.
    fn gauge(
        self,
        heights: &[usize],
        k: usize,
        z: &RationalFunction,
    ) -> Result<(RationalFunctionMatrix, RationalFunctionMatrix), ReductionError> {
        let n = heights.len();
        let mut entries = vec![RationalFunction::zero(); n * n];
        let mut derivatives = entries.clone();
        let shear = matches!(self, Self::Shear(_));
        for i in 0..n {
            let index = i * n + i;
            if shear {
                entries[index] = z.clone();
                derivatives[index] = z.clone();
            } else {
                entries[index] = RationalFunction::one();
            }
        }
        let (Self::Normalize(basis) | Self::Shear(basis)) = self;
        for Direction {
            column,
            coefficients,
        } in basis
        {
            check_cancelled()?;
            let target = if shear { k } else { heights[column] };
            for (row, coefficient) in coefficients.into_iter().enumerate() {
                if coefficient.is_zero() {
                    continue;
                }
                let index = row * n + column;
                let power = heights[row].saturating_sub(target);
                let power =
                    u32::try_from(power).map_err(|_| RationalFunctionError::ExponentOverflow)?;
                let value = RationalFunction::from_rational(coefficient).mul(&z.pow(power)?)?;
                let weight =
                    RationalFunction::from_rational(BigRational::from_integer(power.into()));
                derivatives[index] = value.mul(&weight)?;
                entries[index] = value;
            }
        }
        Ok((
            RationalFunctionMatrix::new(n, n, entries)?,
            RationalFunctionMatrix::new(n, n, derivatives)?,
        ))
    }
}
