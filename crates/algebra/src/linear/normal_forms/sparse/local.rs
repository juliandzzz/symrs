//! Carry-safe local Smith layers (arXiv:2607.05800, §§3, 6–8).
//! Exact pivot permutations replace the randomized leading-rank test.

use std::borrow::Cow;
use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::Zero;
use symrs_core::check_cancelled;

use crate::linear::exact_field::FieldError;
use crate::linear::normal_forms::wiedemann::block_wiedemann_solve;
use crate::linear::online_basis::{OnlineBasis, PivotDirection};
use crate::modular::ff_kernel::splitmix64;
use crate::{SparseMatrixZp64, Zp64};

use super::front::Front;
use super::{IntegerRow, MatrixShapeError, NormalFormError, Work, entries, image};

pub(super) fn all_components(
    input: &[IntegerRow],
    field: Zp64,
    exponent: usize,
    diagonal_len: usize,
    work: &mut Work,
) -> Result<Vec<usize>, NormalFormError> {
    let mut counts = empty_counts(exponent)?;
    if exponent != 0 && diagonal_len != 0 {
        Front::new(input)?.components(|block| {
            add_layers(block, field, block.len(), &mut counts[..exponent], work)?;
            Ok(())
        })?;
    }
    counts[exponent] = diagonal_len - counts[..exponent].iter().sum::<usize>();
    Ok(counts)
}

fn empty_counts(exponent: usize) -> Result<Vec<usize>, NormalFormError> {
    check_cancelled()?;
    let overflow = MatrixShapeError::SizeOverflow {
        rows: exponent,
        cols: 1,
    };
    let size = exponent.checked_add(1).ok_or(overflow)?;
    let mut counts = Vec::new();
    counts.try_reserve_exact(size).map_err(|_| overflow)?;
    counts.resize(size, 0);
    Ok(counts)
}

pub(super) fn multiplicities(
    matrix: &[IntegerRow],
    field: Zp64,
    exponent: usize,
    rank: usize,
    work: &mut Work,
) -> Result<Vec<usize>, NormalFormError> {
    let mut counts = empty_counts(exponent)?;
    counts[exponent] = add_layers(matrix, field, rank, &mut counts[..exponent], work)?;
    Ok(counts)
}

fn add_layers(
    matrix: &[IntegerRow],
    field: Zp64,
    mut remaining: usize,
    counts: &mut [usize],
    work: &mut Work,
) -> Result<usize, NormalFormError> {
    let exponent = counts.len();
    let mut current = Cow::Borrowed(matrix);
    for level in 0..exponent {
        if remaining == 0 || current.is_empty() {
            break;
        }
        work.charge()?;
        let width = current
            .iter()
            .filter_map(|row| row.last().map(|(j, _)| j + 1))
            .max()
            .unwrap_or(0);
        let (rows, columns) = image(&current, width, field)?.try_pivot_minor()?;
        let rank = rows.len();
        counts[level] += rank;
        remaining -= rank;
        let precision = exponent - level;
        if remaining == 0 || precision == 1 {
            break;
        }
        if rank == 0 {
            if current.iter().all(Vec::is_empty) {
                break;
            }
            for (_, value) in current.to_mut().iter_mut().flatten() {
                check_cancelled()?;
                *value /= field.characteristic();
            }
            continue;
        }
        let schur = DividedSchur::new(&current, field, rows, columns)?;
        if precision == 2 {
            let last = schur.rank(work)?;
            counts[level + 1] += last;
            remaining -= last;
            break;
        }
        current = Cow::Owned(schur.next_layer(precision, work)?);
    }
    Ok(remaining)
}

type Column<'a> = Vec<(usize, &'a BigInt)>;

// In permuted coordinates A = [B C; D E], with B invertible modulo p.
// Keep [B; D] and [C; E] by column. Zero free columns never need a solve.
struct DividedSchur<'a> {
    field: Zp64,
    block: SparseMatrixZp64,
    pivots: Vec<Column<'a>>,
    free: Vec<Column<'a>>,
    shear: Vec<u64>,
}

impl<'a> DividedSchur<'a> {
    fn new(
        matrix: &'a [IntegerRow],
        field: Zp64,
        rows: Vec<usize>,
        columns: Vec<usize>,
    ) -> Result<Self, NormalFormError> {
        let height = matrix.len();
        let rank = rows.len();
        let mut order = vec![usize::MAX; height];
        for (i, row) in rows.into_iter().enumerate() {
            order[row] = i;
        }
        for (i, entry) in order.iter_mut().filter(|x| **x == usize::MAX).enumerate() {
            *entry = rank + i;
        }
        let mut by_column = BTreeMap::<usize, Column>::new();
        for (i, j, v) in entries(matrix) {
            check_cancelled()?;
            by_column.entry(j).or_default().push((order[i], v));
        }
        let pivots: Vec<_> = columns
            .iter()
            .map(|j| by_column.remove(j).expect("pivot column"))
            .collect();
        let entries = pivots.iter().enumerate().flat_map(|(j, column)| {
            column
                .iter()
                .filter(move |&&(i, _)| i < rank)
                .map(move |&(i, x)| (i, j, field.reduce_bigint(x)))
        });
        let block = SparseMatrixZp64::try_from_triplets(field, rank, rank, entries)?
            .expect("submatrix of a valid matrix");
        let mut seed = field.characteristic() ^ rank as u64;
        let shear = if block.prefers_krylov()? {
            (1..rank)
                .map(|_| field.normalize(splitmix64(&mut seed)))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            field,
            block,
            pivots,
            free: by_column.into_values().collect(),
            shear,
        })
    }

    // At precision two, stream the oracle columns directly into an echelon
    // basis. Neither the full Schur complement nor a dense inverse is stored.
    fn rank(&self, work: &mut Work) -> Result<usize, NormalFormError> {
        let mut basis = OnlineBasis::rank_only(self.field, PivotDirection::Ascending);
        let mut stored = 0;
        for column in &self.free {
            let divided = self.column(column, 2, work)?;
            let image = divided
                .into_iter()
                .filter_map(|(i, v)| {
                    let value = self.field.reduce_bigint(&v);
                    (value != 0).then_some((i, value))
                })
                .collect();
            match basis.insert(image) {
                Ok(None) => continue,
                Ok(Some(_)) => {
                    stored += basis
                        .pivot_entry_count(basis.rank() - 1)
                        .expect("new pivot");
                    work.entries(stored)?;
                }
                Err(FieldError::Cancelled(e)) => return Err(e.into()),
                Err(FieldError::Shape(e)) => return Err(e.into()),
                Err(FieldError::Arithmetic(e)) => match e {},
                Err(FieldError::NonUnit) => unreachable!("nonzero field pivot"),
            }
        }
        Ok(basis.rank())
    }

    // At higher precision retain sparse oracle columns as *rows* for the
    // next layer. Transposition preserves all Smith multiplicities.
    fn next_layer(
        &self,
        precision: usize,
        work: &mut Work,
    ) -> Result<Vec<IntegerRow>, NormalFormError> {
        let mut rows = Vec::with_capacity(self.free.len());
        let mut entries = 0;
        for column in &self.free {
            let row = self.column(column, precision, work)?;
            entries += row.len();
            work.entries(entries)?;
            if !row.is_empty() {
                rows.push(row);
            }
        }
        Ok(rows)
    }

    fn column(
        &self,
        column: &Column<'_>,
        precision: usize,
        work: &mut Work,
    ) -> Result<Vec<(usize, BigInt)>, NormalFormError> {
        let r = self.pivots.len();
        let p = self.field.characteristic();
        let mut top = vec![BigInt::ZERO; r];
        let mut lower = BTreeMap::new();
        for &(i, v) in column {
            if i < r {
                top[i] = v.clone();
            } else {
                lower.insert(i - r, v.clone());
            }
        }
        // (C - B*y)/p^digit above, E - D*y below. Dividing the actual
        // residual, not the independent base-p digits, retains all carries.
        let mut place = BigInt::from(1u8);
        for digit in 0..precision {
            work.charge()?;
            if top.iter().all(Zero::is_zero) {
                break;
            }
            let rhs: Vec<_> = top.iter().map(|x| self.field.reduce_bigint(x)).collect();
            let correction = self.solve(&rhs, digit as u64)?;
            for (&x, pivot) in correction.iter().zip(&self.pivots) {
                if x == 0 {
                    continue;
                }
                for &(i, v) in pivot {
                    if i < r {
                        top[i] -= v * x;
                    } else {
                        *lower.entry(i - r).or_default() -= v * x * &place;
                    }
                }
            }
            for value in &mut top {
                debug_assert_eq!(self.field.reduce_bigint(value), 0);
                *value /= p;
            }
            place *= p;
            work.coefficient(&place)?;
        }
        let mut output = Vec::new();
        for (i, value) in lower {
            debug_assert_eq!(self.field.reduce_bigint(&value), 0);
            let quotient = value / p;
            if !quotient.is_zero() {
                work.coefficient(&quotient)?;
                output.push((i, quotient));
            }
        }
        Ok(output)
    }

    fn solve(&self, rhs: &[u64], digit: u64) -> Result<Vec<u64>, NormalFormError> {
        // The sampled unit bidiagonal left conditioner is invertible for
        // every seed, including over F₂. It changes no solution of Bx=b.
        let condition = |y: &mut [u64]| {
            for (i, &v) in self.shear.iter().enumerate().rev() {
                y[i + 1] = self.field.add(y[i + 1], self.field.mul(v, y[i]));
            }
        };
        if !self.shear.is_empty() {
            let mut target = rhs.to_vec();
            condition(&mut target);
            let seed = digit ^ 0x9e37_79b9_7f4a_7c15;
            if let Some(x) = block_wiedemann_solve(self.field, &target, 2, seed, |x, y| {
                self.block.apply(x, y);
                condition(y);
            })? {
                return Ok(x);
            }
        }
        // The exact rank profile proves B invertible, irrespective of an
        // unlucky block projection. Propagate cancellation, not a bad digit.
        let result = self.block.solve(rhs);
        if result.is_none() {
            symrs_core::check_cancelled_now()?;
        }
        result.ok_or_else(|| {
            MatrixShapeError::SizeOverflow {
                rows: rhs.len(),
                cols: 1,
            }
            .into()
        })
    }
}
