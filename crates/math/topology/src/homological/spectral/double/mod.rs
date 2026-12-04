//! Bigraded differentials and their signed, column-filtered total chain complex.

use std::ops::Range;

use symrs_algebra::linear::normal_forms::DenseMatrix;

use crate::field::ExactField;
use crate::matrix::{matrix, reduction::product};
use crate::{Result, TopologyError};

use super::super::chain::ChainComplex;
use super::super::ring::checked_normalize;

/// The horizontal and vertical matrices out of one bidegree.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DoubleCell<T> {
    pub horizontal: DenseMatrix<T>,
    pub vertical: DenseMatrix<T>,
}

/// Bounded first-quadrant double complex over an exact field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DoubleComplex<F: ExactField> {
    total: ChainComplex<F>,
    blocks: Vec<Vec<Block>>,
}

impl<F: ExactField> DoubleComplex<F> {
    /// `columns[p][q]` describes C_(p,q); missing entries are zero.
    ///
    /// Horizontal and vertical boundaries lower p and q, respectively, and
    /// must commute. The total differential is d_h + (-1)^p d_v.
    pub fn new(field: F, columns: Vec<Vec<DoubleCell<F::Scalar>>>) -> Result<Self> {
        let columns = normalize(field, columns)?;
        validate(field, &columns)?;
        let (dimensions, blocks) = layout(&columns)?;
        let boundaries = (1..dimensions.len())
            .map(|n| {
                matrix(dimensions[n - 1], dimensions[n], |r, c| {
                    let (p, j) = locate(&blocks[n], c);
                    let (prior, i) = locate(&blocks[n - 1], r);
                    let cell = &columns[p][n - p];
                    if p.checked_sub(1) == Some(prior) {
                        cell.horizontal[(i, j)].clone()
                    } else if p == prior {
                        let value = &cell.vertical[(i, j)];
                        if p.is_multiple_of(2) {
                            value.clone()
                        } else {
                            field.sub(&field.zero(), value)
                        }
                    } else {
                        field.zero()
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let total = ChainComplex::new(field, dimensions, boundaries)?;
        Ok(Self { total, blocks })
    }

    /// Summands within total degree are ordered by increasing p.
    pub fn total_complex(&self) -> &ChainComplex<F> {
        &self.total
    }

    pub fn dimension(&self, p: usize, q: usize) -> usize {
        p.checked_add(q)
            .and_then(|n| self.blocks.get(n))
            .and_then(|blocks| {
                blocks
                    .binary_search_by_key(&p, |block| block.p)
                    .ok()
                    .map(|i| blocks[i].range.len())
            })
            .unwrap_or(0)
    }

    pub(super) fn bidegrees(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.blocks
            .iter()
            .enumerate()
            .flat_map(|(n, blocks)| blocks.iter().map(move |block| (block.p, n - block.p)))
    }

    pub(super) fn prefix(&self, n: usize, p: Option<usize>) -> usize {
        let (Some(p), Some(blocks)) = (p, self.blocks.get(n)) else {
            return 0;
        };
        let end = blocks.partition_point(|block| block.p <= p);
        end.checked_sub(1).map_or(0, |i| blocks[i].range.end)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Block {
    p: usize,
    range: Range<usize>,
}

fn normalize<F: ExactField>(
    field: F,
    columns: Vec<Vec<DoubleCell<F::Scalar>>>,
) -> Result<Vec<Vec<DoubleCell<F::Scalar>>>> {
    columns
        .into_iter()
        .map(|column| {
            column
                .into_iter()
                .map(|cell| {
                    Ok(DoubleCell {
                        horizontal: checked_normalize(field, &cell.horizontal)?,
                        vertical: checked_normalize(field, &cell.vertical)?,
                    })
                })
                .collect()
        })
        .collect()
}

fn validate<F: ExactField>(field: F, columns: &[Vec<DoubleCell<F::Scalar>>]) -> Result<()> {
    let dimension = |p: Option<usize>, q: Option<usize>| {
        p.and_then(|p| columns.get(p))
            .and_then(|column| q.and_then(|q| column.get(q)))
            .map_or(0, |cell| cell.horizontal.cols())
    };
    for (p, column) in columns.iter().enumerate() {
        for (q, cell) in column.iter().enumerate() {
            if cell.vertical.cols() != cell.horizontal.cols()
                || cell.horizontal.rows() != dimension(p.checked_sub(1), Some(q))
                || cell.vertical.rows() != dimension(Some(p), q.checked_sub(1))
            {
                return Err(TopologyError::InvalidDoubleComplex { p, q });
            }
        }
    }
    let is_zero = |m: &DenseMatrix<F::Scalar>| m.as_slice().iter().all(|v| field.is_zero(v));
    for (p, column) in columns.iter().enumerate() {
        for (q, cell) in column.iter().enumerate() {
            let left = p.checked_sub(1).and_then(|i| columns[i].get(q));
            let down = q.checked_sub(1).map(|i| &column[i]);
            if let Some(left) = left
                && !is_zero(&product(field, &left.horizontal, &cell.horizontal)?)
            {
                return Err(TopologyError::InvalidDoubleComplex { p, q });
            }
            if let Some(down) = down
                && !is_zero(&product(field, &down.vertical, &cell.vertical)?)
            {
                return Err(TopologyError::InvalidDoubleComplex { p, q });
            }
            let down_left = down
                .map(|d| product(field, &d.horizontal, &cell.vertical))
                .transpose()?;
            let left_down = left
                .map(|l| product(field, &l.vertical, &cell.horizontal))
                .transpose()?;
            let commutes = match (&down_left, &left_down) {
                (Some(a), Some(b)) => a == b,
                (Some(a), None) | (None, Some(a)) => is_zero(a),
                (None, None) => true,
            };
            if !commutes {
                return Err(TopologyError::InvalidDoubleComplex { p, q });
            }
        }
    }
    Ok(())
}

fn layout<T>(columns: &[Vec<DoubleCell<T>>]) -> Result<(Vec<usize>, Vec<Vec<Block>>)> {
    let mut dimensions = Vec::<usize>::new();
    let mut blocks = Vec::<Vec<Block>>::new();
    for (p, column) in columns.iter().enumerate() {
        for (q, cell) in column.iter().enumerate() {
            let rank = cell.horizontal.cols();
            if rank == 0 {
                continue;
            }
            let n = p.checked_add(q).ok_or(TopologyError::SizeOverflow)?;
            let len = n.checked_add(1).ok_or(TopologyError::SizeOverflow)?;
            if len > dimensions.len() {
                dimensions
                    .try_reserve(len - dimensions.len())
                    .map_err(|_| TopologyError::SizeOverflow)?;
                blocks
                    .try_reserve(len - blocks.len())
                    .map_err(|_| TopologyError::SizeOverflow)?;
                dimensions.resize(len, 0);
                blocks.resize_with(len, Vec::new);
            }
            let start = dimensions[n];
            let end = start.checked_add(rank).ok_or(TopologyError::SizeOverflow)?;
            dimensions[n] = end;
            blocks[n].push(Block {
                p,
                range: start..end,
            });
        }
    }
    Ok((dimensions, blocks))
}

fn locate(blocks: &[Block], index: usize) -> (usize, usize) {
    let block = &blocks[blocks.partition_point(|block| block.range.end <= index)];
    (block.p, index - block.range.start)
}
