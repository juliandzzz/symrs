//! Row-major matricizations of arbitrary-rank real tensors.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use super::{Dimension, MatrixCalcError, MatrixExpr, Op, Shape};

/// A tensor view of a matrix DAG. Axes are ordered, even when two extents
/// have the same size. No concrete entries or flattened Jacobian are required.
#[derive(Clone, Debug)]
pub struct TensorExpr {
    axes: Vec<Dimension>,
    storage: MatrixExpr,
}

/// Destination axes list source indices, as in a row-major transpose.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub(super) struct AxisOrder {
    axes: Vec<Dimension>,
    order: Vec<usize>,
}

impl TensorExpr {
    /// Interpret the entries of `storage` in row-major order on `axes`. The
    /// empty axis list denotes a scalar; dimension products must agree exactly.
    pub fn from_matrix(axes: Vec<Dimension>, storage: MatrixExpr) -> Result<Self, MatrixCalcError> {
        if product(&axes) != storage.shape().rows.product(&storage.shape().cols) {
            return Err(MatrixCalcError::ShapeMismatch);
        }
        Ok(Self { axes, storage })
    }

    pub fn axes(&self) -> &[Dimension] {
        &self.axes
    }

    /// Underlying matrix in the displayed tensor axis order.
    pub fn matrix(&self) -> &MatrixExpr {
        &self.storage
    }

    /// Permute axes, placing the first `row_axes` on rows and the rest on columns.
    pub fn unfold(&self, order: &[usize], row_axes: usize) -> Result<MatrixExpr, MatrixCalcError> {
        if row_axes > self.axes.len() || !permutation(order, self.axes.len()) {
            return Err(MatrixCalcError::AxisOrder);
        }
        Ok(self.unfold_valid(order, row_axes))
    }

    /// Sum over matched pairs of equally sized axes. Free left axes precede
    /// free right axes, each in original order. An empty pairing is an outer
    /// product; contracting all axes produces a scalar.
    pub fn contract(&self, rhs: &Self, pairs: &[(usize, usize)]) -> Result<Self, MatrixCalcError> {
        let mut left = vec![false; self.axes.len()];
        let mut right = vec![false; rhs.axes.len()];
        for &(i, j) in pairs {
            if i >= left.len() || j >= right.len() || left[i] || right[j] {
                return Err(MatrixCalcError::AxisContraction);
            }
            if self.axes[i] != rhs.axes[j] {
                return Err(MatrixCalcError::ShapeMismatch);
            }
            left[i] = true;
            right[j] = true;
        }
        let left_free: Vec<_> = (0..left.len()).filter(|&i| !left[i]).collect();
        let right_free: Vec<_> = (0..right.len()).filter(|&i| !right[i]).collect();
        let lhs_order: Vec<_> = left_free
            .iter()
            .copied()
            .chain(pairs.iter().map(|p| p.0))
            .collect();
        let rhs_order: Vec<_> = pairs
            .iter()
            .map(|p| p.1)
            .chain(right_free.iter().copied())
            .collect();
        let a = self.unfold_valid(&lhs_order, left_free.len());
        let b = rhs.unfold_valid(&rhs_order, pairs.len());
        let axes = left_free
            .into_iter()
            .map(|i| self.axes[i].clone())
            .chain(right_free.into_iter().map(|j| rhs.axes[j].clone()))
            .collect();
        Ok(Self {
            axes,
            storage: a.mul_unchecked(&b),
        })
    }

    fn unfold_valid(&self, order: &[usize], split: usize) -> MatrixExpr {
        let new_axes: Vec<_> = order.iter().map(|&i| self.axes[i].clone()).collect();
        let shape = Shape::new(product(&new_axes[..split]), product(&new_axes[split..]));
        if self.storage.shape() == &shape && order.iter().copied().eq(0..order.len()) {
            return self.storage.clone();
        }
        let permutation = AxisOrder {
            axes: self.axes.clone(),
            order: order.to_vec(),
        };
        MatrixExpr::node(shape, Op::Reindex(permutation, self.storage.clone()))
    }
}

impl AxisOrder {
    pub(super) fn source_permutation(&self) -> (&[Dimension], &[usize]) {
        (&self.axes, &self.order)
    }

    pub(super) fn inverse(&self) -> Self {
        let mut order = vec![0; self.order.len()];
        for (i, &j) in self.order.iter().enumerate() {
            order[j] = i;
        }
        Self {
            axes: self.order.iter().map(|&j| self.axes[j].clone()).collect(),
            order,
        }
    }

    /// (extent, source stride, destination stride), indexed by source axis.
    pub(super) fn strides(
        &self,
        sizes: &BTreeMap<String, NonZeroUsize>,
    ) -> Result<Vec<(usize, usize, usize)>, MatrixCalcError> {
        let mut strides = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            strides.push((axis.realize(sizes)?, 0, 0));
        }
        let mut step = 1_usize;
        for (size, from, _) in strides.iter_mut().rev() {
            *from = step;
            step = step
                .checked_mul(*size)
                .ok_or(MatrixCalcError::DimensionOverflow)?;
        }
        step = 1;
        for &j in self.order.iter().rev() {
            strides[j].2 = step;
            step = step
                .checked_mul(strides[j].0)
                .ok_or(MatrixCalcError::DimensionOverflow)?;
        }
        Ok(strides)
    }
}

fn product(axes: &[Dimension]) -> Dimension {
    axes.iter()
        .fold(Dimension::one(), |acc, axis| acc.product(axis))
}

fn permutation(order: &[usize], rank: usize) -> bool {
    let mut seen = vec![false; rank];
    order.len() == rank
        && order
            .iter()
            .all(|&j| j < rank && !std::mem::replace(&mut seen[j], true))
}
