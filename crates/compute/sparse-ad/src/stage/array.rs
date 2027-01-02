//! Fixed-shape expressions. Array operations stay shared until a stage is traced.

use std::{borrow::Cow, collections::HashMap, mem, sync::Arc};

use symrs::math::{SymbolicExprMatrix as Matrix, SymbolicMatrixError, simplify_full};
use symrs_core::{Expr, check_cancelled};

/// An immutable array expression. Cloning shares the entire subgraph.
#[derive(Clone)]
pub struct StageArray(Arc<Node>);

impl StageArray {
    /// A rectangular array of exact scalar expressions.
    pub fn from_rows(rows: Vec<Vec<Expr>>) -> Result<Self, SymbolicMatrixError> {
        Matrix::from_rows(rows).map(Self::from)
    }

    pub fn shape(&self) -> (usize, usize) {
        self.0.shape
    }

    /// Elementwise addition. Broadcasting is explicit in the stage input layout.
    pub fn plus(&self, rhs: &Self) -> Result<Self, SymbolicMatrixError> {
        let (left_rows, left_columns) = self.shape();
        let (right_rows, right_columns) = rhs.shape();
        if self.shape() != rhs.shape() {
            return Err(SymbolicMatrixError::ShapeMismatch {
                left_rows,
                left_columns,
                right_rows,
                right_columns,
            });
        }
        Ok(Self::node(
            self.shape(),
            Op::Add,
            vec![self.clone(), rhs.clone()],
        ))
    }

    /// Matrix product. Sparsity and exact constant folding are handled by the
    /// symbolic matrix engine rather than emitting dense products with zero.
    pub fn matmul(&self, rhs: &Self) -> Result<Self, SymbolicMatrixError> {
        let (left_rows, left_columns) = self.shape();
        let (right_rows, right_columns) = rhs.shape();
        if left_columns != right_rows {
            return Err(SymbolicMatrixError::MultiplicationShapeMismatch {
                left_rows,
                left_columns,
                right_rows,
                right_columns,
            });
        }
        Ok(Self::node(
            (left_rows, right_columns),
            Op::Product,
            vec![self.clone(), rhs.clone()],
        ))
    }

    /// Apply a unary symbolic function to **all** entries, including implicit zeros.
    #[must_use]
    pub fn apply(&self, name: impl Into<String>) -> Self {
        Self::node(self.shape(), Op::Apply(name.into()), vec![self.clone()])
    }

    /// Reduce both array axes, producing one scalar per stage.
    #[must_use]
    pub fn sum(&self) -> Self {
        Self::node((1, 1), Op::Sum, vec![self.clone()])
    }

    /// Scalarize one stage in row-major order. Each shared array node is
    /// evaluated once; each distinct scalar output is simplified once.
    pub fn expressions(&self) -> Result<Vec<Expr>, SymbolicMatrixError> {
        check_cancelled()?;
        let (rows, columns) = self.shape();
        let mut result = Vec::new();
        let overflow = || SymbolicMatrixError::DimensionOverflow { rows, columns };
        let count = rows.checked_mul(columns).ok_or_else(overflow)?;
        result.try_reserve_exact(count).map_err(|_| overflow())?;
        let matrix = self.materialize()?;
        let mut common = HashMap::new();
        for i in 0..count {
            check_cancelled()?;
            let value = matrix.entry(i / columns, i % columns)?;
            let shared = common.entry(value).or_insert_with_key(|expr| {
                simplify_full(expr, None)
                    .with_conditions(matrix.domain_conditions().iter().cloned())
            });
            result.push(shared.clone());
        }
        Ok(result)
    }

    fn node(shape: (usize, usize), op: Op, inputs: Vec<Self>) -> Self {
        Self(Arc::new(Node { shape, op, inputs }))
    }

    fn materialize(&self) -> Result<Cow<'_, Matrix>, SymbolicMatrixError> {
        let mut values = HashMap::<_, Cow<'_, Matrix>>::new();
        let mut stack = vec![(self, false)];
        while let Some((array, ready)) = stack.pop() {
            check_cancelled()?;
            let key = Arc::as_ptr(&array.0);
            if values.contains_key(&key) {
                continue;
            }
            let node = &array.0;
            if !ready && !node.inputs.is_empty() {
                stack.push((array, true));
                stack.extend(node.inputs.iter().map(|operand| (operand, false)));
                continue;
            }
            let input = |i: usize| values[&Arc::as_ptr(&node.inputs[i].0)].as_ref();
            let value = match &node.op {
                Op::Leaf(matrix) => Cow::Borrowed(matrix),
                Op::Add => Cow::Owned(input(0).add(input(1))?),
                Op::Product => Cow::Owned(input(0).mul(input(1))?),
                Op::Apply(name) => Cow::Owned(apply(input(0), name)?),
                Op::Sum => Cow::Owned(sum(input(0))?),
            };
            values.insert(key, value);
        }
        Ok(values
            .remove(&Arc::as_ptr(&self.0))
            .expect("visited array root"))
    }
}

impl From<Matrix> for StageArray {
    fn from(matrix: Matrix) -> Self {
        Self::node(matrix.shape(), Op::Leaf(matrix), Vec::new())
    }
}

struct Node {
    shape: (usize, usize),
    op: Op,
    inputs: Vec<StageArray>,
}

enum Op {
    Leaf(Matrix),
    Add,
    Product,
    Apply(String),
    Sum,
}

impl Drop for Node {
    fn drop(&mut self) {
        // Taking children before releasing the last Arc also bounds stack use
        // when an unevaluated, deeply composed graph is abandoned.
        let mut pending = mem::take(&mut self.inputs);
        while let Some(StageArray(node)) = pending.pop() {
            if let Some(mut owned) = Arc::into_inner(node) {
                pending.append(&mut owned.inputs);
            }
        }
    }
}

fn apply(matrix: &Matrix, name: &str) -> Result<Matrix, SymbolicMatrixError> {
    let (rows, columns) = matrix.shape();
    let entries = (0..rows).flat_map(|r| {
        (0..columns).map(move |c| {
            let value = Expr::apply(name, [matrix[(r, c)].clone()]);
            let guarded = value.with_conditions(matrix.domain_conditions().iter().cloned());
            (r, c, guarded)
        })
    });
    Matrix::from_triplets(rows, columns, entries)
}

fn sum(matrix: &Matrix) -> Result<Matrix, SymbolicMatrixError> {
    let mut terms = Vec::with_capacity(matrix.stored_entries());
    for (_, _, value) in matrix.iter_stored() {
        check_cancelled()?;
        terms.push(value.clone());
    }
    let total = Expr::add(terms).with_conditions(matrix.domain_conditions().iter().cloned());
    Matrix::from_triplets(1, 1, [(0, 0, total)])
}
