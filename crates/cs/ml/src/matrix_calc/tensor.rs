//! Row-major matricizations of arbitrary-rank real tensors.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;

use symrs::math::structures::tensor_ir::{self, IndexId, TensorError, TensorExpr as Tensor, Unary};

use super::{
    Dimension, KronMap, MatrixCalcError, MatrixExpr, MatrixVar, Op, ScalarMap, Shape, Slot,
};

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

    /// Lower this view to its true tensor rank, including rank zero for scalars.
    pub fn to_tensor_ir(&self) -> Result<Tensor, MatrixCalcError> {
        Ok(self.storage.to_tensor_ir()?.reshape(self.axes.clone())?)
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

impl MatrixVar {
    /// Rank-two tensor variable with the same name and symbolic shape.
    #[must_use]
    pub fn to_tensor_ir(&self) -> Tensor {
        Tensor::variable(&self.name, self.shape.axes())
    }
}

impl MatrixExpr {
    /// Lower the matrix DAG once per shared node, preserving row-major order.
    /// Even a scalar matrix has two axes: reshape it to `vec![]` for scalar AD.
    ///
    /// # Errors
    /// Rejects matrix-only operators and assumptions rather than dropping guards.
    pub fn to_tensor_ir(&self) -> Result<Tensor, MatrixCalcError> {
        symrs::check_cancelled()?;
        let mut tensors = HashMap::new();
        for node in self.postorder() {
            symrs::check_cancelled()?;
            tensors.insert(node.id(), node.lower_tensor(&tensors)?);
        }
        Ok(tensors.remove(&self.id()).expect("postorder includes root"))
    }

    fn lower_tensor(&self, tensors: &HashMap<usize, Tensor>) -> tensor_ir::Result<Tensor> {
        let get = |child: &Self| &tensors[&child.id()];
        let axes = || self.shape().axes();
        match self.op() {
            Op::Variable(input) => Ok(input.to_tensor_ir()),
            Op::Fill(value) => Tensor::ones(axes()).scale(&Tensor::scalar(value.clone())),
            Op::Extent(dim) => Tensor::extent(dim.clone()).reshape(axes()),
            Op::Identity => Ok(Tensor::delta(self.shape().rows.clone())),
            Op::Add(x, y) => get(x).add(get(y)),
            Op::Matmul(x, y) => get(x).matmul(get(y)),
            Op::Scale(c, x) => get(x).scale(&Tensor::scalar(c.clone())),
            Op::Hadamard(x, y) => get(x).hadamard(get(y)),
            Op::Tensor(map, x, y) => map.contract(get(x), get(y))?.reshape(axes()),
            Op::Transpose(x) => get(x).transpose(),
            Op::Inverse(x) => get(x).inverse(),
            Op::Trace(x) => get(x).trace()?.reshape(axes()),
            Op::LogDet(x) => get(x).logdet()?.reshape(axes()),
            Op::Softmax(x) => get(x).softmax(1),
            Op::Map(map, x) => Ok(get(x).map(match map {
                ScalarMap::Exp => Unary::Exp,
                ScalarMap::Log => Unary::Log,
                ScalarMap::Abs => Unary::Abs,
                ScalarMap::Power(p) => Unary::Pow(p.clone()),
            })),
            Op::Reindex(order, x) => get(x)
                .reshape(order.axes.clone())?
                .permute(&order.order)?
                .reshape(axes()),
            Op::AttributedVariable(..) | Op::Restricted { .. } => Err(TensorError::Unsupported(
                "matrix assumptions and domain guards require MatrixBindings",
            )),
            Op::Block(_) | Op::BlockSlice { .. } => Err(TensorError::Unsupported(
                "block assembly and slicing require MatrixBindings",
            )),
            Op::MatrixPower(..) | Op::Sylvester(..) => Err(TensorError::Unsupported(
                "spectral matrix operations require MatrixBindings",
            )),
        }
    }
}

impl Shape {
    fn axes(&self) -> Vec<Dimension> {
        vec![self.rows.clone(), self.cols.clone()]
    }
}

impl KronMap {
    fn contract(&self, x: &Tensor, y: &Tensor) -> tensor_ir::Result<Tensor> {
        // The row-major Kronecker layout is C[i,k,j,l] = A[i,j] B[k,l].
        let [i, k, j, l] = [0, 1, 2, 3].map(IndexId);
        let a = vec![i, j];
        let b = vec![k, l];
        let c = vec![i, k, j, l];
        if self.target == Slot::Product {
            return Tensor::einsum(vec![(x.clone(), a), (y.clone(), b)], &c);
        }
        let packed = y.reshape(vec![
            self.a.rows.clone(),
            self.b.rows.clone(),
            self.a.cols.clone(),
            self.b.cols.clone(),
        ])?;
        let (factor, output) = if self.target == Slot::A {
            (b, a)
        } else {
            (a, b)
        };
        Tensor::einsum(vec![(x.clone(), factor), (packed, c)], &output)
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

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::Expr;
    use symrs::math::structures::tensor_ir::TensorBindings;

    #[test]
    fn tensor_view_preserves_noncontiguous_free_axes_and_scalar_rank() -> Result<(), MatrixCalcError>
    {
        let two = Dimension::one().plus(&Dimension::one());
        let three = two.plus(&Dimension::one());
        let a = MatrixVar::new("A", Shape::new(two.clone(), three.product(&two)));
        let x = TensorExpr::from_matrix(
            vec![two.clone(), three.clone(), two.clone()],
            MatrixExpr::variable(a.clone()),
        )?;
        let w = TensorExpr::from_matrix(vec![two.clone(), two.clone()], MatrixExpr::identity(two))?;
        let trace = x.contract(&w, &[(2, 0), (0, 1)])?;
        let mut env = TensorBindings::default();
        env.bind(&a.to_tensor_ir(), (0..12).map(Expr::integer).collect())?;
        let vector = trace.to_tensor_ir()?;
        assert_eq!(vector.axes(), &[three]);
        assert_eq!(env.evaluate(&vector)?, [7, 11, 15].map(Expr::integer));
        let scalar = trace.contract(&trace, &[(0, 0)])?.to_tensor_ir()?;
        assert_eq!(scalar.rank(), 0);
        assert_eq!(env.evaluate(&scalar)?, [Expr::integer(395)]);
        Ok(())
    }

    #[test]
    fn kronecker_gradients_agree_before_and_after_lowering() -> Result<(), MatrixCalcError> {
        let two = Dimension::one().plus(&Dimension::one());
        let a = MatrixVar::new("A", Shape::new(two.clone(), Dimension::one()));
        let b = MatrixVar::new("B", Shape::new(Dimension::one(), two));
        let loss = MatrixExpr::variable(a.clone())
            .kronecker(&MatrixExpr::variable(b.clone()))
            .frobenius_norm_squared();
        let mut env = TensorBindings::default();
        env.bind(&a.to_tensor_ir(), vec![Expr::integer(1), Expr::integer(-2)])?;
        env.bind(&b.to_tensor_ir(), vec![Expr::integer(3), Expr::integer(4)])?;
        let scalar = loss.to_tensor_ir()?.reshape(vec![])?;
        for (parameter, expected) in [(&a, [50, -100]), (&b, [30, 40])] {
            let matrix_gradient = loss.gradient(parameter)?.to_tensor_ir()?;
            let tensor_gradient = scalar.gradient(&parameter.to_tensor_ir())?;
            assert_eq!(env.evaluate(&matrix_gradient)?, expected.map(Expr::integer));
            assert_eq!(env.evaluate(&tensor_gradient)?, expected.map(Expr::integer));
        }
        Ok(())
    }

    #[test]
    fn lowering_cannot_erase_matrix_domain_guards() -> Result<(), MatrixCalcError> {
        let var = MatrixVar::new("X", Shape::scalar());
        let log = MatrixExpr::variable(var.clone()).elementwise(ScalarMap::Log)?;
        assert!(matches!(
            log.gradient(&var)?.to_tensor_ir(),
            Err(MatrixCalcError::Tensor(TensorError::Unsupported(_)))
        ));
        Ok(())
    }
}
