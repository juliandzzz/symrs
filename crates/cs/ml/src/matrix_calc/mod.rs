//! Shape-checked, noncommutative, dimension-free matrix expressions and AD.
//! Derivatives are on the common open domain of the original expression and its
//! operations (in particular, nonsingular inverses, positive determinants for
//! real log-determinants, and differentiable activation points). Scalar constants
//! are independent of matrix variables. A scalar-valued expression has shape 1×1.

mod differentiate;
mod layers;
mod network;
mod realize;
mod shape;
mod tensor;

use std::sync::Arc;

use num_rational::BigRational;
use num_traits::Zero;
use symrs::{Expr, ExprError, SymbolicMatrixError};
use thiserror::Error;

pub use network::*;
pub use realize::MatrixBindings;
pub use shape::{Dimension, Shape};
use tensor::AxisOrder;
pub use tensor::TensorExpr;

/// Identity of a formal input; the shape is part of the key.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct MatrixVar {
    pub name: String,
    pub shape: Shape,
}

/// Immutable expression DAG with statically checked *symbolic* extents.
#[derive(Clone, Debug)]
pub struct MatrixExpr(Arc<Node<MatrixExpr>>);

/// Borrowed mathematical operation at the root of a matrix expression.
#[derive(Clone, Copy, Debug)]
pub enum MatrixExprView<'a> {
    Variable(&'a MatrixVar),
    Fill(&'a Expr),
    Extent(&'a Dimension),
    Identity,
    Add(&'a MatrixExpr, &'a MatrixExpr),
    Matmul(&'a MatrixExpr, &'a MatrixExpr),
    Hadamard(&'a MatrixExpr, &'a MatrixExpr),
    Kronecker(&'a MatrixExpr, &'a MatrixExpr),
    /// Left-factor adjoint supplied the right factor and cotangent of the product.
    KroneckerAdjointLeft(&'a MatrixExpr, &'a MatrixExpr),
    /// Right-factor adjoint supplied the left factor and cotangent of the product.
    KroneckerAdjointRight(&'a MatrixExpr, &'a MatrixExpr),
    Transpose(&'a MatrixExpr),
    Inverse(&'a MatrixExpr),
    Trace(&'a MatrixExpr),
    LogDet(&'a MatrixExpr),
    Elementwise(&'a ScalarMap, &'a MatrixExpr),
    Reindex {
        source: &'a MatrixExpr,
        /// Row-major source tensor extents.
        axes: &'a [Dimension],
        /// Destination axes expressed as zero-based source indices.
        order: &'a [usize],
    },
}

/// A common scalar function applied independently to each entry.
#[derive(Clone, Debug)]
pub enum ScalarMap {
    Exp,
    Log,
    Abs,
    Power(BigRational),
}

#[derive(Debug, Error)]
pub enum MatrixCalcError {
    #[error("incompatible matrix shapes")]
    ShapeMismatch,
    #[error("invalid tensor axis permutation or matrix split")]
    AxisOrder,
    #[error("contracted axes must be in range and used exactly once")]
    AxisContraction,
    #[error("no value for dimension {0}")]
    UnboundDimension(String),
    #[error("no value for matrix {0}")]
    UnboundMatrix(String),
    #[error("matrix extent does not fit the index type")]
    DimensionOverflow,
    #[error("real logarithm requires positive input")]
    NonPositiveLog,
    #[error(transparent)]
    Scalar(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

#[derive(Debug)]
struct Node<T> {
    shape: Shape,
    op: Op<T>,
}

#[derive(Clone, Debug)]
enum Op<T> {
    Variable(MatrixVar),
    Fill(Expr),
    Extent(Dimension),
    Identity,
    Add(T, T),
    Matmul(T, T),
    Hadamard(T, T),
    Tensor(KronMap, T, T),
    Transpose(T),
    Inverse(T),
    Trace(T),
    LogDet(T),
    Map(ScalarMap, T),
    Reindex(AxisOrder, T),
}

/// Three contractions of the same trilinear form <A⊗B,C>.
#[derive(Clone, Debug)]
struct KronMap {
    a: Shape,
    b: Shape,
    target: Slot,
}

#[derive(Clone, Copy, Debug)]
enum Slot {
    A,
    B,
    Product,
}

impl MatrixVar {
    pub fn new(name: impl Into<String>, shape: Shape) -> Self {
        Self {
            name: name.into(),
            shape,
        }
    }
}

impl MatrixExpr {
    pub fn variable(variable: MatrixVar) -> Self {
        Self::node(variable.shape.clone(), Op::Variable(variable))
    }

    pub fn fill(shape: Shape, value: Expr) -> Self {
        Self::node(shape, Op::Fill(value))
    }

    /// A named or fixed extent as an exact scalar matrix (e.g. attention head width).
    pub fn extent(size: Dimension) -> Self {
        Self::node(Shape::scalar(), Op::Extent(size))
    }

    pub fn identity(size: Dimension) -> Self {
        Self::node(Shape::square(size), Op::Identity)
    }

    pub fn shape(&self) -> &Shape {
        &self.0.shape
    }

    /// Inspects the root operation without evaluating the expression or cloning the DAG.
    pub fn view(&self) -> MatrixExprView<'_> {
        use MatrixExprView as View;
        match self.op() {
            Op::Variable(variable) => View::Variable(variable),
            Op::Fill(value) => View::Fill(value),
            Op::Extent(size) => View::Extent(size),
            Op::Identity => View::Identity,
            Op::Add(a, b) => View::Add(a, b),
            Op::Matmul(a, b) => View::Matmul(a, b),
            Op::Hadamard(a, b) => View::Hadamard(a, b),
            Op::Tensor(map, a, b) => match map.target {
                Slot::Product => View::Kronecker(a, b),
                Slot::A => View::KroneckerAdjointLeft(a, b),
                Slot::B => View::KroneckerAdjointRight(a, b),
            },
            Op::Transpose(a) => View::Transpose(a),
            Op::Inverse(a) => View::Inverse(a),
            Op::Trace(a) => View::Trace(a),
            Op::LogDet(a) => View::LogDet(a),
            Op::Map(map, a) => View::Elementwise(map, a),
            Op::Reindex(layout, source) => {
                let (axes, order) = layout.source_permutation();
                View::Reindex {
                    source,
                    axes,
                    order,
                }
            }
        }
    }

    pub fn plus(&self, rhs: &Self) -> Result<Self, MatrixCalcError> {
        self.same_shape(rhs)?;
        Ok(self.add_unchecked(rhs))
    }

    pub fn matmul(&self, rhs: &Self) -> Result<Self, MatrixCalcError> {
        if self.shape().cols != rhs.shape().rows {
            return Err(MatrixCalcError::ShapeMismatch);
        }
        Ok(self.mul_unchecked(rhs))
    }

    pub fn hadamard(&self, rhs: &Self) -> Result<Self, MatrixCalcError> {
        self.same_shape(rhs)?;
        Ok(self.had_unchecked(rhs))
    }

    pub fn kronecker(&self, rhs: &Self) -> Self {
        let map = KronMap {
            a: self.shape().clone(),
            b: rhs.shape().clone(),
            target: Slot::Product,
        };
        Self::tensor(&map, self, rhs)
    }

    pub fn scale(&self, coefficient: Expr) -> Self {
        Self::fill(Shape::scalar(), coefficient).kronecker(self)
    }

    pub fn transpose(&self) -> Self {
        if let Op::Transpose(parent) = self.op() {
            return parent.clone();
        }
        Self::node(self.shape().transposed(), Op::Transpose(self.clone()))
    }

    pub fn inverse(&self) -> Result<Self, MatrixCalcError> {
        self.square()?;
        Ok(Self::node(self.shape().clone(), Op::Inverse(self.clone())))
    }

    pub fn trace(&self) -> Result<Self, MatrixCalcError> {
        self.square()?;
        Ok(Self::node(Shape::scalar(), Op::Trace(self.clone())))
    }

    pub fn logdet(&self) -> Result<Self, MatrixCalcError> {
        self.square()?;
        Ok(Self::node(Shape::scalar(), Op::LogDet(self.clone())))
    }

    /// Applies a scalar function, validating and reducing rational exponents at the boundary.
    pub fn elementwise(&self, map: ScalarMap) -> Result<Self, MatrixCalcError> {
        let map = match map {
            ScalarMap::Power(p) if p.denom().is_zero() => {
                return Err(ExprError::ZeroDenominator.into());
            }
            ScalarMap::Power(p) => ScalarMap::Power(p.reduced()),
            map => map,
        };
        Ok(self.map(map))
    }

    fn map(&self, map: ScalarMap) -> Self {
        Self::node(self.shape().clone(), Op::Map(map, self.clone()))
    }

    fn node(shape: Shape, op: Op<MatrixExpr>) -> Self {
        Self(Arc::new(Node { shape, op }))
    }
    fn op(&self) -> &Op<MatrixExpr> {
        &self.0.op
    }
    fn id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    fn same_shape(&self, rhs: &Self) -> Result<(), MatrixCalcError> {
        if self.shape() != rhs.shape() {
            return Err(MatrixCalcError::ShapeMismatch);
        }
        Ok(())
    }

    fn square(&self) -> Result<(), MatrixCalcError> {
        if self.shape().rows != self.shape().cols {
            return Err(MatrixCalcError::ShapeMismatch);
        }
        Ok(())
    }

    fn add_unchecked(&self, rhs: &Self) -> Self {
        Self::node(self.shape().clone(), Op::Add(self.clone(), rhs.clone()))
    }

    fn mul_unchecked(&self, rhs: &Self) -> Self {
        let out = Shape::new(self.shape().rows.clone(), rhs.shape().cols.clone());
        Self::node(out, Op::Matmul(self.clone(), rhs.clone()))
    }

    fn had_unchecked(&self, rhs: &Self) -> Self {
        Self::node(
            self.shape().clone(),
            Op::Hadamard(self.clone(), rhs.clone()),
        )
    }
}

impl MatrixExpr {
    fn tensor(map: &KronMap, x: &Self, y: &Self) -> Self {
        let out = match map.target {
            Slot::A => map.a.clone(),
            Slot::B => map.b.clone(),
            Slot::Product => map.a.product(&map.b),
        };
        MatrixExpr::node(out, Op::Tensor(map.clone(), x.clone(), y.clone()))
    }
}

#[cfg(test)]
mod tests;
