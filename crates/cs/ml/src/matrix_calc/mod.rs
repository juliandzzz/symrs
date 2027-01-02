//! Shape-checked, noncommutative, dimension-free matrix expressions and AD.
//! Derivatives are on the common open domain of the original expression and its
//! operations (in particular, nonsingular inverses, positive determinants for
//! real log-determinants, and differentiable activation points). Scalar constants
//! are independent of matrix variables. A scalar-valued expression has shape 1×1.

pub mod haar;
mod network;
pub mod objectives;
pub mod order;
mod realize;
mod shape;
pub mod spectral_calculus;
mod spectral_power;
mod symbolic;
mod tensor;
pub mod trace_sos;
pub mod witness;

use num_traits::{One, Zero};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use num_rational::BigRational;
use symrs::math::SymbolicMatrixError;
use symrs::math::structures::tensor_ir::TensorError;
use symrs::{Expr, ExprError};
use thiserror::Error;

pub use network::*;
pub use realize::MatrixBindings;
pub use shape::{Dimension, Shape};
use symbolic::BlockLayout;
pub(crate) use symbolic::trace_polynomial_is_zero;
pub use symbolic::{MatrixAttributes, MatrixRelation, matrices_equivalent, simplify_matrix};
use tensor::AxisOrder;
pub use tensor::TensorExpr;

/// Identity of a formal input; the shape is part of the key.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct MatrixVar {
    pub name: String,
    pub shape: Shape,
}

/// Immutable expression DAG with statically checked *symbolic* extents.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct MatrixExpr(Arc<Node<MatrixExpr>>);

/// Borrowed mathematical operation at the root of a matrix expression.
#[derive(Clone, Copy, Debug)]
pub enum MatrixExprView<'a> {
    Variable(&'a MatrixVar),
    AttributedVariable(&'a MatrixVar, MatrixAttributes),
    Fill(&'a Expr),
    Extent(&'a Dimension),
    Identity,
    Add(&'a MatrixExpr, &'a MatrixExpr),
    Matmul(&'a MatrixExpr, &'a MatrixExpr),
    Scale(&'a Expr, &'a MatrixExpr),
    Block(&'a [Vec<MatrixExpr>]),
    BlockSlice {
        source: &'a MatrixExpr,
        row: usize,
        col: usize,
    },
    Hadamard(&'a MatrixExpr, &'a MatrixExpr),
    Kronecker(&'a MatrixExpr, &'a MatrixExpr),
    /// Left-factor adjoint supplied the right factor and cotangent of the product.
    KroneckerAdjointLeft(&'a MatrixExpr, &'a MatrixExpr),
    /// Right-factor adjoint supplied the left factor and cotangent of the product.
    KroneckerAdjointRight(&'a MatrixExpr, &'a MatrixExpr),
    Transpose(&'a MatrixExpr),
    Inverse(&'a MatrixExpr),
    MatrixPower(&'a MatrixExpr, &'a Expr),
    Sylvester(&'a MatrixExpr, &'a MatrixExpr),
    Trace(&'a MatrixExpr),
    LogDet(&'a MatrixExpr),
    Softmax(&'a MatrixExpr),
    Restricted {
        value: &'a MatrixExpr,
        guards: &'a [MatrixExpr],
    },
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
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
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
    #[error("matrix assumptions require compatible square dimensions")]
    InvalidAttributes,
    #[error("matrix value does not satisfy its declared assumptions")]
    ViolatedAttributes,
    #[error("matrix operation requires a real symmetric positive (semi)definite input")]
    SpectralDomain,
    #[error("the Sylvester operator is singular")]
    SingularSylvester,
    #[error("exact realization is not implemented for this matrix power")]
    UnsupportedMatrixPower,
    #[error("Fréchet differentiation is not implemented for this matrix power")]
    UnsupportedMatrixDerivative,
    #[error("expression is not an exact rational noncommutative polynomial of the requested kind")]
    NotMatrixPolynomial,
    #[error("noncommutative polynomial expansion exceeded the term limit")]
    MatrixExpansionLimit,
    #[error(transparent)]
    MatrixGroebner(#[from] symrs_algebra::ideal::noncommutative::NcGroebnerError),
    #[error(transparent)]
    Scalar(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Tensor(TensorError),
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
}

impl From<TensorError> for MatrixCalcError {
    fn from(error: TensorError) -> Self {
        match error {
            TensorError::Shape => Self::ShapeMismatch,
            TensorError::UnboundDimension(name) => Self::UnboundDimension(name),
            TensorError::DimensionOverflow => Self::DimensionOverflow,
            TensorError::Scalar(error) => Self::Scalar(error),
            TensorError::Matrix(error) => Self::Matrix(error),
            TensorError::Cancelled(error) => Self::Cancelled(error),
            other => Self::Tensor(other),
        }
    }
}

#[derive(Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
struct Node<T> {
    shape: Shape,
    op: Op<T>,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
enum Op<T> {
    Variable(MatrixVar),
    AttributedVariable(MatrixVar, MatrixAttributes),
    Fill(Expr),
    Extent(Dimension),
    Identity,
    Add(T, T),
    Matmul(T, T),
    Scale(Expr, T),
    Block(Vec<Vec<T>>),
    BlockSlice {
        source: T,
        layout: BlockLayout,
        row: usize,
        col: usize,
    },
    Hadamard(T, T),
    Tensor(KronMap, T, T),
    Transpose(T),
    Inverse(T),
    MatrixPower(T, Expr),
    Sylvester(T, T),
    Trace(T),
    LogDet(T),
    Softmax(T),
    Restricted {
        value: T,
        guards: Vec<T>,
    },
    Map(ScalarMap, T),
    Reindex(AxisOrder, T),
}

/// Three contractions of the same trilinear form <A⊗B,C>.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
struct KronMap {
    a: Shape,
    b: Shape,
    target: Slot,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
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
            Op::AttributedVariable(variable, attrs) => View::AttributedVariable(variable, *attrs),
            Op::Fill(value) => View::Fill(value),
            Op::Extent(size) => View::Extent(size),
            Op::Identity => View::Identity,
            Op::Add(a, b) => View::Add(a, b),
            Op::Matmul(a, b) => View::Matmul(a, b),
            Op::Scale(c, x) => View::Scale(c, x),
            Op::Block(rows) => View::Block(rows),
            Op::BlockSlice {
                source, row, col, ..
            } => View::BlockSlice {
                source,
                row: *row,
                col: *col,
            },
            Op::Hadamard(a, b) => View::Hadamard(a, b),
            Op::Tensor(map, a, b) => match map.target {
                Slot::Product => View::Kronecker(a, b),
                Slot::A => View::KroneckerAdjointLeft(a, b),
                Slot::B => View::KroneckerAdjointRight(a, b),
            },
            Op::Transpose(a) => View::Transpose(a),
            Op::Inverse(a) => View::Inverse(a),
            Op::MatrixPower(a, p) => View::MatrixPower(a, p),
            Op::Sylvester(a, b) => View::Sylvester(a, b),
            Op::Trace(a) => View::Trace(a),
            Op::LogDet(a) => View::LogDet(a),
            Op::Softmax(a) => View::Softmax(a),
            Op::Restricted { value, guards } => View::Restricted { value, guards },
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
        if self.shape() == &Shape::scalar()
            && let Op::Fill(c) = self.op()
        {
            return rhs.scale(c.clone());
        }
        if rhs.shape() == &Shape::scalar()
            && let Op::Fill(c) = rhs.op()
        {
            return self.scale(c.clone());
        }
        let map = KronMap {
            a: self.shape().clone(),
            b: rhs.shape().clone(),
            target: Slot::Product,
        };
        Self::tensor(&map, self, rhs)
    }

    pub fn scale(&self, coefficient: Expr) -> Self {
        if coefficient.as_rational().is_some_and(One::is_one) {
            return self.clone();
        }
        Self::node(self.shape().clone(), Op::Scale(coefficient, self.clone()))
    }

    pub fn transpose(&self) -> Self {
        if self.is_symmetric() {
            return self.clone();
        }
        match self.op() {
            Op::Transpose(parent) => parent.clone(),
            Op::Add(a, b) => a.transpose().add_unchecked(&b.transpose()),
            Op::Matmul(a, b) => b.transpose().mul_unchecked(&a.transpose()),
            Op::Scale(c, x) => x.transpose().scale(c.clone()),
            Op::Inverse(x) => Self::node(self.shape().clone(), Op::Inverse(x.transpose())),
            Op::MatrixPower(x, p) => Self::node(
                self.shape().clone(),
                Op::MatrixPower(x.transpose(), p.clone()),
            ),
            _ => Self::node(self.shape().transposed(), Op::Transpose(self.clone())),
        }
    }

    pub fn inverse(&self) -> Result<Self, MatrixCalcError> {
        // Reversal is only defined when both factors are square.
        if let Op::Matmul(a, b) = self.op()
            && a.square().is_ok()
            && b.square().is_ok()
        {
            return b.inverse()?.matmul(&a.inverse()?);
        }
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

    /// Exact pushforward `Df(X)[H]`. Shared nodes are differentiated once.
    pub fn frechet(&self, variable: &MatrixVar, direction: &Self) -> Result<Self, MatrixCalcError> {
        if variable.shape != *direction.shape() {
            return Err(MatrixCalcError::ShapeMismatch);
        }
        let mut tangents = HashMap::new();
        let nodes = self.postorder();
        for node in &nodes {
            let tangent = match node.op() {
                Op::Variable(input) | Op::AttributedVariable(input, _) if input == variable => {
                    Some(direction.clone())
                }
                _ => node.push_local(&tangents)?,
            };
            if let Some(tangent) = tangent {
                tangents.insert(node.id(), tangent);
            }
        }
        let value = tangents
            .remove(&self.id())
            .unwrap_or_else(|| Self::zero(self.shape()));
        Ok(value.restrict_to_primal_domain(&nodes))
    }

    /// Frobenius-adjoint pullback `Df(X)*[G]` by reverse accumulation on the DAG.
    pub fn pullback(&self, variable: &MatrixVar, seed: &Self) -> Result<Self, MatrixCalcError> {
        self.same_shape(seed)?;
        let mut adjoints = HashMap::from([(self.id(), seed.clone())]);
        let mut gradient = None;
        let nodes = self.postorder();
        for node in nodes.iter().rev() {
            let Some(seed) = adjoints.remove(&node.id()) else {
                continue;
            };
            if let Op::Variable(input) | Op::AttributedVariable(input, _) = node.op()
                && input == variable
            {
                gradient = Self::sum(gradient, Some(seed));
            } else {
                node.pull_local(&seed, |child, contribution| {
                    adjoints
                        .entry(child.id())
                        .and_modify(|g| *g = g.add_unchecked(&contribution))
                        .or_insert(contribution);
                })?;
            }
        }
        let value = gradient.unwrap_or_else(|| Self::zero(&variable.shape));
        Ok(value.restrict_to_primal_domain(&nodes))
    }

    /// Frobenius gradient of a scalar (1×1) matrix expression.
    pub fn gradient(&self, variable: &MatrixVar) -> Result<Self, MatrixCalcError> {
        self.pullback(variable, &Self::fill(Shape::scalar(), Expr::integer(1)))
    }

    fn zero(shape: &Shape) -> Self {
        Self::fill(shape.clone(), Expr::integer(0))
    }

    fn restrict_to_primal_domain(self, nodes: &[Self]) -> Self {
        let mut guards = Vec::new();
        let mut local = Vec::new();
        for node in nodes {
            match node.op() {
                Op::Restricted {
                    guards: inherited, ..
                } => guards.extend(inherited.iter().cloned()),
                Op::Inverse(_) | Op::LogDet(_) | Op::Map(ScalarMap::Log, _) => {
                    local.push(node.clone());
                }
                Op::Scale(value, _) if !value.domain_conditions().is_empty() => {
                    local.push(node.clone())
                }
                Op::MatrixPower(x, power) if x.power_requires_guard(power) => {
                    local.push(node.clone())
                }
                Op::Sylvester(_, _) => local.push(node.clone()),
                Op::Map(ScalarMap::Power(p), _) if p <= &BigRational::zero() || !p.is_integer() => {
                    local.push(node.clone());
                }
                Op::Fill(value) if !value.domain_conditions().is_empty() => {
                    local.push(node.clone());
                }
                _ => {}
            }
        }
        guards.extend(local);
        if guards.is_empty() {
            return self;
        }
        let mut seen = HashSet::new();
        guards.retain(|node| seen.insert(node.id()));
        Self::node(
            self.shape().clone(),
            Op::Restricted {
                value: self,
                guards,
            },
        )
    }

    fn postorder(&self) -> Vec<Self> {
        let mut seen = HashSet::new();
        let mut result = Vec::new();
        let mut stack = vec![(self, false)];
        while let Some((node, expanded)) = stack.pop() {
            if expanded {
                result.push(node.clone());
                continue;
            }
            if !seen.insert(node.id()) {
                continue;
            }
            stack.push((node, true));
            if let Op::Block(rows) = node.op() {
                stack.extend(rows.iter().flatten().map(|child| (child, false)));
                continue;
            }
            let (left, right) = match node.op() {
                Op::Add(x, y)
                | Op::Matmul(x, y)
                | Op::Hadamard(x, y)
                | Op::Tensor(_, x, y)
                | Op::Sylvester(x, y) => (Some(x), Some(y)),
                Op::Transpose(x)
                | Op::Inverse(x)
                | Op::Trace(x)
                | Op::LogDet(x)
                | Op::Softmax(x)
                | Op::Restricted { value: x, .. }
                | Op::Reindex(_, x)
                | Op::Scale(_, x)
                | Op::MatrixPower(x, _)
                | Op::BlockSlice { source: x, .. }
                | Op::Map(_, x) => (Some(x), None),
                _ => (None, None),
            };
            stack.extend(left.into_iter().chain(right).map(|child| (child, false)));
        }
        result
    }

    fn push_local(&self, tangents: &HashMap<usize, Self>) -> Result<Option<Self>, MatrixCalcError> {
        let d = |x: &Self| tangents.get(&x.id());
        Ok(match self.op() {
            Op::Add(x, y) => Self::sum(d(x).cloned(), d(y).cloned()),
            Op::Scale(c, x) => d(x).map(|h| h.scale(c.clone())),
            Op::Block(rows) => rows.iter().flatten().any(|x| d(x).is_some()).then(|| {
                let grid = rows
                    .iter()
                    .map(|row| {
                        row.iter()
                            .map(|x| d(x).cloned().unwrap_or_else(|| Self::zero(x.shape())))
                            .collect()
                    })
                    .collect();
                Self::node(self.shape().clone(), Op::Block(grid))
            }),
            Op::BlockSlice {
                source,
                layout,
                row,
                col,
            } => d(source).map(|h| h.block_slice(layout, *row, *col)),
            Op::MatrixPower(x, p) => d(x).map(|h| self.power_differential(x, p, h)).transpose()?,
            Op::Sylvester(a, b) => {
                let moved = d(a).map(|k| {
                    k.mul_unchecked(self)
                        .add_unchecked(&self.mul_unchecked(k))
                        .scale(Expr::integer(-1))
                });
                Self::sum(d(b).cloned(), moved).map(|h| a.sylvester_unchecked(&h))
            }
            Op::Matmul(x, y) => Self::sum(
                d(x).map(|h| h.mul_unchecked(y)),
                d(y).map(|h| x.mul_unchecked(h)),
            ),
            Op::Hadamard(x, y) => Self::sum(
                d(x).map(|h| h.had_unchecked(y)),
                d(y).map(|h| x.had_unchecked(h)),
            ),
            Op::Tensor(k, x, y) => Self::sum(
                d(x).map(|h| Self::tensor(k, h, y)),
                d(y).map(|h| Self::tensor(k, x, h)),
            ),
            Op::Reindex(layout, x) => d(x)
                .map(|h| Self::node(self.shape().clone(), Op::Reindex(layout.clone(), h.clone()))),
            Op::Transpose(x) => d(x).map(Self::transpose),
            Op::Inverse(x) => d(x).map(|h| {
                self.mul_unchecked(h)
                    .mul_unchecked(self)
                    .scale(Expr::integer(-1))
            }),
            Op::Trace(x) => {
                if let Op::MatrixPower(base, p) = x.op()
                    && let Some(slope) = base.power_trace_slope(p)
                {
                    d(base).map(|h| Self::node(Shape::scalar(), Op::Trace(slope.mul_unchecked(h))))
                } else {
                    d(x).map(|h| Self::node(Shape::scalar(), Op::Trace(h.clone())))
                }
            }
            Op::LogDet(x) => d(x).map(|h| {
                let inverse = Self::node(x.shape().clone(), Op::Inverse(x.clone()));
                Self::node(Shape::scalar(), Op::Trace(inverse.mul_unchecked(h)))
            }),
            Op::Softmax(x) => d(x).map(|h| self.softmax_action(h)),
            Op::Restricted { value, .. } => d(value).cloned(),
            Op::Map(map, x) => d(x).map(|h| Self::slope(map, x, self).had_unchecked(h)),
            _ => None,
        })
    }

    fn pull_local(
        &self,
        seed: &Self,
        mut emit: impl FnMut(&Self, Self),
    ) -> Result<(), MatrixCalcError> {
        match self.op() {
            Op::Add(x, y) => {
                emit(x, seed.clone());
                emit(y, seed.clone());
            }
            Op::Matmul(x, y) => {
                emit(x, seed.mul_unchecked(&y.transpose()));
                emit(y, x.transpose().mul_unchecked(seed));
            }
            Op::Hadamard(x, y) => {
                emit(x, seed.had_unchecked(y));
                emit(y, x.had_unchecked(seed));
            }
            Op::Tensor(k, x, y) => {
                let (gx, gy) = Self::tensor_adjoints(k, x, y, seed);
                emit(x, gx);
                emit(y, gy);
            }
            Op::Reindex(layout, x) => emit(
                x,
                Self::node(
                    x.shape().clone(),
                    Op::Reindex(layout.inverse(), seed.clone()),
                ),
            ),
            Op::Scale(c, x) => emit(x, seed.scale(c.clone())),
            Op::Block(rows) => {
                let layout = Self::block_layout(rows).expect("validated block partition");
                for (i, row) in rows.iter().enumerate() {
                    for (j, x) in row.iter().enumerate() {
                        emit(x, seed.block_slice(&layout, i, j));
                    }
                }
            }
            Op::BlockSlice {
                source,
                layout,
                row,
                col,
            } => emit(source, seed.embed_in_block(layout, *row, *col)),
            Op::MatrixPower(x, p) => emit(x, self.power_adjoint(x, p, seed)?),
            Op::Sylvester(a, b) => {
                let g = a.transpose().sylvester_unchecked(seed);
                let t = self.transpose();
                emit(
                    a,
                    g.mul_unchecked(&t)
                        .add_unchecked(&t.mul_unchecked(&g))
                        .scale(Expr::integer(-1)),
                );
                emit(b, g);
            }
            Op::Transpose(x) => emit(x, seed.transpose()),
            Op::Inverse(x) => {
                let it = self.transpose();
                emit(
                    x,
                    it.mul_unchecked(seed)
                        .mul_unchecked(&it)
                        .scale(Expr::integer(-1)),
                );
            }
            Op::Trace(x) => {
                if let Op::MatrixPower(base, p) = x.op()
                    && let Some(slope) = base.power_trace_slope(p)
                {
                    emit(base, seed.kronecker(&slope.transpose()));
                } else {
                    emit(x, seed.kronecker(&Self::identity(x.shape().rows.clone())));
                }
            }
            Op::LogDet(x) => {
                let inv_t = Self::node(x.shape().clone(), Op::Inverse(x.clone())).transpose();
                emit(x, seed.kronecker(&inv_t));
            }
            Op::Softmax(x) => emit(x, self.softmax_action(seed)),
            Op::Restricted { value, .. } => emit(value, seed.clone()),
            Op::Map(map, x) => emit(x, seed.had_unchecked(&Self::slope(map, x, self))),
            _ => {}
        }
        Ok(())
    }

    fn tensor_adjoints(
        map: &KronMap,
        x: &MatrixExpr,
        y: &MatrixExpr,
        g: &MatrixExpr,
    ) -> (MatrixExpr, MatrixExpr) {
        let contract = |target, left, right| {
            Self::tensor(
                &KronMap {
                    target,
                    ..map.clone()
                },
                left,
                right,
            )
        };
        match map.target {
            Slot::Product => (contract(Slot::A, y, g), contract(Slot::B, x, g)),
            Slot::A => (contract(Slot::B, g, y), contract(Slot::Product, g, x)),
            Slot::B => (contract(Slot::A, g, y), contract(Slot::Product, x, g)),
        }
    }

    fn slope(map: &ScalarMap, x: &MatrixExpr, value: &MatrixExpr) -> MatrixExpr {
        match map {
            ScalarMap::Exp => value.clone(),
            ScalarMap::Log => x.power(-BigRational::one()),
            ScalarMap::Abs => x.had_unchecked(&value.power(-BigRational::one())),
            ScalarMap::Power(p) if p.is_zero() => MatrixExpr::zero(x.shape()),
            ScalarMap::Power(p) if p.is_one() => {
                MatrixExpr::fill(x.shape().clone(), Expr::integer(1))
            }
            ScalarMap::Power(p) => x
                .power(p - BigRational::one())
                .scale(Expr::from_normalized_rational(p.clone())),
        }
    }

    fn sum(a: Option<MatrixExpr>, b: Option<MatrixExpr>) -> Option<MatrixExpr> {
        match (a, b) {
            (Some(a), Some(b)) => Some(a.add_unchecked(&b)),
            (a, b) => a.or(b),
        }
    }

    /// Row-wise softmax for a token-by-feature matrix. Each row has its own normalization.
    pub fn softmax(&self) -> Self {
        Self::node(self.shape().clone(), Op::Softmax(self.clone()))
    }

    pub fn sigmoid(&self) -> Self {
        let ones = Self::fill(self.shape().clone(), Expr::integer(1));
        ones.add_unchecked(&self.scale(Expr::integer(-1)).map(ScalarMap::Exp))
            .power(BigRational::from_integer((-1).into()))
    }

    pub fn tanh(&self) -> Self {
        let minus_one = Self::fill(self.shape().clone(), Expr::integer(-1));
        self.scale(Expr::integer(2))
            .sigmoid()
            .scale(Expr::integer(2))
            .add_unchecked(&minus_one)
    }

    /// ReLU, with Fréchet derivatives defined only off its kink.
    pub fn relu(&self) -> Self {
        self.add_unchecked(&self.map(ScalarMap::Abs))
            .scale(Expr::rational(1, 2).expect("nonzero denominator"))
    }

    pub fn row_centered(&self) -> Self {
        self.add_unchecked(&self.row_mean_broadcast().scale(Expr::integer(-1)))
    }

    /// X / sqrt(mean(X²) + epsilon), independently for each row, before affine gain.
    /// Defined where the denominator is real and strictly positive.
    pub fn rms_norm(&self, epsilon: Expr) -> Self {
        let square_mean = self.had_unchecked(self).row_mean_broadcast();
        let moment = square_mean.add_unchecked(&Self::fill(self.shape().clone(), epsilon));
        self.had_unchecked(&moment.power(BigRational::new((-1).into(), 2.into())))
    }

    /// Center first, then normalize by the biased (population) row variance plus epsilon.
    pub fn layer_norm(&self, epsilon: Expr) -> Self {
        self.row_centered().rms_norm(epsilon)
    }

    fn softmax_action(&self, direction: &Self) -> Self {
        let weighted = self.had_unchecked(direction);
        weighted.add_unchecked(
            &self
                .had_unchecked(&weighted.row_sum_broadcast())
                .scale(Expr::integer(-1)),
        )
    }

    fn row_mean_broadcast(&self) -> Self {
        let width = Self::extent(self.shape().cols.clone());
        width
            .power(BigRational::from_integer((-1).into()))
            .kronecker(&self.row_sum_broadcast())
    }

    fn row_sum_broadcast(&self) -> Self {
        let ones = Self::fill(
            Shape::new(self.shape().cols.clone(), Dimension::one()),
            Expr::integer(1),
        );
        self.mul_unchecked(&ones).mul_unchecked(&ones.transpose())
    }

    fn power(&self, exponent: BigRational) -> Self {
        self.map(ScalarMap::Power(exponent))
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
mod tests {
    use std::num::NonZeroUsize;

    use symrs::{Expr, SymbolicExprMatrix};

    use super::*;

    #[test]
    fn named_shapes_check_noncommutative_products_without_concrete_sizes() {
        let (m, n, k) = (
            Dimension::named("m"),
            Dimension::named("n"),
            Dimension::named("k"),
        );
        let a = MatrixExpr::variable(MatrixVar::new("A", Shape::new(m.clone(), n.clone())));
        let b = MatrixExpr::variable(MatrixVar::new("B", Shape::new(n.clone(), k.clone())));
        assert_eq!(
            a.matmul(&b).unwrap().shape(),
            &Shape::new(m.clone(), k.clone())
        );
        assert!(matches!(b.matmul(&a), Err(MatrixCalcError::ShapeMismatch)));
        assert!(matches!(a.trace(), Err(MatrixCalcError::ShapeMismatch)));
        assert_eq!(
            a.kronecker(&b).shape(),
            &Shape::new(n.product(&m), k.product(&n))
        );
    }

    #[test]
    fn nonsymmetric_logdet_frechet_and_adjoint_use_opposite_transposes() {
        let shape = Shape::square(dim(2));
        let x = MatrixVar::new("X", shape.clone());
        let h = MatrixVar::new("H", shape);
        let matrix = MatrixExpr::variable(x.clone());
        let direction = MatrixExpr::variable(h.clone());
        let objective = matrix.logdet().unwrap();
        let mut bindings = MatrixBindings::default();
        bindings
            .bind(x.clone(), integer_matrix([[2, 1], [0, 3]]))
            .unwrap();
        bindings.bind(h, integer_matrix([[1, 4], [6, -1]])).unwrap();
        let directional = bindings
            .evaluate(&objective.frechet(&x, &direction).unwrap())
            .unwrap();
        let gradient = bindings.evaluate(&objective.gradient(&x).unwrap()).unwrap();
        assert_eq!(
            directional.entry(0, 0).unwrap().without_conditions(),
            Expr::rational(-5, 6).unwrap()
        );
        assert_eq!(
            gradient.entry(0, 0).unwrap().without_conditions(),
            Expr::rational(1, 2).unwrap()
        );
        assert_eq!(
            gradient.entry(0, 1).unwrap().without_conditions(),
            Expr::integer(0)
        );
        assert_eq!(
            gradient.entry(1, 0).unwrap().without_conditions(),
            Expr::rational(-1, 6).unwrap()
        );
        assert_eq!(
            gradient.entry(1, 1).unwrap().without_conditions(),
            Expr::rational(1, 3).unwrap()
        );
        let inverse_tangent = bindings
            .evaluate(&matrix.inverse().unwrap().frechet(&x, &direction).unwrap())
            .unwrap();
        let sandwich = bindings
            .evaluate(&matrix)
            .unwrap()
            .mul(&inverse_tangent)
            .unwrap()
            .mul(&bindings.evaluate(&matrix).unwrap())
            .unwrap();
        assert_eq!(sandwich, integer_matrix([[-1, -4], [-6, 1]]));
    }

    #[test]
    fn rectangular_kronecker_adjoints_close_under_further_differentiation() {
        let a = MatrixVar::new("a", Shape::new(dim(2), dim(1)));
        let b = MatrixVar::new("b", Shape::new(dim(1), dim(2)));
        let c = MatrixVar::new("c", Shape::square(dim(2)));
        let seed = MatrixExpr::variable(c.clone());
        let k = MatrixExpr::variable(a.clone()).kronecker(&MatrixExpr::variable(b.clone()));
        let mut env = MatrixBindings::default();
        env.bind(a.clone(), integer_matrix([[2], [3]])).unwrap();
        env.bind(b.clone(), integer_matrix([[5, 7]])).unwrap();
        env.bind(c.clone(), integer_matrix([[1, 2], [4, 8]]))
            .unwrap();
        assert_eq!(
            env.evaluate(&k).unwrap(),
            integer_matrix([[10, 14], [15, 21]])
        );
        let ga = k.pullback(&a, &seed).unwrap();
        let gb = k.pullback(&b, &seed).unwrap();
        assert_eq!(env.evaluate(&ga).unwrap(), integer_matrix([[19], [76]]));
        assert_eq!(env.evaluate(&gb).unwrap(), integer_matrix([[14, 28]]));
        let a_ones = MatrixExpr::fill(a.shape.clone(), Expr::integer(1));
        let b_ones = MatrixExpr::fill(b.shape.clone(), Expr::integer(1));
        assert_eq!(
            env.evaluate(&ga.pullback(&c, &a_ones).unwrap()).unwrap(),
            integer_matrix([[5, 7], [5, 7]])
        );
        assert_eq!(
            env.evaluate(&gb.pullback(&c, &b_ones).unwrap()).unwrap(),
            integer_matrix([[2, 2], [3, 3]])
        );
        assert_eq!(
            env.evaluate(&ga.pullback(&b, &a_ones).unwrap()).unwrap(),
            integer_matrix([[5, 10]])
        );
        assert_eq!(
            env.evaluate(&gb.pullback(&a, &b_ones).unwrap()).unwrap(),
            integer_matrix([[3], [12]])
        );
    }

    #[test]
    fn normalized_rows_have_the_expected_null_directions() {
        let x = MatrixVar::new("x", Shape::new(dim(1), dim(2)));
        let real = MatrixExpr::variable(x.clone());
        let common_shift = MatrixExpr::fill(x.shape.clone(), Expr::integer(1));
        let mut env = MatrixBindings::default();
        env.bind(x.clone(), integer_matrix([[1, -1]])).unwrap();
        let centered = real.layer_norm(Expr::integer(0));
        assert_eq!(env.evaluate(&centered).unwrap(), integer_matrix([[1, -1]]));
        let shifted = centered.frechet(&x, &common_shift).unwrap();
        assert_eq!(env.evaluate(&shifted).unwrap(), integer_matrix([[0, 0]]));
        let rescaling = real.rms_norm(Expr::integer(0)).frechet(&x, &real).unwrap();
        assert_eq!(env.evaluate(&rescaling).unwrap(), integer_matrix([[0, 0]]));
    }

    #[test]
    fn shared_nodes_and_distinct_occurrences_of_a_variable_accumulate() {
        let x = MatrixVar::new("x", Shape::scalar());
        let a = MatrixExpr::variable(x.clone());
        let b = MatrixExpr::variable(x.clone());
        let square = a.hadamard(&b).unwrap();
        let objective = square.plus(&square).unwrap().plus(&a).unwrap();
        let mut env = MatrixBindings::default();
        env.bind(x.clone(), integer_matrix([[3]])).unwrap();
        assert_eq!(
            env.evaluate(&objective.gradient(&x).unwrap()).unwrap(),
            integer_matrix([[13]])
        );
    }

    #[test]
    fn tensor_contracts_noncontiguous_axes_and_transposes_their_cotangents() {
        let a = MatrixVar::new("A", Shape::new(dim(2), dim(6)));
        let w = MatrixVar::new("W", Shape::square(dim(2)));
        let v = MatrixVar::new("v", Shape::new(dim(3), dim(1)));
        let tensor = TensorExpr::from_matrix(
            vec![dim(2), dim(3), dim(2)],
            MatrixExpr::variable(a.clone()),
        )
        .unwrap();
        let weights =
            TensorExpr::from_matrix(vec![dim(2), dim(2)], MatrixExpr::variable(w.clone())).unwrap();
        let sum = tensor.contract(&weights, &[(2, 0), (0, 1)]).unwrap();
        assert_eq!(sum.axes(), &[dim(3)]);
        assert!(matches!(
            tensor.unfold(&[0, 2, 2], 1),
            Err(MatrixCalcError::AxisOrder)
        ));
        assert!(matches!(
            tensor.contract(&weights, &[(0, 1), (2, 1)]),
            Err(MatrixCalcError::AxisContraction)
        ));
        let mut env = MatrixBindings::default();
        env.bind(
            a.clone(),
            integer_matrix([[0, 1, 10, 11, 20, 21], [100, 101, 110, 111, 120, 121]]),
        )
        .unwrap();
        env.bind(w, integer_matrix([[1, 2], [3, 4]])).unwrap();
        env.bind(v.clone(), integer_matrix([[11], [7], [-1]]))
            .unwrap();
        assert_eq!(
            env.evaluate(sum.matrix()).unwrap(),
            integer_matrix([[607], [707], [807]])
        );
        let g = sum.matrix().pullback(&a, &MatrixExpr::variable(v)).unwrap();
        assert_eq!(
            env.evaluate(&g).unwrap(),
            integer_matrix([[11, 33, 7, 21, -1, -3], [22, 44, 14, 28, -2, -4]])
        );
        let h = MatrixExpr::fill(a.shape.clone(), Expr::integer(1));
        assert_eq!(
            env.evaluate(&sum.matrix().frechet(&a, &h).unwrap())
                .unwrap(),
            integer_matrix([[10], [10], [10]])
        );
    }

    #[test]
    fn outer_and_full_contractions_include_rank_zero() {
        let a = TensorExpr::from_matrix(
            vec![dim(3)],
            MatrixExpr::fill(Shape::new(dim(1), dim(3)), Expr::integer(2)),
        )
        .unwrap();
        let dot = a.contract(&a, &[(0, 0)]).unwrap();
        assert!(dot.axes().is_empty());
        let out = dot.contract(&a, &[]).unwrap();
        assert_eq!(
            MatrixBindings::default().evaluate(out.matrix()).unwrap(),
            integer_matrix([[24, 24, 24]])
        );
    }

    #[test]
    fn matrix_power_validates_raw_exponents_before_differentiating() {
        use num_rational::BigRational;
        let var = MatrixVar::new("x", Shape::scalar());
        let x = MatrixExpr::variable(var.clone());
        assert!(matches!(
            x.elementwise(ScalarMap::Power(BigRational::new_raw(1.into(), 0.into()))),
            Err(MatrixCalcError::Scalar(symrs::ExprError::ZeroDenominator))
        ));
        let y = x
            .elementwise(ScalarMap::Power(BigRational::new_raw(
                (-4).into(),
                (-2).into(),
            )))
            .unwrap();
        let mut env = MatrixBindings::default();
        env.bind(var.clone(), integer_matrix([[5]])).unwrap();
        assert_eq!(
            env.evaluate(&y.gradient(&var).unwrap()).unwrap(),
            integer_matrix([[10]])
        );
    }

    fn dim(size: usize) -> Dimension {
        Dimension::known(NonZeroUsize::new(size).unwrap())
    }

    fn integer_matrix<const R: usize, const C: usize>(rows: [[i64; C]; R]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(
            rows.into_iter()
                .map(|row| row.into_iter().map(Expr::integer).collect())
                .collect(),
        )
        .unwrap()
    }
}
