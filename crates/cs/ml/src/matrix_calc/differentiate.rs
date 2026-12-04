use std::collections::{HashMap, HashSet};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::Expr;

use super::{KronMap, MatrixCalcError, MatrixExpr, MatrixVar, Op, ScalarMap, Shape, Slot};

impl MatrixExpr {
    /// Exact pushforward `Df(X)[H]`. Shared nodes are differentiated once.
    pub fn frechet(&self, variable: &MatrixVar, direction: &Self) -> Result<Self, MatrixCalcError> {
        if variable.shape != *direction.shape() {
            return Err(MatrixCalcError::ShapeMismatch);
        }
        let mut tangents = HashMap::new();
        for node in self.postorder() {
            let tangent = match node.op() {
                Op::Variable(input) if input == variable => Some(direction.clone()),
                _ => node.push_local(&tangents),
            };
            if let Some(tangent) = tangent {
                tangents.insert(node.id(), tangent);
            }
        }
        Ok(tangents
            .remove(&self.id())
            .unwrap_or_else(|| Self::zero(self.shape())))
    }

    /// Frobenius-adjoint pullback `Df(X)*[G]` by reverse accumulation on the DAG.
    pub fn pullback(&self, variable: &MatrixVar, seed: &Self) -> Result<Self, MatrixCalcError> {
        self.same_shape(seed)?;
        let mut adjoints = HashMap::from([(self.id(), seed.clone())]);
        let mut gradient = None;
        for node in self.postorder().into_iter().rev() {
            let Some(seed) = adjoints.remove(&node.id()) else {
                continue;
            };
            if let Op::Variable(input) = node.op()
                && input == variable
            {
                gradient = Self::sum(gradient, Some(seed));
            } else {
                node.pull_local(&seed, |child, contribution| {
                    adjoints
                        .entry(child.id())
                        .and_modify(|g| *g = g.add_unchecked(&contribution))
                        .or_insert(contribution);
                });
            }
        }
        Ok(gradient.unwrap_or_else(|| Self::zero(&variable.shape)))
    }

    /// Frobenius gradient of a scalar (1×1) matrix expression.
    pub fn gradient(&self, variable: &MatrixVar) -> Result<Self, MatrixCalcError> {
        self.pullback(variable, &Self::fill(Shape::scalar(), Expr::integer(1)))
    }

    fn zero(shape: &Shape) -> Self {
        Self::fill(shape.clone(), Expr::integer(0))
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
            let (left, right) = match node.op() {
                Op::Add(x, y) | Op::Matmul(x, y) | Op::Hadamard(x, y) | Op::Tensor(_, x, y) => {
                    (Some(x), Some(y))
                }
                Op::Transpose(x)
                | Op::Inverse(x)
                | Op::Trace(x)
                | Op::LogDet(x)
                | Op::Reindex(_, x)
                | Op::Map(_, x) => (Some(x), None),
                _ => (None, None),
            };
            stack.extend(left.into_iter().chain(right).map(|child| (child, false)));
        }
        result
    }

    fn push_local(&self, tangents: &HashMap<usize, Self>) -> Option<Self> {
        let d = |x: &Self| tangents.get(&x.id());
        match self.op() {
            Op::Add(x, y) => Self::sum(d(x).cloned(), d(y).cloned()),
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
            Op::Trace(x) => d(x).map(|h| Self::node(Shape::scalar(), Op::Trace(h.clone()))),
            Op::LogDet(x) => d(x).map(|h| {
                let inverse = Self::node(x.shape().clone(), Op::Inverse(x.clone()));
                Self::node(Shape::scalar(), Op::Trace(inverse.mul_unchecked(h)))
            }),
            Op::Map(map, x) => d(x).map(|h| Self::slope(map, x, self).had_unchecked(h)),
            _ => None,
        }
    }

    fn pull_local(&self, seed: &Self, mut emit: impl FnMut(&Self, Self)) {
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
            Op::Trace(x) => emit(x, seed.kronecker(&Self::identity(x.shape().rows.clone()))),
            Op::LogDet(x) => {
                let inv_t = Self::node(x.shape().clone(), Op::Inverse(x.clone())).transpose();
                emit(x, seed.kronecker(&inv_t));
            }
            Op::Map(map, x) => emit(x, seed.had_unchecked(&Self::slope(map, x, self))),
            _ => {}
        }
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
}
