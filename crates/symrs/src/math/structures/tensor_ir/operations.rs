//! Checked tensor operations expressed with explicit free indices.
use super::kernel::{DimExpr, IndexId, Op, Result, SvdPart, TensorError, TensorExpr, Unary};
use crate::Expr;
use num_rational::BigRational;

impl TensorExpr {
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.add(&rhs.negated()?)
    }

    pub(super) fn negated(&self) -> Result<Self> {
        self.scale(&Self::scalar(Expr::integer(-1)))
    }

    pub fn hadamard(&self, rhs: &Self) -> Result<Self> {
        if self.axes() != rhs.axes() {
            return Err(TensorError::Shape);
        }
        self.binary(rhs, &labels(self.rank()))
    }

    pub fn scale(&self, scalar: &Self) -> Result<Self> {
        if scalar.rank() != 0 {
            return Err(TensorError::Shape);
        }
        self.binary(scalar, &[])
    }

    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.rank() != 2 || rhs.rank() != 2 {
            return Err(TensorError::Shape);
        }
        Self::einsum(
            vec![(self.clone(), ids([0, 2])), (rhs.clone(), ids([2, 1]))],
            &labels(2),
        )
    }

    pub fn transpose(&self) -> Result<Self> {
        self.permute(&[1, 0])
    }

    /// Destination axes list source positions, not index names.
    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        if order.len() != self.rank() {
            return Err(TensorError::Index);
        }
        self.reduce(&order.iter().copied().map(IndexId).collect::<Vec<_>>())
    }

    pub fn trace(&self) -> Result<Self> {
        self.square_size()?;
        Self::einsum(vec![(self.clone(), ids([0, 0]))], &[])
    }

    pub fn sum(&self, axis: usize) -> Result<Self> {
        self.reduce(&self.except(axis)?)
    }

    pub fn sum_all(&self) -> Result<Self> {
        self.reduce(&[])
    }

    pub fn squared_norm(&self) -> Result<Self> {
        self.hadamard(self)?.sum_all()
    }

    /// Normalize exponentials independently along `axis`.
    pub fn softmax(&self, axis: usize) -> Result<Self> {
        let free = self.except(axis)?;
        let exp = self.map(Unary::Exp);
        exp.binary(&exp.reduce(&free)?.reciprocal(), &free)
    }

    pub fn inverse(&self) -> Result<Self> {
        self.square_size()?;
        Ok(Self::new(self.axes().to_vec(), Op::Inverse(self.clone())))
    }

    pub fn logdet(&self) -> Result<Self> {
        self.square_size()?;
        Ok(Self::new(vec![], Op::LogDet(self.clone())))
    }

    pub fn solve(&self, rhs: &Self) -> Result<Self> {
        if rhs.rank() != 2 || &rhs.axes()[0] != self.square_size()? {
            return Err(TensorError::Shape);
        }
        Ok(Self::new(
            rhs.axes().to_vec(),
            Op::Solve(self.clone(), rhs.clone()),
        ))
    }

    pub fn cholesky(&self) -> Result<Self> {
        self.square_size()?;
        Ok(Self::new(self.axes().to_vec(), Op::Cholesky(self.clone())))
    }

    /// Thin SVD at full rank. For incomparable symbolic sizes specify the
    /// expected rank with `svd_with_rank`; realization verifies it.
    pub fn svd(&self, part: SvdPart) -> Result<Self> {
        let [m, n] = self.axes() else {
            return Err(TensorError::Shape);
        };
        let rank = if m.dominates(n) {
            n
        } else if n.dominates(m) {
            m
        } else {
            return Err(TensorError::Unsupported(
                "specify the rank for incomparable symbolic extents",
            ));
        };
        self.svd_with_rank(part, rank.clone())
    }

    /// Returns U, the vector of positive singular values, or Vᵀ.
    pub fn svd_with_rank(&self, part: SvdPart, rank: DimExpr) -> Result<Self> {
        let [m, n] = self.axes() else {
            return Err(TensorError::Shape);
        };
        if [&m, &n]
            .into_iter()
            .any(|&axis| &rank != axis && rank.dominates(axis))
        {
            return Err(TensorError::Shape);
        }
        let axes = match part {
            SvdPart::U => vec![m.clone(), rank],
            SvdPart::S => vec![rank],
            SvdPart::Vt => vec![rank, n.clone()],
        };
        Ok(Self::new(axes, Op::Svd(part, self.clone())))
    }

    pub(super) fn reciprocal(&self) -> Self {
        self.map(Unary::Pow(BigRational::from_integer((-1).into())))
    }

    fn square_size(&self) -> Result<&DimExpr> {
        match self.axes() {
            [a, b] if a == b => Ok(a),
            _ => Err(TensorError::Shape),
        }
    }

    fn except(&self, axis: usize) -> Result<Vec<IndexId>> {
        if axis >= self.rank() {
            return Err(TensorError::Index);
        }
        let mut free = labels(self.rank());
        free.remove(axis);
        Ok(free)
    }

    fn reduce(&self, output: &[IndexId]) -> Result<Self> {
        Self::einsum(vec![(self.clone(), labels(self.rank()))], output)
    }

    fn binary(&self, rhs: &Self, right: &[IndexId]) -> Result<Self> {
        let free = labels(self.rank());
        Self::einsum(
            vec![(self.clone(), free.clone()), (rhs.clone(), right.to_vec())],
            &free,
        )
    }
}

pub(super) fn ids<const N: usize>(indices: [usize; N]) -> Vec<IndexId> {
    indices.into_iter().map(IndexId).collect()
}
pub(super) fn labels(count: usize) -> Vec<IndexId> {
    (0..count).map(IndexId).collect()
}
