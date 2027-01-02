//! Local Jacobians are themselves index networks. Delta legs make applying
//! a direction or cotangent an ordinary contraction; no coordinates are built.
use super::kernel::{DimExpr, IndexId, Op, Result, SvdPart, TensorError, TensorExpr, Unary};
use super::operations::{ids, labels};
use crate::Expr;
use num_traits::{One, Zero};
use std::collections::{HashMap, HashSet};

impl TensorExpr {
    /// Push a single tangent through the active subgraph.
    pub fn jvp(&self, var: &Self, direction: &Self) -> Result<Self> {
        if direction.axes() != var.axes() {
            return Err(TensorError::Shape);
        }
        let mut tangent = HashMap::from([(var.clone(), direction.clone())]);
        for node in self.active(var)? {
            for (slot, input) in node.inputs().into_iter().enumerate() {
                let Some(seed) = tangent.get(input) else {
                    continue;
                };
                let term = match node.op() {
                    Op::Reshape(_) => seed.reshape(node.axes().to_vec())?,
                    Op::Add(_) => seed.clone(),
                    _ => Self::compose(&node.partial(slot)?, seed, input.rank())?,
                };
                Self::accumulate(&mut tangent, &node, term)?;
            }
        }
        Ok(tangent
            .remove(self)
            .unwrap_or_else(|| Self::zeros(self.axes().to_vec())))
    }

    /// Pull back one cotangent, accumulating fan-out before visiting each child.
    pub fn vjp(&self, var: &Self, seed: &Self) -> Result<Self> {
        if seed.axes() != self.axes() {
            return Err(TensorError::Shape);
        }
        let active = self.active(var)?;
        let needed: HashSet<_> = active.iter().collect();
        let mut adjoints = HashMap::from([(self.clone(), seed.clone())]);
        for node in active.iter().rev() {
            if node == var {
                break;
            }
            let Some(adj) = adjoints.remove(node) else {
                continue;
            };
            for (slot, input) in node.inputs().into_iter().enumerate() {
                if !needed.contains(input) {
                    continue;
                }
                let term = match node.op() {
                    Op::Reshape(_) => adj.reshape(input.axes().to_vec())?,
                    Op::Add(_) => adj.clone(),
                    _ => Self::compose(&adj, &node.partial(slot)?, node.rank())?,
                };
                Self::accumulate(&mut adjoints, input, term)?;
            }
        }
        Ok(adjoints
            .remove(var)
            .unwrap_or_else(|| Self::zeros(var.axes().to_vec())))
    }

    /// Gradient of a rank-zero expression with the shape of the input.
    pub fn gradient(&self, var: &Self) -> Result<Self> {
        if self.rank() != 0 {
            return Err(TensorError::Shape);
        }
        self.vjp(var, &Self::ones(vec![]))
    }

    /// Exact compressed Hessian action (forward over reverse).
    pub fn hvp(&self, var: &Self, direction: &Self) -> Result<Self> {
        self.gradient(var)?.jvp(var, direction)
    }

    /// JᵀJ applied to a direction for the residual objective ½‖self‖².
    pub fn gauss_newton_product(&self, var: &Self, direction: &Self) -> Result<Self> {
        self.vjp(var, &self.jvp(var, direction)?)
    }

    pub(super) fn active(&self, var: &Self) -> Result<Vec<Self>> {
        if var.variable_name().is_none() {
            return Err(TensorError::InvalidVariable);
        }
        let mut seen = HashSet::new();
        let mut active = vec![];
        for node in self.topology()? {
            if &node == var || node.inputs().iter().any(|x| seen.contains(*x)) {
                seen.insert(node.clone());
                active.push(node)
            }
        }
        Ok(active)
    }

    pub(super) fn identity_jacobian(&self) -> Result<Self> {
        let factors = self
            .axes()
            .iter()
            .enumerate()
            .map(|(i, d)| (Self::delta(d.clone()), ids([i, i + self.rank()])))
            .collect();
        Self::einsum(factors, &labels(2 * self.rank()))
    }

    /// ∂node / ∂operand, treating repeated occurrences as distinct edges.
    pub(super) fn partial(&self, slot: usize) -> Result<Self> {
        match self.op() {
            Op::Add(_) => self.identity_jacobian(),
            Op::Map(op, x) => Self::diagonal(&self.slope(op, x)?),
            Op::Lower(x) => Self::diagonal(&Self::lower_mask(x)),
            Op::Reshape(x) => x.identity_jacobian()?.reshape(Self::joined(self, x)),
            Op::Contract(factors) => self.product_partial(factors, slot),
            Op::LogDet(x) => x.inverse()?.transpose(),
            Op::Inverse(_) => Self::matrix_partial(self, self),
            Op::Solve(a, _) if slot == 0 => Self::matrix_partial(&a.inverse()?, self),
            Op::Solve(a, _) => Self::eins(
                &[
                    (a.inverse()?, &[0, 2]),
                    (Self::delta(self.axes()[1].clone()), &[1, 3]),
                ],
                4,
            ),
            Op::Cholesky(_) => {
                // dL = L Φ(L⁻¹ dX L⁻ᵀ), with Φ halving the diagonal.
                let inv = self.inverse()?;
                Self::eins(
                    &[
                        (self.clone(), &[0, 4]),
                        (Self::lower_mask(self), &[4, 1]),
                        (inv.clone(), &[4, 2]),
                        (inv, &[1, 3]),
                    ],
                    4,
                )
            }
            Op::Svd(part, x) => self.svd_partial(x, *part),
            Op::Variable(_)
            | Op::Scalar(_)
            | Op::Extent(_)
            | Op::Zero
            | Op::Ones
            | Op::Dense(_)
            | Op::Delta => unreachable!("leaves have no operand edges"),
        }
    }

    fn slope(&self, op: &Unary, x: &Self) -> Result<Self> {
        let ones = || Self::ones(x.axes().to_vec());
        match op {
            Unary::Exp => Ok(self.clone()),
            Unary::Log => Ok(x.reciprocal()),
            Unary::Abs => x.hadamard(&self.reciprocal()),
            Unary::Sin => Ok(x.map(Unary::Cos)),
            Unary::Cos => x.map(Unary::Sin).negated(),
            Unary::Tanh => ones().sub(&self.hadamard(self)?),
            Unary::Sigmoid => self.hadamard(&ones().sub(self)?),
            Unary::Softplus => Ok(x.map(Unary::Sigmoid)),
            Unary::Pow(p) => {
                let coefficient = Expr::from_rational(p.clone())?;
                if p.is_zero() {
                    return Ok(Self::zeros(x.axes().to_vec()));
                }
                if p.is_one() {
                    return Ok(ones());
                }
                x.map(Unary::Pow(p - num_rational::BigRational::one()))
                    .scale(&Self::scalar(coefficient))
            }
        }
    }

    fn product_partial(&self, factors: &[(Self, Vec<IndexId>)], slot: usize) -> Result<Self> {
        let mut rest = factors.to_vec();
        let (input, positions) = rest.remove(slot);
        let fresh = factors
            .iter()
            .flat_map(|(_, indices)| indices)
            .map(|id| id.0 + 1)
            .max()
            .unwrap_or(0);
        let mut output = labels(self.rank());
        for (i, (&label, d)) in positions.iter().zip(input.axes()).enumerate() {
            let leg = IndexId(fresh + i);
            output.push(leg);
            rest.push((Self::delta(d.clone()), vec![label, leg]));
        }
        Self::einsum(rest, &output)
    }

    fn svd_partial(&self, x: &Self, part: SvdPart) -> Result<Self> {
        let r = self.axes()[usize::from(part == SvdPart::U)].clone();
        let u = x.svd_with_rank(SvdPart::U, r.clone())?;
        let vt = x.svd_with_rank(SvdPart::Vt, r.clone())?;
        if part == SvdPart::S {
            return Self::eins(&[(u, &[1, 0]), (vt, &[0, 2])], 3);
        }
        let s = x.svd_with_rank(SvdPart::S, r)?;
        if part == SvdPart::U {
            Self::left_singular_partial(u, s, vt)
        } else {
            Self::left_singular_partial(vt.transpose()?, s, u.transpose()?)?.permute(&[1, 0, 3, 2])
        }
    }

    fn left_singular_partial(u: TensorExpr, s: TensorExpr, vt: TensorExpr) -> Result<TensorExpr> {
        // Ω_ij=(s_j P_ij+s_i P_ji)/(s_j²−s_i²), P=Uᵀ dX V. Mask the
        // diagonal *before* division; only equal distinct singular values are poles.
        let r = s.axes()[0].clone();
        let eye = TensorExpr::delta(r.clone());
        let squares = s.hadamard(&s)?;
        let row = Self::eins(&[(squares, &[1]), (TensorExpr::ones(vec![r]), &[0])], 2)?;
        let gap = row.sub(&row.transpose()?)?.add(&eye)?;
        let weight = TensorExpr::ones(eye.axes().to_vec())
            .sub(&eye)?
            .hadamard(&gap.reciprocal())?;
        let a = Self::eins(
            &[
                (u.clone(), &[0, 4]),
                (weight.clone(), &[4, 1]),
                (s.clone(), &[1]),
                (u.clone(), &[2, 4]),
                (vt.clone(), &[1, 3]),
            ],
            4,
        )?;
        let b = Self::eins(
            &[
                (u.clone(), &[0, 4]),
                (weight, &[4, 1]),
                (s.clone(), &[4]),
                (u.clone(), &[2, 1]),
                (vt.clone(), &[4, 3]),
            ],
            4,
        )?;
        let projection = TensorExpr::delta(u.axes()[0].clone()).sub(&u.matmul(&u.transpose()?)?)?;
        let normal = Self::eins(
            &[(projection, &[0, 2]), (vt, &[1, 3]), (s.reciprocal(), &[1])],
            4,
        )?;
        a.add(&b)?.add(&normal)
    }

    fn matrix_partial(left: &TensorExpr, right: &TensorExpr) -> Result<TensorExpr> {
        Self::eins(&[(left.clone(), &[0, 2]), (right.clone(), &[3, 1])], 4)?.negated()
    }

    fn lower_mask(x: &TensorExpr) -> TensorExpr {
        TensorExpr::new(
            x.axes().to_vec(),
            Op::Lower(TensorExpr::ones(x.axes().to_vec())),
        )
    }

    fn diagonal(slope: &Self) -> Result<Self> {
        let free = labels(2 * slope.rank());
        Self::einsum(
            vec![
                (slope.clone(), labels(slope.rank())),
                (slope.identity_jacobian()?, free.clone()),
            ],
            &free,
        )
    }

    fn eins(factors: &[(TensorExpr, &[usize])], rank: usize) -> Result<TensorExpr> {
        TensorExpr::einsum(
            factors
                .iter()
                .map(|(x, idx)| (x.clone(), idx.iter().copied().map(IndexId).collect()))
                .collect(),
            &labels(rank),
        )
    }

    fn accumulate(
        map: &mut HashMap<TensorExpr, TensorExpr>,
        node: &TensorExpr,
        term: TensorExpr,
    ) -> Result<()> {
        if let Some(sum) = map.get_mut(node) {
            *sum = sum.add(&term)?
        } else {
            map.insert(node.clone(), term);
        }
        Ok(())
    }

    pub(super) fn joined(a: &TensorExpr, b: &TensorExpr) -> Vec<DimExpr> {
        a.axes().iter().chain(b.axes()).cloned().collect()
    }

    /// Compose adjacent Jacobian blocks, contracting just the intermediate legs.
    pub(super) fn compose(
        left: &TensorExpr,
        right: &TensorExpr,
        shared: usize,
    ) -> Result<TensorExpr> {
        let offset = left.rank() - shared;
        let right_ids = (offset..offset + right.rank()).map(IndexId).collect();
        let output = (0..offset)
            .chain(left.rank()..offset + right.rank())
            .map(IndexId)
            .collect::<Vec<_>>();
        TensorExpr::einsum(
            vec![
                (left.clone(), labels(left.rank())),
                (right.clone(), right_ids),
            ],
            &output,
        )
    }
}
