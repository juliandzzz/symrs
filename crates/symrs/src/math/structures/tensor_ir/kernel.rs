use crate::math::SymbolicMatrixError;
use crate::{Expr, ExprError};
use num_bigint::BigUint;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashSet},
    fmt,
    hash::{DefaultHasher, Hash, Hasher},
    num::NonZeroUsize,
    sync::Arc,
};
use thiserror::Error;

pub type Result<T> = std::result::Result<T, TensorError>;

#[derive(Debug, Error)]
pub enum TensorError {
    #[error("incompatible tensor shapes")]
    Shape,
    #[error("invalid or unbound Einstein index or axis")]
    Index,
    #[error("dimension or contraction cost overflow")]
    DimensionOverflow,
    #[error("unbound dimension {0}")]
    UnboundDimension(String),
    #[error("unbound tensor variable {0}")]
    UnboundVariable(String),
    #[error("expected a tensor variable")]
    InvalidVariable,
    #[error("{0}")]
    Unsupported(&'static str),
    #[error(transparent)]
    Scalar(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
}
/// A positive extent: a nonzero polynomial in positive named sizes.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct DimExpr(BTreeMap<Vec<String>, BigUint>);

impl DimExpr {
    pub fn known(size: NonZeroUsize) -> Self {
        Self(BTreeMap::from([(Vec::new(), size.get().into())]))
    }

    pub fn one() -> Self {
        Self::known(NonZeroUsize::MIN)
    }

    pub fn named(name: impl Into<String>) -> Self {
        Self(BTreeMap::from([(vec![name.into()], BigUint::one())]))
    }

    pub fn plus(&self, rhs: &Self) -> Self {
        let mut terms = self.0.clone();
        for (factors, coefficient) in &rhs.0 {
            *terms.entry(factors.clone()).or_default() += coefficient;
        }
        Self(terms)
    }

    pub fn product(&self, rhs: &Self) -> Self {
        let mut terms = BTreeMap::<_, BigUint>::new();
        for (left, a) in &self.0 {
            for (right, b) in &rhs.0 {
                let mut factors = left.clone();
                factors.extend_from_slice(right);
                factors.sort_unstable();
                *terms.entry(factors).or_default() += a * b;
            }
        }
        Self(terms)
    }

    /// The fixed coefficient and named factors of a single-term extent.
    ///
    /// # Panics
    /// Panics for a sum of distinct monomials; use [`Self::terms`] for arbitrary extents.
    pub fn monomial(&self) -> (&BigUint, impl ExactSizeIterator<Item = &str> + '_) {
        assert_eq!(self.0.len(), 1, "extent is not a monomial");
        self.terms().next().expect("dimensions are positive")
    }

    /// The coefficient and named factors of each monomial, in canonical order.
    pub fn terms(
        &self,
    ) -> impl ExactSizeIterator<Item = (&BigUint, impl ExactSizeIterator<Item = &str> + '_)> {
        self.0
            .iter()
            .map(|(factors, coefficient)| (coefficient, factors.iter().map(String::as_str)))
    }

    pub(super) fn dominates(&self, other: &Self) -> bool {
        other
            .0
            .iter()
            .all(|(term, value)| self.0.get(term).is_some_and(|x| x >= value))
    }

    /// Evaluates this extent with checked machine-size arithmetic.
    pub fn realize(&self, sizes: &BTreeMap<String, NonZeroUsize>) -> Result<usize> {
        self.terms()
            .try_fold(0_usize, |sum, (coefficient, mut factors)| {
                symrs_core::check_cancelled()?;
                let fixed = coefficient
                    .to_usize()
                    .ok_or(TensorError::DimensionOverflow)?;
                let product = factors.try_fold(fixed, |acc, name| {
                    let size = sizes
                        .get(name)
                        .ok_or_else(|| TensorError::UnboundDimension(name.into()))?;
                    acc.checked_mul(size.get())
                        .ok_or(TensorError::DimensionOverflow)
                })?;
                sum.checked_add(product)
                    .ok_or(TensorError::DimensionOverflow)
            })
    }
}

/// A label is local to one Einstein product, not a global axis identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct IndexId(pub usize);

#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Axis {
    pub index: IndexId,
    pub extent: DimExpr,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum Unary {
    Abs,
    Exp,
    Log,
    Sin,
    Cos,
    Tanh,
    Sigmoid,
    Softplus,
    Pow(BigRational),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum SvdPart {
    U,
    S,
    Vt,
}

/// Immutable tensor DAG. Clones share their children and cached fingerprint.
#[derive(Clone)]
pub struct TensorExpr(Arc<Node<Self>>);

struct Node<T> {
    axes: Vec<DimExpr>,
    op: Op<T>,
    fingerprint: u64,
}

/// One operation layer. For a contraction, labels `0..rank` are free
/// axes in order; the remaining labels are local summation variables.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum Op<T> {
    Extent(DimExpr),
    Variable(String),
    Scalar(Expr),
    Dense(Vec<Expr>),
    Zero,
    Ones,
    Delta,
    Add(Vec<T>),
    Map(Unary, T),
    Contract(Vec<(T, Vec<IndexId>)>),
    Reshape(T),
    Inverse(T),
    LogDet(T),
    Solve(T, T),
    Cholesky(T),
    Svd(SvdPart, T),
    Lower(T),
}

impl<T> Op<T> {
    /// Retain the operation and labels while replacing the operand references.
    /// For example, map an expression DAG into a table indexed by node number.
    pub fn map_inputs<U>(&self, mut f: impl FnMut(&T) -> U) -> Op<U> {
        match self {
            Self::Extent(d) => Op::Extent(d.clone()),
            Self::Variable(x) => Op::Variable(x.clone()),
            Self::Scalar(x) => Op::Scalar(x.clone()),
            Self::Dense(entries) => Op::Dense(entries.clone()),
            Self::Zero => Op::Zero,
            Self::Ones => Op::Ones,
            Self::Delta => Op::Delta,
            Self::Add(terms) => Op::Add(terms.iter().map(f).collect()),
            Self::Map(op, x) => Op::Map(op.clone(), f(x)),
            Self::Contract(fs) => {
                Op::Contract(fs.iter().map(|(x, idx)| (f(x), idx.clone())).collect())
            }
            Self::Reshape(x) => Op::Reshape(f(x)),
            Self::Inverse(x) => Op::Inverse(f(x)),
            Self::LogDet(x) => Op::LogDet(f(x)),
            Self::Solve(x, y) => Op::Solve(f(x), f(y)),
            Self::Cholesky(x) => Op::Cholesky(f(x)),
            Self::Svd(p, x) => Op::Svd(*p, f(x)),
            Self::Lower(x) => Op::Lower(f(x)),
        }
    }
}

impl TensorExpr {
    pub fn variable(name: impl Into<String>, axes: Vec<DimExpr>) -> Self {
        Self::new(axes, Op::Variable(name.into()))
    }

    /// A scalar equal to the realized size, not an independent AD variable.
    pub fn extent(dim: DimExpr) -> Self {
        Self::new(vec![], Op::Extent(dim))
    }

    /// Embed a scalar expression independent of tensor variables.
    pub fn scalar(value: Expr) -> Self {
        Self::new(vec![], Op::Scalar(value))
    }

    pub fn zeros(axes: Vec<DimExpr>) -> Self {
        if axes.is_empty() {
            Self::scalar(Expr::integer(0))
        } else {
            Self::new(axes, Op::Zero)
        }
    }

    pub fn ones(axes: Vec<DimExpr>) -> Self {
        if axes.is_empty() {
            Self::scalar(Expr::integer(1))
        } else {
            Self::new(axes, Op::Ones)
        }
    }

    /// Kronecker delta, equivalently a matrix identity.
    pub fn delta(size: DimExpr) -> Self {
        Self::new(vec![size.clone(), size], Op::Delta)
    }

    pub fn axes(&self) -> &[DimExpr] {
        &self.0.axes
    }

    pub fn rank(&self) -> usize {
        self.axes().len()
    }

    /// Pair local Einstein labels with extents in source axis order.
    pub fn indexed_axes(&self, labels: &[IndexId]) -> Result<Vec<Axis>> {
        if labels.len() != self.rank() {
            return Err(TensorError::Index);
        }
        Ok(labels
            .iter()
            .zip(self.axes())
            .map(|(&index, extent)| Axis {
                index,
                extent: extent.clone(),
            })
            .collect())
    }

    pub fn variable_name(&self) -> Option<&str> {
        if let Op::Variable(name) = self.op() {
            Some(name)
        } else {
            None
        }
    }

    /// Recognize a structural zero without erasing scalar domain restrictions.
    pub fn is_zero(&self) -> bool {
        matches!(self.op(), Op::Zero)
            || matches!(self.op(),Op::Scalar(x) if x.is_zero() && x.domain_conditions().is_empty())
    }

    pub(super) fn is_one(&self) -> bool {
        matches!(self.op(),Op::Scalar(x) if x.as_rational().is_some_and(One::is_one)&&x.domain_conditions().is_empty())
    }

    /// Apply a unary operation per entry. Evaluation and differentiation reject a zero exponent denominator.
    pub fn map(&self, op: Unary) -> Self {
        let op = match op {
            Unary::Pow(p) if !p.denom().is_zero() => {
                let power = BigRational::new(p.numer().clone(), p.denom().clone());
                if power.is_one() {
                    return self.clone();
                }
                Unary::Pow(power)
            }
            other => other,
        };
        Self::new(self.axes().to_vec(), Op::Map(op, self.clone()))
    }

    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.axes() != rhs.axes() {
            return Err(TensorError::Shape);
        }
        if self.is_zero() {
            return Ok(rhs.clone());
        }
        if rhs.is_zero() {
            return Ok(self.clone());
        }
        let mut terms = vec![self.clone(), rhs.clone()];
        terms.sort_unstable();
        Ok(Self::new(self.axes().to_vec(), Op::Add(terms)))
    }

    /// Regroup a row-major layout without changing its symbolic volume.
    pub fn reshape(&self, axes: Vec<DimExpr>) -> Result<Self> {
        if axes == self.axes() {
            return Ok(self.clone());
        }
        if volume(&axes) != volume(self.axes()) {
            return Err(TensorError::Shape);
        }
        match self.op() {
            Op::Reshape(x) => x.reshape(axes),
            Op::Ones => Ok(Self::ones(axes)),
            Op::Zero => Ok(Self::zeros(axes)),
            _ => Ok(Self::new(axes, Op::Reshape(self.clone()))),
        }
    }

    /// Count distinct subexpressions, not paths through shared branches.
    pub fn node_count(&self) -> usize {
        let mut pending = vec![self];
        let mut seen = HashSet::new();
        while let Some(node) = pending.pop() {
            if seen.insert(node) {
                pending.extend(node.inputs())
            }
        }
        seen.len()
    }

    pub(super) fn new(axes: Vec<DimExpr>, op: Op<Self>) -> Self {
        let mut h = DefaultHasher::new();
        (&axes, &op).hash(&mut h);
        Self(Arc::new(Node {
            axes,
            op,
            fingerprint: h.finish(),
        }))
    }

    /// Borrow the root operation; construction goes through checked tensor methods.
    pub fn op(&self) -> &Op<Self> {
        &self.0.op
    }

    pub(super) fn inputs(&self) -> Vec<&Self> {
        match self.op() {
            Op::Extent(_)
            | Op::Variable(_)
            | Op::Scalar(_)
            | Op::Dense(_)
            | Op::Zero
            | Op::Ones
            | Op::Delta => vec![],
            Op::Add(terms) => terms.iter().collect(),
            Op::Contract(factors) => factors.iter().map(|(x, _)| x).collect(),
            Op::Solve(a, b) => vec![a, b],
            Op::Map(_, x)
            | Op::Svd(_, x)
            | Op::Reshape(x)
            | Op::Inverse(x)
            | Op::LogDet(x)
            | Op::Cholesky(x)
            | Op::Lower(x) => vec![x],
        }
    }

    /// Distinct nodes in dependency order, with this expression last.
    pub fn topology(&self) -> Result<Vec<Self>> {
        let mut pending = vec![(self, false)];
        let mut order = vec![];
        let mut seen = HashSet::new();
        while let Some((x, visited)) = pending.pop() {
            symrs_core::check_cancelled()?;
            if visited {
                order.push(x.clone())
            } else if seen.insert(x) {
                pending.push((x, true));
                pending.extend(x.inputs().into_iter().map(|child| (child, false)));
            }
        }
        Ok(order)
    }
}

pub(super) fn volume(axes: &[DimExpr]) -> DimExpr {
    axes.iter().fold(DimExpr::one(), |s, d| s.product(d))
}

impl Hash for TensorExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.fingerprint.hash(state)
    }
}
impl PartialEq for TensorExpr {
    fn eq(&self, rhs: &Self) -> bool {
        self.cmp(rhs) == Ordering::Equal
    }
}
impl Eq for TensorExpr {}
impl PartialOrd for TensorExpr {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl Ord for TensorExpr {
    fn cmp(&self, rhs: &Self) -> Ordering {
        if Arc::ptr_eq(&self.0, &rhs.0) {
            return Ordering::Equal;
        }
        let order = self.0.fingerprint.cmp(&rhs.0.fingerprint);
        if order != Ordering::Equal {
            return order;
        }
        // Equal fingerprints are not proofs. Compare the DAG, not its exponentially
        // larger tree unfolding when both sides were built independently.
        let mut stack = vec![(self, rhs)];
        let mut visited = HashSet::new();
        while let Some((a, b)) = stack.pop() {
            if Arc::ptr_eq(&a.0, &b.0) || !visited.insert((Arc::as_ptr(&a.0), Arc::as_ptr(&b.0))) {
                continue;
            }
            let order =
                a.0.fingerprint
                    .cmp(&b.0.fingerprint)
                    .then_with(|| a.axes().cmp(b.axes()))
                    .then_with(|| a.op().map_inputs(|_| ()).cmp(&b.op().map_inputs(|_| ())));
            if order != Ordering::Equal {
                return order;
            }
            stack.extend(a.inputs().into_iter().zip(b.inputs()));
        }
        Ordering::Equal
    }
}
impl fmt::Debug for TensorExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorExpr")
            .field("axes", &self.axes())
            .field("op", &self.op().map_inputs(|x| x.0.fingerprint))
            .finish()
    }
}
