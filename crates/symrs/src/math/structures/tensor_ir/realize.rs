//! Checked row-major evaluation of the tensor DAG into exact scalar expressions.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap, hash_map::Entry},
    num::NonZeroUsize,
};

use num_traits::{One, Signed};
use symrs_core::{DomainCondition, Expr, check_cancelled};

use super::kernel::{DimExpr, IndexId, Op, Result, SvdPart, TensorError, TensorExpr, Unary};
use crate::math::primitives::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::math::structures::symbolic_expr_matrix::SymbolicExprMatrix;

/// Concrete positive dimensions and row-major variable assignments.
/// Set all named dimensions before binding. Changing a dimension invalidates
/// assignments whose concrete shape no longer matches, even at equal volume.
#[derive(Clone, Debug, Default)]
pub struct TensorBindings {
    sizes: BTreeMap<String, NonZeroUsize>,
    variables: HashMap<TensorExpr, Dense>,
}

impl TensorBindings {
    pub fn set_size(&mut self, name: impl Into<String>, size: NonZeroUsize) {
        self.sizes.insert(name.into(), size);
    }

    /// Assigns elements in row-major order (one element for a scalar).
    pub fn bind(&mut self, var: &TensorExpr, entries: Vec<Expr>) -> Result<()> {
        let shape = self.variable_shape(var)?;
        if volume(&shape)? != entries.len() {
            return Err(TensorError::Shape);
        }
        self.variables.insert(var.clone(), Dense { shape, entries });
        Ok(())
    }

    /// Assigns a rank-two variable, checking both axes and retaining matrix guards.
    pub fn bind_matrix(&mut self, var: &TensorExpr, matrix: &SymbolicExprMatrix) -> Result<()> {
        let shape = self.variable_shape(var)?;
        if shape != [matrix.rows(), matrix.columns()] {
            return Err(TensorError::Shape);
        }
        let entries = matrix_entries(matrix)?;
        self.variables.insert(var.clone(), Dense { shape, entries });
        Ok(())
    }

    /// Realizes the tensor in row-major order, evaluating each distinct node once.
    pub fn evaluate(&self, expr: &TensorExpr) -> Result<Vec<Expr>> {
        let order = expr.topology()?;
        let mut last_use = HashMap::new();
        for (step, node) in order.iter().enumerate() {
            check_cancelled()?;
            for input in node.inputs() {
                last_use.insert(input, step);
            }
        }
        let mut values = HashMap::new();
        let mut decompositions = HashMap::new();
        for (step, node) in order.iter().enumerate() {
            let shape = self.shape(node)?;
            let entries = self.lower(node, &shape, &values, &mut decompositions)?;
            if node == expr {
                return Ok(entries);
            }
            values.insert(node.clone(), Dense { shape, entries });
            for input in node.inputs() {
                if last_use[input] == step {
                    values.remove(input);
                    decompositions.remove(input);
                }
            }
        }
        unreachable!("a tensor topology contains its root")
    }

    /// Realizes a rank-two expression as a symbolic matrix.
    pub fn matrix(&self, expr: &TensorExpr) -> Result<SymbolicExprMatrix> {
        let shape = self.shape(expr)?;
        if shape.len() != 2 {
            return Err(TensorError::Shape);
        }
        as_matrix(&shape, self.evaluate(expr)?)
    }

    /// Row-major matricization: the first `row_axes` axes index the rows.
    /// For a Hessian of a rank-r parameter use `row_axes = r`.
    pub fn unfold(&self, expr: &TensorExpr, row_axes: usize) -> Result<SymbolicExprMatrix> {
        let shape = self.shape(expr)?;
        let (rows, cols) = shape.split_at_checked(row_axes).ok_or(TensorError::Index)?;
        as_matrix(&[volume(rows)?, volume(cols)?], self.evaluate(expr)?)
    }

    fn variable_shape(&self, var: &TensorExpr) -> Result<Vec<usize>> {
        if !matches!(var.op(), Op::Variable(_)) {
            return Err(TensorError::InvalidVariable);
        }
        self.shape(var)
    }

    fn shape(&self, node: &TensorExpr) -> Result<Vec<usize>> {
        check_cancelled()?;
        node.axes()
            .iter()
            .map(|axis| axis.realize(&self.sizes))
            .collect()
    }

    fn lower(
        &self,
        node: &TensorExpr,
        shape: &[usize],
        values: &HashMap<TensorExpr, Dense>,
        decompositions: &mut HashMap<TensorExpr, Svd>,
    ) -> Result<Vec<Expr>> {
        let count = volume(shape)?;
        match node.op() {
            Op::Variable(name) => {
                let value = self
                    .variables
                    .get(node)
                    .ok_or_else(|| TensorError::UnboundVariable(name.clone()))?;
                if value.shape != shape {
                    return Err(TensorError::Shape);
                }
                copy_entries(&value.entries)
            }
            Op::Scalar(x) => Ok(vec![x.clone()]),
            Op::Extent(axis) => Ok(vec![Expr::integer(axis.realize(&self.sizes)?)]),
            Op::Dense(entries) => copy_entries(entries),
            Op::Zero | Op::Ones => {
                let value = Expr::integer(u8::from(matches!(node.op(), Op::Ones)));
                generate(count, |_| Ok(value.clone()))
            }
            Op::Delta => generate(count, |i| {
                Ok(Expr::integer(u8::from(i / shape[1] == i % shape[1])))
            }),
            Op::Add(terms) => generate(count, |i| {
                Ok(Expr::add(
                    terms.iter().map(|x| values[x].entries[i].clone()),
                ))
            }),
            Op::Map(op, x) => generate(count, |i| apply(op, &values[x].entries[i])),
            Op::Contract(factors) => contract(factors, node.rank(), values),
            Op::Reshape(x) => copy_entries(&values[x].entries),
            Op::Lower(x) => lower_triangle(&values[x]),
            Op::Inverse(x) => matrix_entries(&values[x].matrix()?.inverse()?),
            Op::LogDet(x) => Ok(vec![real_log(values[x].matrix()?.determinant()?)?]),
            Op::Solve(a, b) => matrix_entries(&values[a].matrix()?.solve(&values[b].matrix()?)?),
            Op::Cholesky(x) => matrix_entries(&values[x].matrix()?.cholesky_decomposition()?),
            Op::Svd(part, x) => {
                let svd = match decompositions.entry(x.clone()) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => {
                        entry.insert(values[x].matrix()?.singular_value_decomposition()?)
                    }
                };
                svd_entries(svd, *part, shape)
            }
        }
    }
}

impl TensorExpr {
    /// Embeds a nonempty symbolic matrix, including guards on implicit zeros.
    pub fn from_matrix(matrix: &SymbolicExprMatrix) -> Result<Self> {
        let axes = [matrix.rows(), matrix.columns()]
            .into_iter()
            .map(|n| {
                NonZeroUsize::new(n)
                    .map(DimExpr::known)
                    .ok_or(TensorError::Shape)
            })
            .collect::<Result<_>>()?;
        Ok(Self::new(axes, Op::Dense(matrix_entries(matrix)?)))
    }
}

#[derive(Clone, Debug)]
struct Dense {
    shape: Vec<usize>,
    entries: Vec<Expr>,
}

impl Dense {
    fn matrix(&self) -> Result<SymbolicExprMatrix> {
        as_matrix(&self.shape, self.entries.iter().cloned())
    }
}

fn as_matrix(
    shape: &[usize],
    entries: impl IntoIterator<Item = Expr>,
) -> Result<SymbolicExprMatrix> {
    let [rows, cols] = *shape else {
        return Err(TensorError::Shape);
    };
    let triples = entries
        .into_iter()
        .enumerate()
        .map(|(i, x)| (i / cols, i % cols, x));
    Ok(SymbolicExprMatrix::from_triplets(rows, cols, triples)?)
}

fn matrix_entries(matrix: &SymbolicExprMatrix) -> Result<Vec<Expr>> {
    let (rows, cols) = matrix.shape();
    generate(volume(&[rows, cols])?, |i| {
        Ok(matrix.guarded_entry(i / cols, i % cols))
    })
}

// The matrix kernel returns U, diagonal S and V, all at the actual rank.
type Svd = (SymbolicExprMatrix, SymbolicExprMatrix, SymbolicExprMatrix);

fn svd_entries((u, s, v): &Svd, part: SvdPart, shape: &[usize]) -> Result<Vec<Expr>> {
    let rank = s.rows();
    match part {
        SvdPart::U if shape == [u.rows(), rank] => matrix_entries(u),
        SvdPart::S if shape == [rank] => generate(rank, |i| Ok(s.guarded_entry(i, i))),
        SvdPart::Vt if shape == [rank, v.rows()] => generate(volume(shape)?, |i| {
            Ok(v.guarded_entry(i % v.rows(), i / v.rows()))
        }),
        _ => Err(TensorError::Shape),
    }
}

fn lower_triangle(input: &Dense) -> Result<Vec<Expr>> {
    let cols = input.shape[1];
    let half = Expr::rational(1, 2)?;
    generate(input.entries.len(), |i| {
        let x = &input.entries[i];
        Ok(match (i / cols).cmp(&(i % cols)) {
            std::cmp::Ordering::Less => {
                Expr::integer(0).with_conditions(x.domain_conditions().iter().cloned())
            }
            std::cmp::Ordering::Equal => x * &half,
            std::cmp::Ordering::Greater => x.clone(),
        })
    })
}

fn apply(op: &Unary, x: &Expr) -> Result<Expr> {
    Ok(match op {
        Unary::Abs => match x.as_rational() {
            Some(q) if q.is_negative() => -x,
            Some(_) => x.clone(),
            None => crate::abs(x),
        },
        Unary::Pow(p) => Expr::pow_rational(x.clone(), p.clone())?,
        Unary::Log => real_log(x.clone())?,
        Unary::Sin | Unary::Tanh if x.is_zero() => x.clone(),
        Unary::Exp | Unary::Cos if x.is_zero() => {
            Expr::integer(1).with_conditions(x.domain_conditions().iter().cloned())
        }
        Unary::Exp => crate::exp(x),
        Unary::Sin => crate::sin(x),
        Unary::Cos => crate::cos(x),
        Unary::Tanh => Expr::apply("tanh", [x.clone()]),
        Unary::Sigmoid => Expr::pow(Expr::integer(1) + apply(&Unary::Exp, &-x)?, -1)?,
        Unary::Softplus => real_log(Expr::integer(1) + apply(&Unary::Exp, x)?)?,
    })
}

fn real_log(x: Expr) -> Result<Expr> {
    if let Some(q) = x.as_rational() {
        if !q.is_positive() {
            return Err(TensorError::Unsupported(
                "real logarithm requires a positive argument",
            ));
        }
        return Ok(if q.is_one() {
            Expr::integer(0).with_conditions(x.domain_conditions().iter().cloned())
        } else {
            crate::ln(x)
        });
    }
    Ok(
        crate::ln(&x).with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [x],
        )),
    )
}

fn volume(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or(TensorError::DimensionOverflow)
}

fn copy_entries(entries: &[Expr]) -> Result<Vec<Expr>> {
    generate(entries.len(), |i| Ok(entries[i].clone()))
}

fn generate(count: usize, mut value: impl FnMut(usize) -> Result<Expr>) -> Result<Vec<Expr>> {
    check_cancelled()?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|_| TensorError::DimensionOverflow)?;
    for i in 0..count {
        check_cancelled()?;
        entries.push(value(i)?);
    }
    Ok(entries)
}

/// Eliminate a dummy as soon as its last incident factors meet. Never form
/// the Cartesian product of unrelated summation axes (e.g. a matrix chain).
fn contract(
    inputs: &[(TensorExpr, Vec<IndexId>)],
    rank: usize,
    values: &HashMap<TensorExpr, Dense>,
) -> Result<Vec<Expr>> {
    let mut sizes = BTreeMap::new();
    let mut factors = Vec::with_capacity(inputs.len());
    for (x, labels) in inputs {
        check_cancelled()?;
        let value = &values[x];
        sizes.extend(labels.iter().copied().zip(value.shape.iter().copied()));
        factors.push(Factor {
            labels: labels.clone(),
            entries: Cow::Borrowed(&value.entries),
        });
    }
    while let Some((i, j)) = next_pair(&factors, rank, &sizes)? {
        let mut selected = vec![factors.swap_remove(j)];
        if i != j {
            selected.push(factors.swap_remove(i));
        }
        let live: BTreeSet<_> = factors.iter().flat_map(|x| &x.labels).copied().collect();
        let result = project(&selected, &sizes, |id| id.0 < rank || live.contains(&id))?;
        factors.push(result);
    }
    if factors.len() == 1 && factors[0].labels.iter().copied().eq((0..rank).map(IndexId)) {
        return Ok(factors.pop().expect("one factor").entries.into_owned());
    }
    Ok(project(&factors, &sizes, |_| true)?.entries.into_owned())
}

struct Factor<'a> {
    labels: Vec<IndexId>,
    entries: Cow<'a, [Expr]>,
}

// Prefer single-factor reductions. For each shared dummy, consider the two
// smallest incident tensors; divide their Cartesian cost by its extent.
fn next_pair(
    factors: &[Factor<'_>],
    rank: usize,
    sizes: &BTreeMap<IndexId, usize>,
) -> Result<Option<(usize, usize)>> {
    let mut owners = BTreeMap::<IndexId, BTreeSet<(usize, usize)>>::new();
    for (i, factor) in factors.iter().enumerate() {
        check_cancelled()?;
        for &label in &factor.labels {
            if label.0 >= rank {
                owners
                    .entry(label)
                    .or_default()
                    .insert((factor.entries.len(), i));
            }
        }
    }
    let mut best = None;
    for (id, incident) in owners {
        let mut incident = incident.into_iter();
        let (a, i) = incident.next().expect("incident axis");
        let Some((b, j)) = incident.next() else {
            return Ok(Some((i, i)));
        };
        let cost = (a / sizes[&id]) as u128 * b as u128;
        let candidate = (cost, i.min(j), i.max(j));
        best = Some(best.map_or(candidate, |old| candidate.min(old)));
    }
    Ok(best.map(|(_, i, j)| (i, j)))
}

// Sort free labels into destination order, then put the reduction axes
// innermost. Repeated labels read the same digit, selecting a diagonal.
fn project(
    factors: &[Factor<'_>],
    sizes: &BTreeMap<IndexId, usize>,
    keep: impl Fn(IndexId) -> bool,
) -> Result<Factor<'static>> {
    let all: BTreeSet<_> = factors.iter().flat_map(|x| &x.labels).copied().collect();
    let (labels, summed): (Vec<_>, Vec<_>) = all.into_iter().partition(|&id| keep(id));
    let mut strides = BTreeMap::new();
    let mut span = 1usize;
    for &id in labels.iter().chain(&summed).rev() {
        let size = sizes[&id];
        strides.insert(id, (span, size));
        span = span
            .checked_mul(size)
            .ok_or(TensorError::DimensionOverflow)?;
    }
    let width = labels.last().map_or(span, |id| strides[id].0);
    let views: Vec<_> = factors
        .iter()
        .map(|factor| View {
            entries: &factor.entries,
            digits: factor.labels.iter().map(|id| strides[id]).collect(),
        })
        .collect();
    let product = |flat| Expr::mul(views.iter().map(|x| x.at(flat).clone()));
    let mut terms = Vec::new();
    terms
        .try_reserve_exact(width)
        .map_err(|_| TensorError::DimensionOverflow)?;
    let entries = generate(span / width, |out| {
        if width == 1 {
            return Ok(product(out));
        }
        for k in 0..width {
            check_cancelled()?;
            terms.push(product(out * width + k));
        }
        Ok(Expr::add(terms.drain(..)))
    })?;
    Ok(Factor {
        labels,
        entries: Cow::Owned(entries),
    })
}

struct View<'a> {
    entries: &'a [Expr],
    digits: Vec<(usize, usize)>,
}

impl View<'_> {
    fn at(&self, flat: usize) -> &Expr {
        // Every partial offset is bounded by the validated input volume.
        let offset = self.digits.iter().fold(0, |offset, &(stride, size)| {
            offset * size + (flat / stride) % size
        });
        &self.entries[offset]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational;
    use symrs_core::{sym, with_timeout};

    fn dim(n: usize) -> DimExpr {
        DimExpr::known(NonZeroUsize::new(n).unwrap())
    }

    #[test]
    fn exact_matrix_round_trip_and_factorizations() -> Result<()> {
        let mut env = TensorBindings::default();
        let a = TensorExpr::variable("a", vec![dim(2), dim(2)]);
        let matrix = SymbolicExprMatrix::from_rows(vec![
            vec![Expr::integer(4), Expr::integer(2)],
            vec![Expr::integer(2), Expr::integer(10)],
        ])?;
        env.bind_matrix(&a, &matrix)?;
        let b = TensorExpr::from_matrix(&SymbolicExprMatrix::from_rows(vec![
            vec![Expr::integer(8)],
            vec![Expr::integer(22)],
        ])?)?;
        assert_eq!(env.evaluate(&a.solve(&b)?)?, [1, 2].map(Expr::integer));
        assert_eq!(
            env.evaluate(&a.cholesky()?)?,
            [2, 0, 1, 3].map(Expr::integer)
        );
        assert_eq!(env.evaluate(&a.logdet()?)?, [crate::ln(Expr::integer(36))]);
        let id = a.matmul(&a.inverse()?)?;
        assert_eq!(env.evaluate(&id)?, [1, 0, 0, 1].map(Expr::integer));
        assert_eq!(env.matrix(&a)?, matrix);
        Ok(())
    }

    #[test]
    fn svd_checks_rank_and_returns_a_vector_and_transposed_right_factor() -> Result<()> {
        let mut env = TensorBindings::default();
        let a = TensorExpr::variable("a", vec![dim(2), dim(3)]);
        let entries = [0, 0, 0, 0, 3, 4].map(Expr::integer);
        env.bind(&a, entries.to_vec())?;
        assert!(matches!(
            env.evaluate(&a.svd(SvdPart::S)?),
            Err(TensorError::Shape)
        ));
        let component = |part| a.svd_with_rank(part, dim(1));
        let s = component(SvdPart::S)?;
        assert_eq!(env.evaluate(&s)?, [Expr::integer(5)]);
        let product = component(SvdPart::U)?
            .scale(&s.reshape(vec![])?)?
            .matmul(&component(SvdPart::Vt)?)?;
        assert_eq!(env.evaluate(&product)?, entries);
        Ok(())
    }

    #[test]
    fn matrix_wide_guards_survive_implicit_zeros_and_projection() -> Result<()> {
        let env = TensorBindings::default();
        let x = sym("x");
        let guarded_zero = Expr::integer(0) * Expr::pow(x.clone(), -1)?;
        let matrix = SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, guarded_zero)])?;
        let a = TensorExpr::from_matrix(&matrix)?;
        assert_eq!(
            env.matrix(&a)?.domain_conditions(),
            &[DomainCondition::NonZero(x.clone())]
        );
        assert_eq!(
            env.evaluate(&a.trace()?)?[0].domain_conditions(),
            matrix.domain_conditions()
        );
        let scalar = TensorExpr::scalar(x.clone());
        assert_eq!(
            env.evaluate(&scalar.map(Unary::Log))?[0].domain_conditions(),
            &[DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [x]
            )]
        );
        Ok(())
    }

    #[test]
    fn dummy_shared_by_three_factors_survives_the_first_pair() -> Result<()> {
        let mut env = TensorBindings::default();
        let x = TensorExpr::variable("x", vec![dim(2), dim(3)]);
        let w = TensorExpr::variable("w", vec![dim(3)]);
        env.bind(&x, (1..=6).map(Expr::integer).collect())?;
        env.bind(&w, (2..=4).map(Expr::integer).collect())?;
        let [i, j, k] = [3, 5, 7].map(IndexId);
        let gram = TensorExpr::einsum(
            vec![(x.clone(), vec![i, k]), (x, vec![j, k]), (w, vec![k])],
            &[i, j],
        )?;
        assert_eq!(env.evaluate(&gram)?, [50, 110, 110, 251].map(Expr::integer));
        assert_eq!(env.evaluate(&gram.trace()?)?, [Expr::integer(301)]);
        Ok(())
    }

    #[test]
    fn matrix_chain_does_not_materialize_the_full_dummy_space() -> Result<()> {
        let mut env = TensorBindings::default();
        let x = TensorExpr::variable("x", vec![dim(2), dim(2)]);
        env.bind(&x, [1, 1, 0, 1].map(Expr::integer).to_vec())?;
        let factors = (0..70)
            .map(|k| (x.clone(), vec![IndexId(k), IndexId(k + 1)]))
            .collect();
        let power = TensorExpr::einsum(factors, &[IndexId(0), IndexId(70)])?;
        assert_eq!(env.evaluate(&power)?, [1, 70, 0, 1].map(Expr::integer));
        Ok(())
    }

    #[test]
    fn rejects_missing_sizes_stale_shapes_and_invalid_assignments() -> Result<()> {
        let mut env = TensorBindings::default();
        let a = TensorExpr::variable("a", vec![DimExpr::named("m"), DimExpr::named("n")]);
        assert!(matches!(
            env.bind(&a, vec![]),
            Err(TensorError::UnboundDimension(_))
        ));
        let [two, three] = [2, 3].map(|n| NonZeroUsize::new(n).unwrap());
        env.set_size("m", two);
        env.set_size("n", three);
        assert!(matches!(
            env.evaluate(&a),
            Err(TensorError::UnboundVariable(_))
        ));
        assert!(matches!(env.bind(&a, vec![]), Err(TensorError::Shape)));
        assert!(matches!(
            env.bind_matrix(&a, &SymbolicExprMatrix::zeros(3, 2)?),
            Err(TensorError::Shape)
        ));
        env.bind(&a, vec![Expr::integer(1); 6])?;
        env.set_size("m", three);
        env.set_size("n", two);
        assert!(matches!(env.evaluate(&a), Err(TensorError::Shape)));
        assert!(matches!(
            env.bind(&a.transpose()?, vec![]),
            Err(TensorError::InvalidVariable)
        ));
        assert!(matches!(
            TensorExpr::from_matrix(&SymbolicExprMatrix::zeros(0, 2)?),
            Err(TensorError::Shape)
        ));
        Ok(())
    }

    #[test]
    fn reports_allocation_power_domain_and_cancellation_errors() -> Result<()> {
        let env = TensorBindings::default();
        for axes in [vec![dim(usize::MAX)], vec![dim(usize::MAX), dim(2)]] {
            assert!(matches!(
                env.evaluate(&TensorExpr::ones(axes)),
                Err(TensorError::DimensionOverflow)
            ));
        }
        let x = TensorExpr::scalar(Expr::integer(-1));
        let invalid = BigRational::new_raw(1.into(), 0.into());
        assert!(matches!(
            env.evaluate(&x.map(Unary::Pow(invalid))),
            Err(TensorError::Scalar(_))
        ));
        assert!(env.evaluate(&x.map(Unary::Log)).is_err());
        assert!(matches!(env.matrix(&x), Err(TensorError::Shape)));
        let cancelled = with_timeout(std::time::Duration::ZERO, || env.evaluate(&x));
        assert!(matches!(cancelled, Err(TensorError::Cancelled(_))));
        Ok(())
    }
}
