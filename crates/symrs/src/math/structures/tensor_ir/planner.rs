//! Binary schedules for dense Einstein products with shared or repeated labels.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;
use std::sync::Arc;

use num_bigint::BigUint;
use symrs_core::{BudgetExceeded, WorkGuard, check_cancelled};
use thiserror::Error;

use super::{DimExpr, Op, TensorError, TensorExpr};

/// A binary schedule. A node retains its exposed axes and sums over its reduced axes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ContractionTree {
    /// The empty product, which evaluates to one.
    Unit,
    /// Read one factor in the input term, possibly reducing leaf-local axes.
    Factor {
        factor: usize,
        kept: Vec<usize>,
        reduced: Vec<usize>,
    },
    /// Evaluate left, then right, and multiply and reduce the two child results.
    Contract {
        left: Arc<Self>,
        right: Arc<Self>,
        kept: Vec<usize>,
        reduced: Vec<usize>,
    },
}

/// A reduction into a fresh buffer, excluding any subsequent output update.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContractionPlan {
    /// Evaluation order, with factor numbers in input order.
    pub tree: Arc<ContractionTree>,
    /// One multiply per binary loop point and one add per reduction point.
    /// `None` represents zero work (an empty product or a direct read).
    pub flops: Option<DimExpr>,
    /// Peak live elements, the pointwise maximum of these polynomials (empty = zero).
    /// Includes the result temporary, but not input storage.
    pub peak_scratch: Vec<DimExpr>,
}

/// Symbolic cost of a schedule of dense primal contractions, independent of AD.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PrimalCost {
    /// One multiply per binary loop point and one add per reduction point
    /// (accumulating into zero). `None` means no arithmetic.
    pub flops: Option<DimExpr>,
    /// Peak simultaneously live contraction elements, including result buffers.
    /// Take the maximum after binding sizes; an empty list means zero.
    pub peak_scratch: Vec<DimExpr>,
}

impl PrimalCost {
    /// Bind the sizes and return `(FLOPs, peak scratch elements)`.
    ///
    /// # Errors
    /// Reports unbound dimensions, machine-size overflow or cancellation.
    pub fn realize(&self, sizes: &BTreeMap<String, NonZeroUsize>) -> super::Result<(usize, usize)> {
        let flops = self.flops.as_ref().map_or(Ok(0), |p| p.realize(sizes))?;
        let mut peak = 0;
        for p in &self.peak_scratch {
            peak = peak.max(p.realize(sizes)?);
        }
        Ok((flops, peak))
    }
}

/// A product with label extents and the number of incident factors per label.
#[derive(Clone, Debug)]
pub struct ContractionPlanner {
    dimensions: Vec<DimExpr>,
    output_rank: usize,
    factors: Vec<Vec<usize>>,
    incidence: Vec<usize>,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PlanningError {
    #[error("subset table cannot represent or allocate {factors} factors")]
    SubsetOverflow { factors: usize },
    #[error(transparent)]
    Budget(#[from] BudgetExceeded),
}

impl TensorExpr {
    /// Cost the primal Einstein products in dependency order, evaluating each
    /// shared node once. Each product uses [`ContractionPlanner::greedy`];
    /// the counts are exact for that schedule, not a global optimum or a
    /// measurement of the scalar evaluator. Use [`Self::contraction_planner`]
    /// to explore other schedules of a single product.
    ///
    /// Inputs and non-contraction operations are excluded. Reshapes, axis
    /// permutations and diagonal reads are views that keep their source live.
    /// Unlike [`super::ContractionCost`], this needs no differentiation variable.
    ///
    /// # Errors
    /// Returns an error on cancellation.
    pub fn primal_cost(&self) -> super::Result<PrimalCost> {
        let order = self.topology()?;
        let last_use = Self::contraction_lifetimes(&order)?;
        let mut cost = PrimalCost::default();
        let mut live = BTreeMap::<usize, DimExpr>::new();
        for (step, node) in order.iter().enumerate() {
            let Some(planner) = node.contraction_planner() else {
                continue;
            };
            let plan = planner.greedy()?;
            let Some(work) = plan.flops else {
                continue;
            };
            cost.flops = Some(add_optional(work, &cost.flops));
            while live.first_key_value().is_some_and(|(&end, _)| end < step) {
                live.pop_first();
            }
            let held = live.values().cloned().reduce(|a, b| a.plus(&b));
            for peak in plan.peak_scratch {
                insert_peak(&mut cost.peak_scratch, add_optional(peak, &held));
            }
            if let Some(&end) = last_use.get(node) {
                let size = super::kernel::volume(node.axes());
                live.entry(end)
                    .and_modify(|v| *v = v.plus(&size))
                    .or_insert(size);
            }
        }
        Ok(cost)
    }

    /// Plan the canonical factors of a top-level Einstein product, in [`Op::Contract`] order.
    /// Returns `None` for other operations (including products simplified to one read).
    pub fn contraction_planner(&self) -> Option<ContractionPlanner> {
        let Op::Contract(factors) = self.op() else {
            return None;
        };
        let mut dimensions = self.axes().to_vec();
        let labels = factors
            .iter()
            .map(|(factor, indices)| {
                indices
                    .iter()
                    .zip(factor.axes())
                    .map(|(id, size)| {
                        if id.0 >= dimensions.len() {
                            dimensions.resize(id.0 + 1, DimExpr::one());
                        }
                        dimensions[id.0] = size.clone();
                        id.0
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        Some(
            ContractionPlanner::new(dimensions, self.rank(), labels)
                .expect("bound Einstein labels"),
        )
    }

    // A read-only view extends the lifetime of the underlying storage, even
    // when the same buffer is also consumed directly by another branch.
    fn contraction_lifetimes(order: &[Self]) -> super::Result<HashMap<&Self, usize>> {
        let mut last_use = HashMap::new();
        for (step, node) in order.iter().enumerate().rev() {
            check_cancelled()?;
            let view = match node.op() {
                Op::Reshape(_) => true,
                Op::Contract(factors) => {
                    matches!(factors.as_slice(), [(_, ids)] if ids.iter().all(|id| id.0 < node.rank()))
                }
                _ => false,
            };
            let end = if view {
                last_use.get(node).copied().unwrap_or(step)
            } else {
                step
            };
            for input in node.inputs() {
                let last = last_use.entry(input).or_insert(end);
                *last = (*last).max(end);
            }
        }
        Ok(last_use)
    }
}

impl ContractionPlanner {
    /// Axis numbers index `dimensions`; `0..output_rank` survive the contraction.
    /// Labels repeated in a factor select its diagonal. Unused dimensions are ignored.
    ///
    /// # Errors
    /// Returns [`TensorError::Index`] for an unbound axis or output rank.
    pub fn new(
        dimensions: Vec<DimExpr>,
        output_rank: usize,
        mut factors: Vec<Vec<usize>>,
    ) -> Result<Self, TensorError> {
        if output_rank > dimensions.len() {
            return Err(TensorError::Index);
        }
        let mut incidence = vec![0; dimensions.len()];
        for labels in &mut factors {
            labels.sort_unstable();
            labels.dedup();
            for &axis in labels.iter() {
                *incidence.get_mut(axis).ok_or(TensorError::Index)? += 1;
            }
        }
        Ok(Self {
            dimensions,
            output_rank,
            factors,
            incidence,
        })
    }

    /// Exact subset DP. Dominance is coefficientwise for work and for each
    /// potential peak. This conservative comparison preserves every concrete
    /// optimum, even for sums and products of independent symbolic dimensions.
    /// Charges one unit per ordered child-plan pair, never silently going greedy.
    ///
    /// # Errors
    /// Reports cancellation, budget exhaustion or an unaddressable subset table.
    pub fn pareto(&self, budget: &mut WorkGuard) -> Result<Vec<ContractionPlan>, PlanningError> {
        budget.charge(0)?;
        let factors = self.factors.len();
        let overflow = PlanningError::SubsetOverflow { factors };
        if factors >= usize::BITS as usize {
            return Err(overflow);
        }
        let count = 1usize << factors;
        std::alloc::Layout::array::<Group>(count).map_err(|_| overflow.clone())?;
        // Grow on demand: a caller's budget may stop well before the last subset.
        let mut table = vec![Group::unit()];
        for mask in 1..count {
            table.try_reserve(1).map_err(|_| overflow.clone())?;
            if mask.is_power_of_two() {
                table.push(self.leaf(mask.trailing_zeros() as usize));
                continue;
            }
            let mut frontier = Vec::new();
            let mut right = (mask - 1) & mask;
            let boundary = loop {
                let a = &table[mask ^ right];
                let b = &table[right];
                let join = self.join(a, b);
                join.enumerate(a, b, |candidate| {
                    budget.tick()?;
                    if !frontier
                        .iter()
                        .any(|p: &ContractionPlan| p.bounded_by(&candidate))
                    {
                        frontier.retain(|p| !candidate.bounded_by(p));
                        frontier.push(candidate);
                    }
                    Ok::<_, BudgetExceeded>(())
                })?;
                right = (right - 1) & mask;
                if right < (mask ^ right) {
                    break join.boundary;
                }
            };
            table.push(Group {
                boundary,
                plans: frontier,
            });
        }
        Ok(table.pop().expect("includes empty subset").plans)
    }

    /// Explicit polynomial-time alternative without a subset mask or optimality guarantee.
    /// Minimize incremental FLOPs, breaking ties by the pair's peak scratch. Named
    /// sizes are ranked as a common growing `n`, comparing high degrees first.
    pub fn greedy(&self) -> Result<ContractionPlan, symrs_core::Cancelled> {
        check_cancelled()?;
        let mut groups: Vec<_> = (0..self.factors.len()).map(|i| self.leaf(i)).collect();
        while groups.len() > 1 {
            let mut best = None;
            for (i, a) in groups.iter().enumerate() {
                for (j, b) in groups.iter().enumerate().skip(i + 1) {
                    check_cancelled()?;
                    let join = self.join(a, b);
                    let work = balanced(&join.work);
                    join.enumerate(a, b, |candidate| {
                        let score = (
                            work.clone(),
                            candidate.peak_scratch.iter().map(balanced).max(),
                        );
                        if best.as_ref().is_none_or(|(key, _, _, _)| score < *key) {
                            best = Some((
                                score,
                                i,
                                j,
                                Group {
                                    boundary: join.boundary.clone(),
                                    plans: vec![candidate],
                                },
                            ));
                        }
                        Ok::<_, symrs_core::Cancelled>(())
                    })?;
                }
            }
            let (_, i, j, group) = best.expect("two or more groups");
            groups.remove(j);
            groups[i] = group;
        }
        Ok(groups
            .pop()
            .unwrap_or_else(Group::unit)
            .plans
            .pop()
            .expect("one greedy plan"))
    }

    fn leaf(&self, factor: usize) -> Group {
        let axes = self.factors[factor].iter().map(|&axis| (axis, 1)).collect();
        let (mut boundary, reduced) = self.boundary(axes);
        let flops = if reduced.is_empty() {
            boundary.live = None;
            None
        } else {
            Some(self.volume(&self.factors[factor]))
        };
        let tree = Arc::new(ContractionTree::Factor {
            factor,
            kept: boundary.axes.keys().copied().collect(),
            reduced,
        });
        let peak_scratch = boundary.live.iter().cloned().collect();
        Group {
            boundary,
            plans: vec![ContractionPlan {
                tree,
                flops,
                peak_scratch,
            }],
        }
    }

    fn join(&self, a: &Group, b: &Group) -> Join {
        let mut axes = a.boundary.axes.clone();
        for (&axis, &count) in &b.boundary.axes {
            *axes.entry(axis).or_default() += count;
        }
        let (boundary, reduced) = self.boundary(axes);
        let live = boundary
            .live
            .as_ref()
            .expect("binary result is materialized");
        let work = if reduced.is_empty() {
            live.clone()
        } else {
            let points = live.product(&self.volume(&reduced));
            points.plus(&points)
        };
        let peak = add_optional(
            add_optional(live.clone(), &a.boundary.live),
            &b.boundary.live,
        );
        Join {
            boundary,
            reduced,
            work,
            peak,
        }
    }

    // A summed hyperedge disappears precisely when all its incident factors meet.
    fn boundary(&self, mut axes: BTreeMap<usize, usize>) -> (Boundary, Vec<usize>) {
        let mut reduced = Vec::new();
        axes.retain(|&axis, count| {
            let keep = axis < self.output_rank || *count < self.incidence[axis];
            if !keep {
                reduced.push(axis);
            }
            keep
        });
        let live = self.volume(axes.keys());
        (
            Boundary {
                axes,
                live: Some(live),
            },
            reduced,
        )
    }

    fn volume<'a>(&self, axes: impl IntoIterator<Item = &'a usize>) -> DimExpr {
        axes.into_iter().fold(DimExpr::one(), |size, &axis| {
            size.product(&self.dimensions[axis])
        })
    }
}

#[derive(Clone, Default)]
struct Boundary {
    axes: BTreeMap<usize, usize>,
    live: Option<DimExpr>,
}

struct Group {
    boundary: Boundary,
    plans: Vec<ContractionPlan>,
}

impl Group {
    fn unit() -> Self {
        Self {
            boundary: Boundary::default(),
            plans: vec![ContractionPlan {
                tree: Arc::new(ContractionTree::Unit),
                flops: None,
                peak_scratch: Vec::new(),
            }],
        }
    }
}

struct Join {
    boundary: Boundary,
    reduced: Vec<usize>,
    work: DimExpr,
    peak: DimExpr,
}

impl Join {
    fn enumerate<E>(
        &self,
        a: &Group,
        b: &Group,
        mut visit: impl FnMut(ContractionPlan) -> Result<(), E>,
    ) -> Result<(), E> {
        for first in &a.plans {
            for second in &b.plans {
                let flops =
                    add_optional(add_optional(self.work.clone(), &first.flops), &second.flops);
                for (left, right, held) in [
                    (first, second, &a.boundary.live),
                    (second, first, &b.boundary.live),
                ] {
                    let mut peak_scratch = left.peak_scratch.clone();
                    for peak in &right.peak_scratch {
                        insert_peak(&mut peak_scratch, add_optional(peak.clone(), held));
                    }
                    insert_peak(&mut peak_scratch, self.peak.clone());
                    let tree = Arc::new(ContractionTree::Contract {
                        left: left.tree.clone(),
                        right: right.tree.clone(),
                        kept: self.boundary.axes.keys().copied().collect(),
                        reduced: self.reduced.clone(),
                    });
                    visit(ContractionPlan {
                        tree,
                        flops: Some(flops.clone()),
                        peak_scratch,
                    })?;
                }
            }
        }
        Ok(())
    }
}

impl ContractionPlan {
    fn bounded_by(&self, other: &Self) -> bool {
        self.flops
            .iter()
            .all(|p| other.flops.iter().any(|q| q.dominates(p)))
            && self
                .peak_scratch
                .iter()
                .all(|p| other.peak_scratch.iter().any(|q| q.dominates(p)))
    }
}

fn add_optional(value: DimExpr, rhs: &Option<DimExpr>) -> DimExpr {
    match rhs {
        Some(other) => value.plus(other),
        None => value,
    }
}

fn insert_peak(peaks: &mut Vec<DimExpr>, point: DimExpr) {
    if !peaks.iter().any(|p| p.dominates(&point)) {
        peaks.retain(|p| !point.dominates(p));
        peaks.push(point);
    }
}

fn balanced(size: &DimExpr) -> Vec<(usize, BigUint)> {
    let mut totals = BTreeMap::<_, BigUint>::new();
    for (count, factors) in size.terms() {
        *totals.entry(factors.len()).or_default() += count;
    }
    totals.into_iter().rev().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_ir::IndexId;

    fn dim(n: usize) -> DimExpr {
        DimExpr::known(NonZeroUsize::new(n).unwrap())
    }

    fn costs(plan: &ContractionPlan) -> (usize, usize) {
        let value = |p: &DimExpr| p.realize(&BTreeMap::new()).unwrap();
        (
            plan.flops.as_ref().map_or(0, value),
            plan.peak_scratch
                .iter()
                .map(value)
                .max()
                .unwrap_or_default(),
        )
    }

    #[test]
    fn four_matrix_chain_trades_work_for_scratch_and_beats_greedy() {
        // 4x4, 4x3, 3x10, 10x5. (AB)(CD) minimizes work, A(B(CD)) scratch.
        let planner = ContractionPlanner::new(
            [4, 5, 4, 3, 10].map(dim).into(),
            2,
            vec![vec![0, 2], vec![2, 3], vec![3, 4], vec![4, 1]],
        )
        .unwrap();
        let plans = planner.pareto(&mut WorkGuard::unbounded()).unwrap();
        let mut frontier: Vec<_> = plans.iter().map(costs).collect();
        frontier.sort_unstable();
        assert_eq!(frontier, [(516, 47), (580, 40)]);
        assert_eq!(costs(&planner.greedy().unwrap()), (736, 60));
        assert!(matches!(
            planner.pareto(&mut WorkGuard::with_limit(Some(1))),
            Err(PlanningError::Budget(BudgetExceeded::Exhausted {
                limit: 1
            }))
        ));
    }

    #[test]
    fn attention_keeps_both_orders_until_dimensions_are_bound() {
        let n = DimExpr::named("tokens");
        let d = DimExpr::named("depth");
        let v = DimExpr::named("value").plus(&dim(1));
        let q = TensorExpr::variable("q", vec![n.clone(), d.clone()]);
        let k = TensorExpr::variable("k", vec![n.clone(), d]);
        let values = TensorExpr::variable("v", vec![n, v]);
        let expr = TensorExpr::einsum(
            vec![
                (q, vec![IndexId(0), IndexId(1)]),
                (k, vec![IndexId(2), IndexId(1)]),
                (values, vec![IndexId(2), IndexId(3)]),
            ],
            &[IndexId(0), IndexId(3)],
        )
        .unwrap();
        let plans = expr
            .contraction_planner()
            .unwrap()
            .pareto(&mut WorkGuard::unbounded())
            .unwrap();
        for (n, d, v) in [(128, 8, 16), (4, 64, 32)] {
            let sizes = [("tokens", n), ("depth", d), ("value", v - 1)]
                .map(|(k, s)| (k.to_string(), NonZeroUsize::new(s).unwrap()))
                .into();
            let best = plans
                .iter()
                .map(|plan| plan.flops.as_ref().unwrap().realize(&sizes).unwrap())
                .min();
            assert_eq!(best, Some((4 * n * d * v).min(2 * n * n * (d + v))));
        }
    }

    #[test]
    fn diagonals_reduce_once_and_shared_sums_wait_for_the_last_factor() {
        let planner = ContractionPlanner::new(
            vec![dim(3), dim(7)],
            0,
            vec![vec![0, 1, 1], vec![0], vec![0]],
        )
        .unwrap();
        let optimal = planner.pareto(&mut WorkGuard::unbounded()).unwrap();
        assert_eq!(optimal.len(), 1);
        let greedy = planner.greedy().unwrap();
        // Greedy multiplies the direct reads first, retaining both length-three
        // buffers until the final scalar result is allocated.
        assert_eq!(costs(&optimal[0]), (21 + 3 + 6, 6));
        assert_eq!(costs(&greedy), (21 + 3 + 6, 7));
        for plan in [&optimal[0], &greedy] {
            assert!(
                matches!(plan.tree.as_ref(), ContractionTree::Contract { reduced, kept, .. } if reduced == &[0] && kept.is_empty())
            );
        }
    }

    #[test]
    fn greedy_needs_no_subset_mask() {
        let count = usize::BITS as usize;
        let planner = ContractionPlanner::new(vec![], 0, vec![vec![]; count]).unwrap();
        assert!(matches!(
            planner.pareto(&mut WorkGuard::unbounded()),
            Err(PlanningError::SubsetOverflow { .. })
        ));
        assert_eq!(costs(&planner.greedy().unwrap()), (count - 1, 3));
    }
}
