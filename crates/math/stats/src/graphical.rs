//! Exact variable elimination on finite, discrete factor graphs.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use symrs::math::{PredicateDecision, exact_equal};
use symrs_core::{DomainCondition, Expr};
use thiserror::Error;

use crate::expressions::nonnegative;

/// A graph-local identifier. IDs need not be consecutive.
pub type VariableId = usize;

/// A dense table of nonnegative weights over an ordered scope.
///
/// Each scope pair is `(variable ID, cardinality)` with states numbered from zero.
/// Entries are in row-major order: the last variable varies fastest. A scalar
/// factor has empty scope and exactly one entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Factor {
    axes: Vec<Axis>,
    values: Vec<Expr>,
}

/// A product of factors. The weights need not be normalized.
///
/// The graph variables are exactly the union of the factor scopes. Represent an
/// otherwise unconstrained variable with a unary factor of ones.
#[derive(Clone, Debug)]
pub struct FactorGraph {
    factors: Vec<Factor>,
    cardinalities: BTreeMap<VariableId, usize>,
    conditions: Vec<DomainCondition>,
}

/// An invalid dense table or inference request.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum FactorError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("variable {0} appears more than once in a factor scope")]
    DuplicateScopeVariable(VariableId),
    #[error("variable {0} has zero cardinality")]
    ZeroCardinality(VariableId),
    #[error("variable {variable} has conflicting cardinalities {expected} and {actual}")]
    CardinalityMismatch {
        variable: VariableId,
        expected: usize,
        actual: usize,
    },
    #[error("dense factor requires {expected} entries, got {actual}")]
    TableLength { expected: usize, actual: usize },
    #[error("dense factor table size exceeds the representable capacity")]
    TableSizeOverflow,
    #[error("could not allocate a dense factor with {0} entries")]
    TableAllocation(usize),
    #[error("entry {0} is not a nonnegative real weight")]
    InvalidWeight(usize),
    #[error("unknown variable {0}")]
    UnknownVariable(VariableId),
    #[error("query lists variable {0} more than once")]
    DuplicateQueryVariable(VariableId),
    #[error("evidence assigns variable {0} more than once")]
    DuplicateEvidenceVariable(VariableId),
    #[error("evidence state {state} for variable {variable} is outside 0..{cardinality}")]
    EvidenceState {
        variable: VariableId,
        state: usize,
        cardinality: usize,
    },
    #[error("query variable {0} is also observed")]
    ObservedQueryVariable(VariableId),
    #[error("variable {0} in the order is unknown, queried, observed, or repeated")]
    UnexpectedOrderVariable(VariableId),
    #[error("the elimination order omits hidden variable {0}")]
    MissingOrderVariable(VariableId),
    #[error("the evidence partition is zero; no posterior is defined")]
    ImpossibleEvidence,
}

impl Factor {
    /// Constructs a factor with the given scope and row-major weights.
    ///
    /// Unresolved weights retain a domain condition requiring them to be
    /// defined, real, and nonnegative. Weights greater than one are allowed.
    ///
    /// # Errors
    /// Rejects repeated variables, zero cardinalities, unrepresentable or wrong
    /// table lengths, and negative rational or exactly nonreal Gaussian weights.
    pub fn new(
        scope: Vec<(VariableId, usize)>,
        mut values: Vec<Expr>,
    ) -> Result<Self, FactorError> {
        let mut variables = BTreeSet::new();
        for &(variable, cardinality) in &scope {
            if cardinality == 0 {
                return Err(FactorError::ZeroCardinality(variable));
            }
            if !variables.insert(variable) {
                return Err(FactorError::DuplicateScopeVariable(variable));
            }
        }
        let size = table_size(&scope)?;
        if size != values.len() {
            return Err(FactorError::TableLength {
                expected: size,
                actual: values.len(),
            });
        }
        for (index, value) in values.iter_mut().enumerate() {
            symrs_core::check_cancelled()?;
            *value = nonnegative(value.clone(), "factor weight")
                .map_err(|_| FactorError::InvalidWeight(index))?;
        }
        Ok(Self {
            axes: layout(scope, size),
            values,
        })
    }

    /// Iterates over `(variable ID, cardinality)` in table axis order.
    pub fn scope(&self) -> impl ExactSizeIterator<Item = (VariableId, usize)> + '_ {
        self.axes
            .iter()
            .map(|axis| (axis.variable, axis.cardinality))
    }

    /// Returns the weights in row-major order.
    pub fn values(&self) -> &[Expr] {
        &self.values
    }

    fn restrict(
        &self,
        evidence: &BTreeMap<VariableId, usize>,
    ) -> Result<Cow<'_, Self>, FactorError> {
        let mut retained = Vec::new();
        let mut size = self.values.len();
        let mut fixed = 0;
        for axis in &self.axes {
            if let Some(state) = evidence.get(&axis.variable) {
                size /= axis.cardinality;
                fixed += state * axis.stride;
            } else {
                retained.push((axis.variable, axis.cardinality));
            }
        }
        if retained.len() == self.axes.len() {
            return Ok(Cow::Borrowed(self));
        }
        let axes = layout(retained, size);
        let projection = self.project_strides(&axes);
        let values = (0..size)
            .map(|index| {
                symrs_core::check_cancelled()?;
                Ok(self.values[fixed + offset(index, &axes, &projection)].clone())
            })
            .collect::<Result<_, FactorError>>()?;
        Ok(Cow::Owned(Self { axes, values }))
    }

    // Project each output assignment once, then walk only the summed axis.
    // The full joint table (output size × hidden cardinality) is never built.
    fn contract(
        factors: &[Cow<'_, Self>],
        scope: Vec<(VariableId, usize)>,
        summed: Option<(VariableId, usize)>,
    ) -> Result<Self, FactorError> {
        struct Input<'a> {
            values: &'a [Expr],
            projection: Vec<usize>,
            stride: usize,
            base: usize,
        }
        let size = table_size(&scope)?;
        let axes = layout(scope, size);
        let states = summed.map_or(1, |(_, cardinality)| cardinality);
        let mut inputs: Vec<_> = factors
            .iter()
            .map(|factor| Input {
                values: &factor.values,
                projection: factor.project_strides(&axes),
                stride: summed.map_or(0, |(variable, _)| factor.stride(variable)),
                base: 0,
            })
            .collect();
        let mut values = Vec::new();
        values
            .try_reserve_exact(size)
            .map_err(|_| FactorError::TableAllocation(size))?;
        for index in 0..size {
            for input in &mut inputs {
                input.base = offset(index, &axes, &input.projection);
            }
            let value = (0..states)
                .map(|state| {
                    symrs_core::check_cancelled()?;
                    Ok(inputs
                        .iter()
                        .map(|input| &input.values[input.base + state * input.stride])
                        .product::<Expr>())
                })
                .sum::<Result<Expr, FactorError>>()?;
            values.push(value);
        }
        Ok(Self { axes, values })
    }

    fn normalized(mut self, conditions: &[DomainCondition]) -> Result<(Self, Expr), FactorError> {
        let partition = self.values.iter().sum::<Expr>();
        if exact_equal(&partition, &Expr::integer(0)) == PredicateDecision::True {
            return Err(FactorError::ImpossibleEvidence);
        }
        let partition = partition.with_conditions(conditions.iter().cloned());
        // Keep the nonzero guard on the denominator value, not a second
        // copy of its domain; carry the complete domain separately.
        let inverse = Expr::pow(partition.without_conditions(), -1)
            .expect("zero partition was rejected")
            .with_conditions(partition.domain_conditions().iter().cloned());
        for value in &mut self.values {
            symrs_core::check_cancelled()?;
            *value *= &inverse;
        }
        Ok((self, partition))
    }

    fn project_strides(&self, axes: &[Axis]) -> Vec<usize> {
        axes.iter().map(|axis| self.stride(axis.variable)).collect()
    }

    fn stride(&self, variable: VariableId) -> usize {
        self.axes
            .iter()
            .find(|axis| axis.variable == variable)
            .map_or(0, |axis| axis.stride)
    }
}

impl FactorGraph {
    /// Combines factors into a graph. No factors denotes the unit scalar graph.
    ///
    /// # Errors
    /// Returns [`FactorError::CardinalityMismatch`] when occurrences of a
    /// variable disagree on its cardinality.
    pub fn new(factors: Vec<Factor>) -> Result<Self, FactorError> {
        let mut cardinalities = BTreeMap::new();
        for (variable, actual) in factors.iter().flat_map(Factor::scope) {
            if let Some(expected) = cardinalities.insert(variable, actual)
                && expected != actual
            {
                return Err(FactorError::CardinalityMismatch {
                    variable,
                    expected,
                    actual,
                });
            }
        }
        let mut conditions: Vec<_> = factors
            .iter()
            .flat_map(Factor::values)
            .flat_map(Expr::domain_conditions)
            .cloned()
            .collect();
        conditions.sort_unstable();
        conditions.dedup();
        Ok(Self {
            factors,
            cardinalities,
            conditions,
        })
    }

    /// Factors in construction order.
    pub fn factors(&self) -> &[Factor] {
        &self.factors
    }

    /// Returns `(posterior, Z)` by restricting evidence and eliminating hidden
    /// variables through fused sum-product contractions. `Z` is the sum of the
    /// input weights' product over all assignments consistent with evidence;
    /// it equals the evidence probability only for a normalized input graph.
    /// An empty query returns a unit scalar posterior on its defined domain.
    ///
    /// The posterior axes follow `query` exactly. Evidence pairs are `(variable
    /// ID, state)`. Query and evidence must be disjoint; `order` must list each
    /// variable outside both sets exactly once, in the intended elimination order.
    ///
    /// Both outputs carry the input domain restrictions; when `Z` can be zero,
    /// only the posterior additionally requires `Z != 0`. Dense cost grows
    /// with the product of cardinalities in each bucket and the output scope.
    ///
    /// # Errors
    /// Rejects invalid query variables, evidence assignments, elimination orders,
    /// unrepresentable or unallocatable products, and provably zero partitions
    /// ([`FactorError::ImpossibleEvidence`]).
    ///
    /// # Examples
    ///
    /// A binary signal (ID 0) has prior weights `[3, 1]`; an observed
    /// report (ID 1) has likelihood weights `[2, 1]` and `[1, 4]` in the
    /// two signal states respectively.
    ///
    /// ```
    /// use symrs_core::Expr;
    /// use symrs_stats::graphical::{Factor, FactorGraph};
    ///
    /// let prior = Factor::new(vec![(0, 2)], vec![3.into(), 1.into()])?;
    /// let report = Factor::new(
    ///     vec![(0, 2), (1, 2)],
    ///     vec![2.into(), 1.into(), 1.into(), 4.into()],
    /// )?;
    /// let graph = FactorGraph::new(vec![prior, report])?;
    /// let (posterior, z) = graph.eliminate(&[0], &[(1, 1)], &[])?;
    /// assert_eq!(z, Expr::integer(7));
    /// assert_eq!(posterior.values(), &[Expr::rational(3, 7)?, Expr::rational(4, 7)?]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn eliminate(
        &self,
        query: &[VariableId],
        evidence: &[(VariableId, usize)],
        order: &[VariableId],
    ) -> Result<(Factor, Expr), FactorError> {
        self.infer(query, evidence, Some(order))
    }

    /// Like [`Self::eliminate`], choosing a deterministic min-fill order
    /// after removing observed axes. The order is heuristic; the result is exact.
    pub fn eliminate_min_fill(
        &self,
        query: &[VariableId],
        evidence: &[(VariableId, usize)],
    ) -> Result<(Factor, Expr), FactorError> {
        self.infer(query, evidence, None)
    }

    fn infer(
        &self,
        query: &[VariableId],
        observations: &[(VariableId, usize)],
        order: Option<&[VariableId]>,
    ) -> Result<(Factor, Expr), FactorError> {
        let mut remaining: BTreeSet<_> = self.cardinalities.keys().copied().collect();
        let mut query_scope = Vec::with_capacity(query.len());
        for &variable in query {
            let cardinality = self.cardinality(variable)?;
            if !remaining.remove(&variable) {
                return Err(FactorError::DuplicateQueryVariable(variable));
            }
            query_scope.push((variable, cardinality));
        }
        let mut evidence = BTreeMap::new();
        for &(variable, state) in observations {
            let cardinality = self.cardinality(variable)?;
            if state >= cardinality {
                return Err(FactorError::EvidenceState {
                    variable,
                    state,
                    cardinality,
                });
            }
            if evidence.insert(variable, state).is_some() {
                return Err(FactorError::DuplicateEvidenceVariable(variable));
            }
            if !remaining.remove(&variable) {
                return Err(FactorError::ObservedQueryVariable(variable));
            }
        }
        let order = if let Some(order) = order {
            for &variable in order {
                if !remaining.remove(&variable) {
                    return Err(FactorError::UnexpectedOrderVariable(variable));
                }
            }
            if let Some(variable) = remaining.first() {
                return Err(FactorError::MissingOrderVariable(*variable));
            }
            Cow::Borrowed(order)
        } else {
            Cow::Owned(MinFill::order(&self.factors, remaining, &evidence)?)
        };
        let plan = EliminationPlan {
            query_scope,
            evidence,
            ranks: order.iter().enumerate().map(|(i, &v)| (v, i)).collect(),
        };
        self.eliminate_hidden(plan, &order)?
            .normalized(&self.conditions)
    }

    fn cardinality(&self, variable: VariableId) -> Result<usize, FactorError> {
        self.cardinalities
            .get(&variable)
            .copied()
            .ok_or(FactorError::UnknownVariable(variable))
    }

    fn eliminate_hidden(
        &self,
        plan: EliminationPlan,
        order: &[VariableId],
    ) -> Result<Factor, FactorError> {
        let mut buckets = vec![Vec::new(); order.len() + 1];
        for factor in &self.factors {
            let selected = factor.restrict(&plan.evidence)?;
            buckets[plan.bucket(&selected)].push(selected);
        }
        for (rank, &variable) in order.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let bucket = std::mem::take(&mut buckets[rank]);
            let mut scope: BTreeMap<_, _> =
                bucket.iter().flat_map(|factor| factor.scope()).collect();
            let summed = scope
                .remove_entry(&variable)
                .expect("bucket contains its hidden variable");
            let reduced = Factor::contract(&bucket, scope.into_iter().collect(), Some(summed))?;
            buckets[plan.bucket(&reduced)].push(Cow::Owned(reduced));
        }
        Factor::contract(&buckets[order.len()], plan.query_scope, None)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Axis {
    variable: VariableId,
    cardinality: usize,
    stride: usize,
}

struct EliminationPlan {
    query_scope: Vec<(VariableId, usize)>,
    evidence: BTreeMap<VariableId, usize>,
    ranks: BTreeMap<VariableId, usize>,
}

impl EliminationPlan {
    fn bucket(&self, factor: &Factor) -> usize {
        factor
            .scope()
            .filter_map(|(variable, _)| self.ranks.get(&variable).copied())
            .min()
            .unwrap_or(self.ranks.len())
    }
}

// The fill score is the number of missing edges among a hidden variable’s
// neighbors. Update scores as edges change, not by rescanning every candidate.
struct MinFill {
    neighbors: BTreeMap<VariableId, BTreeSet<VariableId>>,
    scores: BTreeMap<VariableId, u128>,
    candidates: BTreeSet<(u128, VariableId)>,
}

impl MinFill {
    fn order(
        factors: &[Factor],
        hidden: BTreeSet<VariableId>,
        evidence: &BTreeMap<VariableId, usize>,
    ) -> Result<Vec<VariableId>, FactorError> {
        let mut order = Vec::with_capacity(hidden.len());
        let mut graph = Self {
            neighbors: BTreeMap::new(),
            scores: hidden.iter().map(|&v| (v, 0)).collect(),
            candidates: hidden.into_iter().map(|v| (0, v)).collect(),
        };
        for factor in factors {
            symrs_core::check_cancelled()?;
            let mut scope = BTreeSet::new();
            for (v, _) in factor.scope() {
                if !evidence.contains_key(&v) {
                    graph.neighbors.entry(v).or_default();
                    scope.insert(v);
                }
            }
            graph.connect_clique(&scope)?;
        }
        while let Some((_, v)) = graph.candidates.pop_first() {
            symrs_core::check_cancelled()?;
            order.push(v);
            graph.scores.remove(&v);
            let scope = graph
                .neighbors
                .remove(&v)
                .expect("hidden variable occurs in the graph");
            for &u in &scope {
                let neighbors = graph.neighbors.get_mut(&u).expect("active neighbor");
                neighbors.remove(&v);
                let removed = neighbors.len() - neighbors.intersection(&scope).count();
                graph.adjust(u, |score| score - removed as u128);
            }
            graph.connect_clique(&scope)?;
        }
        Ok(order)
    }

    fn connect_clique(&mut self, scope: &BTreeSet<VariableId>) -> Result<(), FactorError> {
        for &a in scope {
            symrs_core::check_cancelled()?;
            for &b in scope.range(..a) {
                if self.neighbors[&a].contains(&b) {
                    continue;
                }
                // Edge a-b fills one hole at each common neighbor. At either
                // endpoint it creates one hole per non-shared old neighbor.
                let common: Vec<_> = self.neighbors[&a]
                    .intersection(&self.neighbors[&b])
                    .copied()
                    .collect();
                for &v in &common {
                    self.adjust(v, |score| score - 1);
                }
                for (u, v) in [(a, b), (b, a)] {
                    let neighbors = self.neighbors.get_mut(&u).expect("active endpoint");
                    let added = neighbors.len() - common.len();
                    neighbors.insert(v);
                    self.adjust(u, |score| score + added as u128);
                }
            }
        }
        Ok(())
    }

    fn adjust(&mut self, variable: VariableId, update: impl FnOnce(u128) -> u128) {
        if let Some(score) = self.scores.get_mut(&variable) {
            self.candidates.remove(&(*score, variable));
            *score = update(*score);
            self.candidates.insert((*score, variable));
        }
    }
}

fn table_size(scope: &[(VariableId, usize)]) -> Result<usize, FactorError> {
    scope
        .iter()
        .try_fold(1usize, |size, &(_, cardinality)| {
            size.checked_mul(cardinality)
        })
        .filter(|&size| size <= isize::MAX as usize / size_of::<Expr>())
        .ok_or(FactorError::TableSizeOverflow)
}

fn layout(scope: impl IntoIterator<Item = (VariableId, usize)>, size: usize) -> Vec<Axis> {
    scope
        .into_iter()
        .scan(size, |stride, (variable, cardinality)| {
            *stride /= cardinality;
            Some(Axis {
                variable,
                cardinality,
                stride: *stride,
            })
        })
        .collect()
}

fn offset(index: usize, axes: &[Axis], projected_strides: &[usize]) -> usize {
    axes.iter()
        .zip(projected_strides)
        .map(|(axis, stride)| ((index / axis.stride) % axis.cardinality) * stride)
        .sum()
}

#[cfg(test)]
mod tests {
    use symrs::math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE;
    use symrs_core::{ExactConstant, Expr};

    use super::{DomainCondition, Factor, FactorError, FactorGraph, VariableId};

    #[test]
    fn wet_grass_posterior_agrees_across_orders() {
        const C: VariableId = 12;
        const S: VariableId = 6;
        const R: VariableId = 30;
        const W: VariableId = 1;
        let graph = FactorGraph::new(vec![
            table(&[(C, 2)], &[1, 1], 2),
            table(&[(C, 2), (S, 2)], &[5, 5, 9, 1], 10),
            table(&[(C, 2), (R, 2)], &[4, 1, 1, 4], 5),
            table(
                &[(S, 2), (R, 2), (W, 2)],
                &[100, 0, 10, 90, 10, 90, 1, 99],
                100,
            ),
        ])
        .unwrap();

        for order in [[C, S], [S, C]] {
            let (rain, partition) = graph.eliminate(&[R], &[(W, 1)], &order).unwrap();
            assert_eq!(rain, table(&[(R, 2)], &[210, 509], 719));
            assert_eq!(partition, q(6471, 10000));
        }
        let (posterior, partition) = graph.eliminate(&[], &[(W, 1)], &[R, S, C]).unwrap();
        assert_eq!(posterior, table(&[], &[1], 1));
        assert_eq!(partition, q(6471, 10000));
    }

    #[test]
    fn four_node_alarm_returns_joint_in_query_order() {
        const B: VariableId = 0;
        const E: VariableId = 1;
        const A: VariableId = 2;
        const CALL: VariableId = 3;
        let graph = FactorGraph::new(vec![
            table(&[(B, 2)], &[999, 1], 1000),
            table(&[(E, 2)], &[998, 2], 1000),
            table(
                &[(B, 2), (E, 2), (A, 2)],
                &[999, 1, 710, 290, 60, 940, 50, 950],
                1000,
            ),
            table(&[(A, 2), (CALL, 2)], &[19, 1, 2, 18], 20),
        ])
        .unwrap();

        let (posterior, partition) = graph.eliminate(&[E, B], &[(CALL, 1)], &[A]).unwrap();
        assert_eq!(
            posterior,
            table(
                &[(E, 2), (B, 2)],
                &[506975517, 8473020, 5924070, 17150],
                521389757
            ),
        );
        assert_eq!(partition, q(521389757, 10000000000));
    }

    #[test]
    fn three_state_hmm_filters_three_observations() {
        let graph = FactorGraph::new(vec![
            table(&[(0, 3)], &[2, 3, 5], 10),
            table(&[(0, 3), (1, 3)], &[5, 3, 2, 1, 7, 2, 2, 2, 6], 10),
            table(&[(1, 3), (2, 3)], &[5, 3, 2, 1, 7, 2, 2, 2, 6], 10),
            table(&[(0, 3), (3, 2)], &[8, 2, 5, 5, 2, 8], 10),
            table(&[(1, 3), (4, 2)], &[8, 2, 5, 5, 2, 8], 10),
            table(&[(2, 3), (5, 2)], &[8, 2, 5, 5, 2, 8], 10),
        ])
        .unwrap();

        let (posterior, partition) = graph
            .eliminate(&[2], &[(3, 1), (4, 0), (5, 1)], &[0, 1])
            .unwrap();
        assert_eq!(posterior, table(&[(2, 3)], &[13394, 53835, 57168], 124397));
        assert_eq!(partition, q(124397, 1000000));
    }

    #[test]
    fn symbolic_normalization_requires_nonzero_partition() {
        let (p, r) = (Expr::symbol("p"), Expr::symbol("r"));
        let graph = FactorGraph::new(vec![
            Factor::new(vec![(0, 2)], vec![p.clone(), r.clone()]).unwrap(),
        ])
        .unwrap();

        let (posterior, partition) = graph.eliminate(&[0], &[], &[]).unwrap();
        let z = Expr::add([p.clone(), r.clone()]);
        let inverse = Expr::pow(z.clone(), -1).unwrap();
        assert_eq!(
            partition,
            z.with_conditions([nonnegative(&p), nonnegative(&r)])
        );
        for (weight, value) in [p, r].into_iter().zip(posterior.values()) {
            assert_eq!(
                value.without_conditions(),
                Expr::mul([weight, inverse.clone()]).without_conditions()
            );
            assert!(
                value
                    .domain_conditions()
                    .contains(&DomainCondition::NonZero(z.clone()))
            );
            assert!(
                partition
                    .domain_conditions()
                    .iter()
                    .all(|guard| value.domain_conditions().contains(guard))
            );
        }
    }

    #[test]
    fn scalar_posterior_preserves_model_domain_even_for_unselected_rows() {
        let (p, r) = (Expr::symbol("p"), Expr::symbol("r"));
        let source_guard = DomainCondition::NonZero(r);
        let graph = FactorGraph::new(vec![
            Factor::new(
                vec![(7, 2)],
                vec![
                    Expr::integer(1).with_domain_condition(source_guard.clone()),
                    p.clone(),
                ],
            )
            .unwrap(),
        ])
        .unwrap();

        let (posterior, partition) = graph.eliminate(&[], &[(7, 1)], &[]).unwrap();
        assert_eq!(
            partition,
            p.with_conditions([source_guard.clone(), nonnegative(&p)])
        );
        assert_eq!(posterior.scope().len(), 0);
        assert_eq!(
            posterior.values(),
            &[Expr::integer(1).with_conditions([
                source_guard,
                nonnegative(&p),
                DomainCondition::NonZero(p.clone())
            ])],
        );
    }

    #[test]
    fn impossible_evidence_and_unit_graph_are_distinct() {
        let graph = FactorGraph::new(vec![table(&[(2, 2), (9, 2)], &[1, 0, 3, 0], 1)]).unwrap();
        assert_eq!(
            graph.eliminate(&[2], &[(9, 1)], &[]),
            Err(FactorError::ImpossibleEvidence)
        );
        assert_eq!(
            graph.eliminate(&[], &[(9, 1)], &[2]),
            Err(FactorError::ImpossibleEvidence)
        );
        assert_eq!(
            FactorGraph::new(vec![])
                .unwrap()
                .eliminate(&[], &[], &[])
                .unwrap(),
            (table(&[], &[1], 1), Expr::integer(1)),
        );
    }

    #[test]
    fn symbolic_zero_partition_is_rejected_when_provable() {
        let x = Expr::symbol("x");
        let twice_x = Expr::mul([Expr::integer(2), x.clone()]);
        let expanded = Expr::add([Expr::mul([x.clone(), x.clone()]), twice_x, Expr::integer(1)]);
        let square = Expr::pow(Expr::add([x, Expr::integer(1)]), 2).unwrap();
        let zero = Expr::add([square, Expr::mul([Expr::integer(-1), expanded])]);
        assert!(!zero.is_zero());
        let graph = FactorGraph::new(vec![Factor::new(vec![], vec![zero]).unwrap()]).unwrap();
        assert_eq!(
            graph.eliminate(&[], &[], &[]),
            Err(FactorError::ImpossibleEvidence)
        );
    }

    #[test]
    fn factor_validates_dense_layout_and_exact_weight_domain() {
        assert_eq!(
            Factor::new(vec![(0, 2), (0, 2)], vec![]),
            Err(FactorError::DuplicateScopeVariable(0))
        );
        assert_eq!(
            Factor::new(vec![(0, 0)], vec![]),
            Err(FactorError::ZeroCardinality(0))
        );
        assert_eq!(
            Factor::new(vec![(0, 2), (1, 3)], vec![]),
            Err(FactorError::TableLength {
                expected: 6,
                actual: 0
            })
        );
        assert_eq!(
            Factor::new(vec![], vec![]),
            Err(FactorError::TableLength {
                expected: 1,
                actual: 0
            })
        );
        assert_eq!(
            Factor::new(vec![(0, usize::MAX), (1, 2)], vec![]),
            Err(FactorError::TableSizeOverflow)
        );
        assert_eq!(
            Factor::new(vec![], vec![q(-1, 3)]),
            Err(FactorError::InvalidWeight(0))
        );
        assert_eq!(
            Factor::new(
                vec![],
                vec![Expr::exact_constant(ExactConstant::ImaginaryUnit)]
            ),
            Err(FactorError::InvalidWeight(0))
        );
        assert_eq!(
            FactorGraph::new(vec![
                table(&[(0, 2)], &[1; 2], 1),
                table(&[(0, 3)], &[1; 3], 1)
            ])
            .unwrap_err(),
            FactorError::CardinalityMismatch {
                variable: 0,
                expected: 2,
                actual: 3
            },
        );
    }

    #[test]
    fn inference_validates_query_evidence_and_complete_order() {
        let graph = FactorGraph::new(vec![table(&[(0, 2), (1, 3), (2, 1)], &[1; 6], 1)]).unwrap();
        assert_eq!(
            graph.eliminate(&[9], &[], &[]),
            Err(FactorError::UnknownVariable(9))
        );
        assert_eq!(
            graph.eliminate(&[0, 0], &[], &[]),
            Err(FactorError::DuplicateQueryVariable(0))
        );
        assert_eq!(
            graph.eliminate(&[], &[(9, 0)], &[]),
            Err(FactorError::UnknownVariable(9))
        );
        assert_eq!(
            graph.eliminate(&[0], &[(0, 0)], &[]),
            Err(FactorError::ObservedQueryVariable(0))
        );
        assert_eq!(
            graph.eliminate(&[], &[(1, 0), (1, 0)], &[]),
            Err(FactorError::DuplicateEvidenceVariable(1))
        );
        assert_eq!(
            graph.eliminate(&[], &[(1, 3)], &[]),
            Err(FactorError::EvidenceState {
                variable: 1,
                state: 3,
                cardinality: 3
            })
        );
        for order in [[9, 2], [0, 2], [1, 2], [2, 2]] {
            assert_eq!(
                graph.eliminate(&[0], &[(1, 0)], &order),
                Err(FactorError::UnexpectedOrderVariable(if order[0] == 2 {
                    order[1]
                } else {
                    order[0]
                }))
            );
        }
        assert_eq!(
            graph.eliminate(&[0], &[(1, 0)], &[]),
            Err(FactorError::MissingOrderVariable(2))
        );
        let (posterior, partition) = graph.eliminate(&[0], &[(1, 2)], &[2]).unwrap();
        assert_eq!(posterior, table(&[(0, 2)], &[1, 1], 2));
        assert_eq!(partition, Expr::integer(2));
    }

    #[test]
    fn disconnected_factors_can_overflow_the_final_dense_product() {
        let variables: Vec<_> = (0..usize::BITS as usize).collect();
        let factors = variables
            .iter()
            .map(|&id| table(&[(id, 2)], &[1; 2], 1))
            .collect();
        let graph = FactorGraph::new(factors).unwrap();
        assert_eq!(
            graph.eliminate(&variables, &[], &[]),
            Err(FactorError::TableSizeOverflow)
        );
    }

    #[test]
    fn explicit_contraction_sums_a_shared_axis_with_different_strides() {
        for n in [12usize, 24, 48] {
            let weights = |extra: usize| {
                (0..n * n)
                    .map(|k| Expr::integer(if k / n == k % n { 1 + extra } else { 1 }))
                    .collect()
            };
            let graph = FactorGraph::new(vec![
                Factor::new(vec![(0, n), (9, n)], weights(1)).unwrap(),
                Factor::new(vec![(9, n), (1, n)], weights(2)).unwrap(),
            ])
            .unwrap();
            let (posterior, z) = graph.eliminate(&[1, 0], &[], &[9]).unwrap();
            let total = n * (n + 1) * (n + 2);
            assert_eq!(z, Expr::integer(total));
            assert_eq!(posterior.scope().collect::<Vec<_>>(), [(1, n), (0, n)]);
            for (k, value) in posterior.values().iter().enumerate() {
                let weight = n + 3 + 2 * usize::from(k / n == k % n);
                assert_eq!(*value, Expr::rational(weight, total).unwrap());
            }
        }
    }

    #[test]
    fn min_fill_avoids_exponential_hub_buckets_after_evidence() {
        for leaves in [96usize, 192, 384] {
            let mut factors = vec![table(&[(0, 2)], &[1, 3], 4)];
            factors.extend((1..=leaves).map(|leaf| table(&[(0, 2), (leaf, 2)], &[3, 1, 1, 3], 4)));
            let graph = FactorGraph::new(factors).unwrap();
            let hub_first: Vec<_> = std::iter::once(0).chain(2..leaves).collect();
            assert_eq!(
                graph.eliminate(&[leaves], &[(1, 1)], &hub_first),
                Err(FactorError::TableSizeOverflow)
            );
            let (posterior, z) = graph.eliminate_min_fill(&[leaves], &[(1, 1)]).unwrap();
            assert_eq!(posterior, table(&[(leaves, 2)], &[3, 7], 10));
            assert_eq!(z, q(5, 8));
        }
    }

    #[test]
    fn min_fill_tracks_new_edges_around_cycles() {
        for n in [24usize, 48, 96] {
            let factors = (0..n)
                .map(|i| table(&[(i, 2), ((i + 1) % n, 2)], &[3, 1, 1, 3], 4))
                .collect();
            let graph = FactorGraph::new(factors).unwrap();
            let (posterior, z) = graph.eliminate_min_fill(&[0], &[]).unwrap();
            assert_eq!(posterior, table(&[(0, 2)], &[1, 1], 2));
            assert_eq!(z, Expr::integer(1) + Expr::pow(q(1, 2), n).unwrap());
        }
    }

    fn table(scope: &[(VariableId, usize)], numerators: &[i64], denominator: i64) -> Factor {
        Factor::new(
            scope.to_vec(),
            numerators.iter().map(|&n| q(n, denominator)).collect(),
        )
        .unwrap()
    }

    fn q(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }

    fn nonnegative(value: &Expr) -> DomainCondition {
        DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [value.clone()])
    }
}
