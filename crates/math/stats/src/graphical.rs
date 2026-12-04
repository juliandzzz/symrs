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

    fn restrict(&self, evidence: &BTreeMap<VariableId, usize>) -> Cow<'_, Self> {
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
            return Cow::Borrowed(self);
        }
        let axes = layout(retained, size);
        let projection = self.project_strides(&axes);
        let values = (0..size)
            .map(|index| self.values[fixed + offset(index, &axes, &projection)].clone())
            .collect();
        Cow::Owned(Self { axes, values })
    }

    fn product(
        factors: &[Cow<'_, Self>],
        scope: impl IntoIterator<Item = (VariableId, usize)>,
    ) -> Result<Self, FactorError> {
        let scope: Vec<_> = scope.into_iter().collect();
        let size = table_size(&scope)?;
        let axes = layout(scope, size);
        let projections: Vec<_> = factors
            .iter()
            .map(|factor| factor.project_strides(&axes))
            .collect();
        let mut values = Vec::new();
        values
            .try_reserve_exact(size)
            .map_err(|_| FactorError::TableAllocation(size))?;
        for index in 0..size {
            values.push(
                factors
                    .iter()
                    .zip(&projections)
                    .map(|(factor, projection)| &factor.values[offset(index, &axes, projection)])
                    .product(),
            );
        }
        Ok(Self { axes, values })
    }

    fn sum_out(&self, variable: VariableId) -> Self {
        let removed = self
            .axes
            .iter()
            .find(|axis| axis.variable == variable)
            .expect("a bucket product contains its elimination variable");
        let size = self.values.len() / removed.cardinality;
        let axes = layout(self.scope().filter(|(id, _)| *id != variable), size);
        let projection = self.project_strides(&axes);
        let values = (0..size)
            .map(|index| {
                let base = offset(index, &axes, &projection);
                (0..removed.cardinality)
                    .map(|state| &self.values[base + state * removed.stride])
                    .sum()
            })
            .collect();
        Self { axes, values }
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
            *value *= &inverse;
        }
        Ok((self, partition))
    }

    fn project_strides(&self, axes: &[Axis]) -> Vec<usize> {
        axes.iter()
            .map(|target| {
                self.axes
                    .iter()
                    .find(|source| source.variable == target.variable)
                    .map_or(0, |source| source.stride)
            })
            .collect()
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
    /// variables through bucket products and sums. `Z` is the sum of the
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
        let plan = self.plan(query, evidence, order)?;
        self.eliminate_hidden(plan, order)?
            .normalized(&self.conditions)
    }

    fn plan(
        &self,
        query: &[VariableId],
        observations: &[(VariableId, usize)],
        order: &[VariableId],
    ) -> Result<EliminationPlan, FactorError> {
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
        let mut ranks = BTreeMap::new();
        for (rank, &variable) in order.iter().enumerate() {
            if !remaining.remove(&variable) {
                return Err(FactorError::UnexpectedOrderVariable(variable));
            }
            ranks.insert(variable, rank);
        }
        if let Some(variable) = remaining.first() {
            return Err(FactorError::MissingOrderVariable(*variable));
        }
        Ok(EliminationPlan {
            query_scope,
            evidence,
            ranks,
        })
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
            let selected = factor.restrict(&plan.evidence);
            buckets[plan.bucket(&selected)].push(selected);
        }
        for (rank, &variable) in order.iter().enumerate() {
            let bucket = std::mem::take(&mut buckets[rank]);
            let scope: BTreeMap<_, _> = bucket.iter().flat_map(|factor| factor.scope()).collect();
            let reduced = Factor::product(&bucket, scope)?.sum_out(variable);
            buckets[plan.bucket(&reduced)].push(Cow::Owned(reduced));
        }
        Factor::product(&buckets[order.len()], plan.query_scope)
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
mod tests;
