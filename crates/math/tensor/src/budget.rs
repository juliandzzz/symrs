//! Validation errors and work limits for exact tensor algorithms.

use std::cell::Cell;
use std::rc::Rc;

use symrs::math::PermutationError;
use thiserror::Error;

/// Resource measured when the canonicalizer reaches a configured limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorLimit {
    /// Number of slots or factors in an individual monomial.
    MonomialSize,
    /// Input monomials and signed double-coset search branches.
    OrbitSteps,
    /// Generated relation terms and sparse rational row updates.
    RelationSteps,
}

/// Failure to construct a valid tensor expression or complete a bounded operation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum TensorError {
    /// The active cancellation scope was interrupted or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    /// An input degree or rank cannot be represented by the required arrays.
    #[error("tensor size exceeds addressable storage")]
    SizeOverflow,
    /// A signed slot permutation is not a bijection.
    #[error(transparent)]
    InvalidPermutation(#[from] PermutationError),
    /// A slot generator has the wrong degree for the tensor head.
    #[error("slot generator degree {actual} does not match tensor rank {expected}")]
    GeneratorRank { expected: usize, actual: usize },
    /// A slot generator exchanges distinct variance types.
    #[error("slot generator does not preserve the variance of slot {slot}")]
    GeneratorVariance { slot: usize },
    /// A factor has the wrong number of indices.
    #[error("tensor rank {expected} does not match the number of indices {actual}")]
    FactorRank { expected: usize, actual: usize },
    /// A factor index has the wrong variance for its slot.
    #[error("index variance does not match slot {slot}")]
    FactorVariance { slot: usize },
    /// A label does not occur exactly once free or twice with opposite variances.
    #[error("index {label} must occur once or as one covariant and one contravariant occurrence")]
    InvalidContraction { label: String },
    /// A sum combines different sets of named free indices and variances.
    #[error("tensor summands have incompatible free indices")]
    FreeIndexMismatch,
    /// A metric transformation did not select a free name of the required variance.
    #[error("no free index named {name:?} with the required variance")]
    MetricTarget { name: String },
    /// A raw rational coefficient has a zero denominator.
    #[error("tensor coefficient has a zero denominator")]
    ZeroDenominator,
    /// Young partition rows are not positive and non-increasing.
    #[error("Young partition rows must have positive non-increasing lengths")]
    InvalidYoungShape,
    /// Tableau entries are not a standard numbering of the partition.
    #[error(
        "Young tableau entries must increase in rows and columns and bijectively number its cells"
    )]
    InvalidYoungTableau,
    /// The number of selected free axes differs from the tableau size.
    #[error("Young projector needs {expected} free axes, got {actual}")]
    YoungSlotCount { expected: usize, actual: usize },
    /// The name does not select exactly one previously unselected free axis.
    #[error("Young projector cannot select free index {name:?}")]
    YoungSlotTarget { name: String },
    /// The selected free axes cannot be permuted without changing variance.
    #[error(
        "Young projector index {name:?} has a different variance from the first selected index"
    )]
    YoungSlotVariance { name: String },
    /// Integration by parts is defined only for integrands without free indices.
    #[error("integration by parts requires a scalar integrand")]
    NonScalarIntegrand,
    /// An integration-by-parts selection does not identify a differentiated factor.
    #[error("no outer derivative on factor {factor} of term {term}")]
    MissingDerivative { term: usize, factor: usize },
    /// The ordinary metric-volume divergence theorem does not apply to odd derivatives.
    #[error("integration by parts requires an even manifold derivative")]
    OddManifoldDerivative,
    /// A computation could not finish within the supplied limits.
    #[error("{resource:?} limit {limit} exceeded")]
    LimitExceeded { resource: TensorLimit, limit: usize },
}

/// Bounds per canonicalization call. These count structural work, not the
/// bit complexity of individual rational arithmetic operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorLimits {
    monomial_size: usize,
    orbit_steps: usize,
    relation_steps: usize,
}

impl TensorLimits {
    /// Sets the maximum slots and maximum factors per product, double-coset work,
    /// and relation work, respectively. A zero limit permits none of that work.
    pub const fn new(monomial_size: usize, orbit_steps: usize, relation_steps: usize) -> Self {
        Self {
            monomial_size,
            orbit_steps,
            relation_steps,
        }
    }

    /// Removes configured work limits. Size arithmetic and cancellation still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self::new(usize::MAX, usize::MAX, usize::MAX)
    }

    /// Sets the maximum number of factors and slots in each input or generated monomial.
    #[must_use]
    pub const fn with_monomial_size(mut self, monomial_size: usize) -> Self {
        self.monomial_size = monomial_size;
        self
    }

    /// Sets the maximum double-coset search work.
    #[must_use]
    pub const fn with_orbit_steps(mut self, orbit_steps: usize) -> Self {
        self.orbit_steps = orbit_steps;
        self
    }

    /// Sets the maximum relation generation and sparse elimination work.
    #[must_use]
    pub const fn with_relation_steps(mut self, relation_steps: usize) -> Self {
        self.relation_steps = relation_steps;
        self
    }
}

impl Default for TensorLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

pub(super) struct Budget {
    limits: TensorLimits,
    orbit_remaining: usize,
    relations: RelationBudget,
}

impl Budget {
    pub(super) fn new(limits: TensorLimits) -> Self {
        Self {
            limits,
            orbit_remaining: limits.orbit_steps,
            relations: RelationBudget {
                remaining: Rc::new(Cell::new(limits.relation_steps)),
                limit: limits.relation_steps,
            },
        }
    }

    pub(super) fn check_size(&self, factors: usize, slots: usize) -> Result<(), TensorError> {
        symrs::check_cancelled()?;
        let limit = self.limits.monomial_size;
        if factors.max(slots) > limit {
            return Err(TensorError::LimitExceeded {
                resource: TensorLimit::MonomialSize,
                limit,
            });
        }
        Ok(())
    }

    pub(super) fn orbit_step(&mut self) -> Result<(), TensorError> {
        debit(
            &mut self.orbit_remaining,
            1,
            TensorLimit::OrbitSteps,
            self.limits.orbit_steps,
        )
    }

    pub(super) fn expansion_terms(
        &mut self,
        count: num_bigint::BigUint,
    ) -> Result<usize, TensorError> {
        let count = usize::try_from(count).map_err(|_| TensorError::LimitExceeded {
            resource: TensorLimit::RelationSteps,
            limit: self.limits.relation_steps,
        })?;
        self.relation_steps(count)?;
        Ok(count)
    }

    pub(super) fn relation_steps(&mut self, count: usize) -> Result<(), TensorError> {
        self.relations.charge(count)
    }

    // A modular block has no one-to-one debit order with online elimination.
    pub(super) fn unbounded(&self) -> bool {
        self.limits == TensorLimits::unbounded()
    }

    pub(super) fn relation_budget(&self) -> RelationBudget {
        self.relations.clone()
    }
}

/// Shared by the relation generator and its online coefficient field.
#[derive(Clone)]
pub(super) struct RelationBudget {
    remaining: Rc<Cell<usize>>,
    limit: usize,
}

impl RelationBudget {
    pub(super) fn charge(&self, count: usize) -> Result<(), TensorError> {
        let mut remaining = self.remaining.get();
        debit(
            &mut remaining,
            count,
            TensorLimit::RelationSteps,
            self.limit,
        )?;
        self.remaining.set(remaining);
        Ok(())
    }
}

fn debit(
    remaining: &mut usize,
    count: usize,
    resource: TensorLimit,
    limit: usize,
) -> Result<(), TensorError> {
    symrs::check_cancelled()?;
    *remaining = remaining
        .checked_sub(count)
        .ok_or(TensorError::LimitExceeded { resource, limit })?;
    Ok(())
}
