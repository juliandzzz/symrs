//! Exact abstract-index tensor algebra over one index space with rational-linear identities.
//!
//! One-term canonicalization uses a signed Schreier–Sims slot group and a
//! Butler–Portugal search over dummy stabilizers. Fully bound symmetric
//! metrics contribute unoriented dummy edges and are restored in the result.
//! Ordinary contractions never flip variance implicitly. Normalized Young
//! projectors act on named free indices, separately from trace removal.

mod budget;
mod butler_portugal;
pub mod calculus;
mod coefficient;
mod group;
mod metric;
mod model;
mod straightening;
mod young;

#[cfg(test)]
mod tests;

use std::num::NonZeroUsize;

use budget::Budget;
pub use budget::{TensorError, TensorLimit, TensorLimits};
pub use calculus::{
    CovariantConnection, CovariantDerivative, CovariantExpr, CovariantFactor, CovariantTerm,
};
pub use coefficient::TensorCoefficient;
pub use group::SignedPermutationGroup;
pub use metric::TensorMetric;
pub use model::{
    Grading, Index, Sign, SignedPermutation, TensorFactor, TensorHead, TensorProduct, TensorSum,
    Variance,
};
pub use young::{YoungProjector, YoungTableau};

/// Canonicalization policies for an optionally fixed-dimensional index space.
#[derive(Clone, Debug, Default)]
pub struct TensorCanonicalizer {
    dimension: Option<NonZeroUsize>,
    limits: TensorLimits,
}

impl<C: TensorCoefficient> TensorSum<C> {
    /// Canonicalizes the sum with default limits, including first Bianchi but not Schouten.
    pub fn canonicalize(&self) -> Result<Self, TensorError> {
        self.canonicalize_with_limits(TensorLimits::default())
    }

    /// Canonicalizes the sum in an unspecified dimension with explicit work limits.
    /// Use [`TensorCanonicalizer::reduce`] to also apply dimension-dependent Schouten identities.
    pub fn canonicalize_with_limits(&self, limits: TensorLimits) -> Result<Self, TensorError> {
        self.reduce_in_dimension(None, limits)
    }

    fn reduce_in_dimension(
        &self,
        dimension: Option<NonZeroUsize>,
        limits: TensorLimits,
    ) -> Result<Self, TensorError> {
        let terms = straightening::reduce(self.terms(), dimension, &mut Budget::new(limits))?;
        Ok(self.normal_form(terms))
    }
}

/// Canonicalizes a tensor expression, including first Bianchi, with default
/// work limits and no fixed dimension. For Schouten or custom limits, use
/// [`TensorCanonicalizer::reduce`].
///
/// # Errors
/// Returns [`TensorError::LimitExceeded`] if the default work limits are exhausted.
pub fn canonicalize_tensor_expr<C: TensorCoefficient>(
    sum: &TensorSum<C>,
) -> Result<TensorSum<C>, TensorError> {
    sum.canonicalize()
}

impl TensorCanonicalizer {
    /// Configures the index dimension and per-operation limits. Without a fixed
    /// dimension, identity traces remain formal and Schouten is not applied.
    pub fn new(dimension: Option<NonZeroUsize>, limits: TensorLimits) -> Self {
        Self { dimension, limits }
    }

    /// Applies exact metric contractions and signed one-term canonicalization.
    ///
    /// # Errors
    /// Returns [`TensorError::LimitExceeded`] when the bounded work is exhausted.
    pub fn canonicalize<C: TensorCoefficient>(
        &self,
        sum: &TensorSum<C>,
    ) -> Result<TensorSum<C>, TensorError> {
        let mut budget = Budget::new(self.limits);
        let terms = straightening::canonicalize(sum.terms(), self.dimension, &mut budget)?;
        Ok(sum.normal_form(terms))
    }

    /// Reduces the sum modulo first Bianchi and, in fixed dimension `d`,
    /// Schouten antisymmetrizations of `d + 1` slots of equal variance.
    ///
    /// The finite relation closure is generated from the input products and
    /// their metric normal forms; Schouten selections may include dummy slots.
    /// Relations use exact descending monomial pivots, preferring to eliminate
    /// products with more factors. The closure does not insert extra metric pairs.
    ///
    /// # Errors
    /// Returns [`TensorError::LimitExceeded`] without a partial result when
    /// double-coset search, relation generation, or elimination exhausts its budget.
    pub fn reduce<C: TensorCoefficient>(
        &self,
        sum: &TensorSum<C>,
    ) -> Result<TensorSum<C>, TensorError> {
        sum.reduce_in_dimension(self.dimension, self.limits)
    }
}
