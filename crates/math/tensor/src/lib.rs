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
#[cfg(test)]
mod jet_tests;
mod metric;
mod model;
mod relation_lift;
mod schouten;
mod straightening;
mod young;

#[cfg(test)]
mod tests;

use std::num::NonZeroUsize;

use rayon::prelude::*;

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

// Give each task a run of related monomials to amortize scheduling and
// reuse dummy minima without sharing mutable search state between workers.
const PARALLEL_THRESHOLD: usize = 32;

/// Canonicalization policies for an optionally fixed-dimensional index space.
#[derive(Clone, Debug, Default)]
pub struct TensorCanonicalizer {
    dimension: Option<NonZeroUsize>,
    limits: TensorLimits,
}

impl<C: TensorCoefficient> TensorSum<C> {
    /// Canonicalizes with declared linear identities and Bianchi, but not Schouten.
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

impl TensorSum<symrs::Expr> {
    /// Contract traces with a formal dimension, without imposing Schouten
    /// identities (which require a fixed positive integer).
    pub fn canonicalize_with_symbolic_dimension(
        &self,
        dimension: &symrs::Expr,
        limits: TensorLimits,
    ) -> Result<Self, TensorError> {
        symrs::check_cancelled()?;
        if self.is_zero() {
            return Ok(self.clone());
        }
        let budget = Budget::new(limits);
        let mut terms = Vec::with_capacity(self.terms().len());
        for (coefficient, product) in self.terms() {
            budget.check_size(product.factors().len(), product.indices().count())?;
            let (contracted, traces) = metric::contract_traces(product, true)?;
            let mut coefficient = coefficient.clone();
            if traces > 0 {
                let scale = symrs::Expr::pow(dimension.clone(), traces)
                    .expect("a positive integral power is defined");
                coefficient = symrs::Expr::mul([coefficient, scale]);
            }
            terms.push((coefficient, contracted));
        }
        Self::from_terms(terms, self.domain_conditions().to_vec())?.canonicalize_with_limits(limits)
    }
}

/// Canonicalizes a tensor expression, including first Bianchi, with default
/// work limits and no fixed dimension. For Schouten or custom limits, use
/// [`TensorCanonicalizer::reduce`].
///
/// # Errors
/// Returns [`TensorError::Cancelled`] if the active cancellation scope is interrupted.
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
        let terms = straightening::canonicalize(sum, self.dimension, self.limits)?;
        Ok(sum.normal_form(terms))
    }

    /// Applies [`Self::canonicalize`] to independent sums in input order.
    /// Each sum has its own work limits. Large batches run on Rayon workers
    /// with the caller’s cancellation scope.
    ///
    /// # Errors
    /// Returns the first error in input order without any partial result.
    pub fn canonicalize_batch<C: TensorCoefficient + Send + Sync>(
        &self,
        sums: &[TensorSum<C>],
    ) -> Result<Vec<TensorSum<C>>, TensorError> {
        symrs::check_cancelled()?;
        if sums.len() < PARALLEL_THRESHOLD {
            return sums.iter().map(|sum| self.canonicalize(sum)).collect();
        }
        let active = symrs::ActiveCancellation::snapshot();
        let results: Vec<_> = sums
            .par_iter()
            .map(|sum| active.enter(|| self.canonicalize(sum)))
            .collect();
        results.into_iter().collect()
    }

    /// Reduces modulo declared identities, Bianchi and optional Schouten,
    /// without introducing products outside the signed canonical input.
    ///
    /// This computes only the input row of the sparse rational RREF. Every
    /// generated graph precedes the input columns in pivot order, so a pivot
    /// touching an input coefficient has only input columns in its tail.
    /// The result is deterministic for a given support, not a universal normal
    /// form: to test equality, meld the difference or use [`Self::reduce`].
    ///
    /// Use [`TensorHead::multiterm`] for linear slot identities and
    /// [`YoungTableau::tensor_head`] for irreducible Young symmetry. The
    /// non-inflation guarantee concerns output terms, not intermediate work:
    /// closure on a connected contraction graph can still be combinatorial.
    ///
    /// # Errors
    /// Propagates cancellation and configured work limits without partial results.
    pub fn meld<C: TensorCoefficient>(
        &self,
        sum: &TensorSum<C>,
    ) -> Result<TensorSum<C>, TensorError> {
        let terms = straightening::meld(sum, self.dimension, &mut Budget::new(self.limits))?;
        Ok(sum.normal_form(terms))
    }

    /// Reduces modulo declared slot identities, Bianchi and, in fixed dimension `d`,
    /// Schouten antisymmetrizations of `d + 1` slots of equal variance.
    ///
    /// The finite relation closure is generated from the contracted input products;
    /// Schouten selections may include dummy slots.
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

    /// Shares a sparse relation closure among right-hand sides with the same free axes.
    /// Unlike [`Self::canonicalize_batch`], this includes multi-term relations
    /// and shares the work budget. Each result retains its free signature and
    /// coefficient conditions. The column order is fixed as in [`Self::reduce`].
    pub fn reduce_batch<'a, C: TensorCoefficient + 'a>(
        &self,
        sums: impl IntoIterator<Item = &'a TensorSum<C>>,
    ) -> Result<Vec<TensorSum<C>>, TensorError> {
        use model::{RightSides, TensorTerms};
        symrs::check_cancelled()?;
        let mut inputs = Vec::new();
        let mut blocks = std::collections::BTreeMap::new();
        for (i, sum) in sums.into_iter().enumerate() {
            symrs::check_cancelled()?;
            inputs.push((sum, TensorTerms::new()));
            let entries = blocks.entry(sum.free_indices()).or_insert_with(Vec::new);
            for (coefficient, product) in sum.terms() {
                symrs::check_cancelled()?;
                entries.push((RightSides([(i, coefficient.clone())].into()), product));
            }
        }
        let mut budget = Budget::new(self.limits);
        for entries in blocks.into_values() {
            let columns = straightening::reduce(
                entries.iter().map(|(c, p)| (c, *p)),
                self.dimension,
                &mut budget,
            )?;
            for (product, column) in columns {
                for (i, coefficient) in column.0 {
                    symrs::check_cancelled()?;
                    inputs[i].1.insert(product.clone(), coefficient);
                }
            }
        }
        Ok(inputs
            .into_iter()
            .map(|(sum, terms)| sum.normal_form(terms))
            .collect())
    }
}
