//! Decorated Connes–Kreimer trees and algebraic Birkhoff decomposition.
//!
//! Node labels and uncut edge labels stay on their respective cut components.
//! A severed edge is absent from both factors, so neither factor carries its label.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::One;
use thiserror::Error;

use super::core::{GradedBasis, GradedConnectedHopf, HopfBudget, HopfElement, checked_reduced};
pub use super::rooted_trees::{
    ConnesKreimer as DecoratedConnesKreimer, Forest as DecoratedForest, Tree as DecoratedTree,
};
use super::{HopfError, HopfLimits};

/// A commutative unital rational algebra with a weight −1 Rota–Baxter projection.
///
/// The caller supplies a rational-linear idempotent `R` satisfying
/// `R(a) R(b) = R(R(a)b + aR(b) − ab)`. The recursion does not check these laws.
pub trait RotaBaxterTarget {
    /// An element of the target algebra.
    type Value;
    /// An evaluation or arithmetic failure in the target algebra.
    type Error;

    /// Construct the additive identity.
    fn zero(&self) -> Result<Self::Value, Self::Error>;
    /// Construct the multiplicative identity.
    fn one(&self) -> Result<Self::Value, Self::Error>;
    /// Add two target values.
    fn add(&self, left: &Self::Value, right: &Self::Value) -> Result<Self::Value, Self::Error>;
    /// Multiply two target values.
    fn multiply(&self, left: &Self::Value, right: &Self::Value)
    -> Result<Self::Value, Self::Error>;
    /// Multiply a target value by an exact rational scalar.
    fn scale(
        &self,
        value: &Self::Value,
        coefficient: &BigRational,
    ) -> Result<Self::Value, Self::Error>;
    /// Apply the projection `R` to a target value.
    fn project(&self, value: &Self::Value) -> Result<Self::Value, Self::Error>;
}

/// Evaluations of the Bogoliubov preparation and both characters on the same input.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BirkhoffDecomposition<V> {
    /// Preparation, extended by zero at the unit.
    pub preparation: V,
    /// Twisted counterterm character `φ₋`, equal to one at the unit.
    pub counterterm: V,
    /// Renormalized character `φ₊ = φ₋ ⋆ φ`, equal to one at the unit.
    pub renormalized: V,
}

/// Failure in the Hopf recursion or in the caller's target algebra.
#[derive(Debug, Error)]
pub enum RenormalizationError<E> {
    /// A Hopf limit was exceeded or a basis or coproduct invariant failed.
    #[error(transparent)]
    Hopf(#[from] HopfError),
    /// An error from the character callback or a target operation.
    #[error("renormalization target evaluation failed")]
    Target(#[source] E),
}

/// Evaluate the Birkhoff decomposition of a character on a sparse Hopf element.
///
/// On positive degree the recursion is `B(x) = φ(x) + Σ c φ₋(x′) φ(x″)` for
/// reduced coproduct terms `c·x′⊗x″`, and `φ₋(x) = −R(B(x))`.
/// Values on the input extend these maps rational-linearly; `φ₊ = B + φ₋`
/// with `B(1) = 0`. The callback supplies the positive-degree basis values of
/// a unital character. Each is evaluated at most once per call, and the callback
/// is never invoked on the unit. This also applies to non-tree Hopf bases.
///
/// # Errors
///
/// Returns a [`RenormalizationError::Hopf`] if the shared budget is exhausted or
/// if the Hopf implementation violates the unit or reduced-coproduct grading,
/// and [`RenormalizationError::Target`] for callback or target arithmetic errors.
pub fn birkhoff_decompose<H, A>(
    hopf: &H,
    element: &HopfElement<H::Basis>,
    target: &A,
    character: impl FnMut(&H::Basis) -> Result<A::Value, A::Error>,
    limits: HopfLimits,
) -> Result<BirkhoffDecomposition<A::Value>, RenormalizationError<A::Error>>
where
    H: GradedConnectedHopf,
    A: RotaBaxterTarget,
{
    BogoliubovRecursion {
        hopf,
        target,
        character,
        budget: HopfBudget::new(limits),
        bare: BTreeMap::new(),
        prepared: BTreeMap::new(),
    }
    .evaluate(element)
}

struct BogoliubovRecursion<'a, H: GradedConnectedHopf, A: RotaBaxterTarget, F> {
    hopf: &'a H,
    target: &'a A,
    character: F,
    budget: HopfBudget,
    bare: BTreeMap<H::Basis, A::Value>,
    prepared: BTreeMap<H::Basis, Prepared<A::Value>>,
}

struct Prepared<V> {
    preparation: V,
    counterterm: V,
}

impl<H, A, F> BogoliubovRecursion<'_, H, A, F>
where
    H: GradedConnectedHopf,
    A: RotaBaxterTarget,
    F: FnMut(&H::Basis) -> Result<A::Value, A::Error>,
{
    fn evaluate(
        &mut self,
        element: &HopfElement<H::Basis>,
    ) -> Result<BirkhoffDecomposition<A::Value>, RenormalizationError<A::Error>> {
        self.budget.check_terms(element.len())?;
        self.budget.spend(2)?;
        let mut preparation = self.target.zero().map_err(RenormalizationError::Target)?;
        let mut counterterm = self.target.zero().map_err(RenormalizationError::Target)?;
        for (basis, coefficient) in element.terms() {
            if basis.degree() == 0 {
                checked_reduced(self.hopf, basis, &mut self.budget)?;
                self.budget.spend(3)?;
                let one = self.target.one().map_err(RenormalizationError::Target)?;
                counterterm = self.add_scaled(&counterterm, &one, coefficient)?;
            } else {
                self.prepare(basis)?;
                self.budget.spend(4)?;
                let entry = &self.prepared[basis];
                preparation = self.add_scaled(&preparation, &entry.preparation, coefficient)?;
                counterterm = self.add_scaled(&counterterm, &entry.counterterm, coefficient)?;
            }
        }
        self.budget.step()?;
        let renormalized = self
            .target
            .add(&preparation, &counterterm)
            .map_err(RenormalizationError::Target)?;
        Ok(BirkhoffDecomposition {
            preparation,
            counterterm,
            renormalized,
        })
    }

    fn prepare(&mut self, basis: &H::Basis) -> Result<(), RenormalizationError<A::Error>> {
        if self.prepared.contains_key(basis) {
            return Ok(());
        }
        let coproduct = checked_reduced(self.hopf, basis, &mut self.budget)?;
        self.cache_bare(basis)?;
        self.budget.step()?;
        let mut corrections = self.target.zero().map_err(RenormalizationError::Target)?;
        for ((left, right), coefficient) in coproduct.terms() {
            self.budget.spend(3)?;
            self.prepare(left)?;
            self.cache_bare(right)?;
            let product = self
                .target
                .multiply(&self.prepared[left].counterterm, &self.bare[right])
                .map_err(RenormalizationError::Target)?;
            corrections = self.add_scaled(&corrections, &product, coefficient)?;
        }
        self.budget.spend(3)?;
        let preparation = self
            .target
            .add(&self.bare[basis], &corrections)
            .map_err(RenormalizationError::Target)?;
        let projected = self
            .target
            .project(&preparation)
            .map_err(RenormalizationError::Target)?;
        let counterterm = self
            .target
            .scale(&projected, &-BigRational::one())
            .map_err(RenormalizationError::Target)?;
        self.prepared.insert(
            basis.clone(),
            Prepared {
                preparation,
                counterterm,
            },
        );
        Ok(())
    }

    fn cache_bare(&mut self, basis: &H::Basis) -> Result<(), RenormalizationError<A::Error>> {
        if !self.bare.contains_key(basis) {
            self.budget.check_terms(self.bare.len() + 1)?;
            self.budget.step()?;
            let value = (self.character)(basis).map_err(RenormalizationError::Target)?;
            self.bare.insert(basis.clone(), value);
        }
        Ok(())
    }

    fn add_scaled(
        &self,
        sum: &A::Value,
        value: &A::Value,
        coefficient: &BigRational,
    ) -> Result<A::Value, RenormalizationError<A::Error>> {
        let scaled = self
            .target
            .scale(value, coefficient)
            .map_err(RenormalizationError::Target)?;
        self.target
            .add(sum, &scaled)
            .map_err(RenormalizationError::Target)
    }
}
