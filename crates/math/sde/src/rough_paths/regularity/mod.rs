//! Formal zero-Taylor rooted-tree algebra for parabolic SPDE symbols.
//!
//! Symbols have one noise type and heat-kernel edges (including derivatives).
//! Products identify roots. Coactions keep only Taylor index zero; polynomial
//! decorations, higher Taylor jets, and their full cointeraction are not modeled.
//! Integrations are formal, including on the unit. This does not impose analytic
//! model admissibility or compute bare expectations from an SPDE.

use std::marker::PhantomData;
use std::slice;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::hopf::core::{
    GradedBasis, GradedConnectedHopf, HopfBudget, HopfElement, TensorElement,
};
use symrs::math::hopf::decorated::{
    DecoratedForest, DecoratedTree, RenormalizationError, RotaBaxterTarget, birkhoff_decompose,
};
use symrs::math::hopf::rooted_trees::ConnesKreimer;
use symrs::math::hopf::{HopfError, HopfLimits, Result as HopfResult};

use super::{Result, RoughPathError};

/// The incoming edge of a vertex, recorded on the vertex so positive cuts retain its type.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Decoration {
    /// The unlabelled product root; it has homogeneity zero.
    Root,
    /// A noise edge ending at a leaf.
    Noise,
    /// A heat integration edge; the argument is the parabolic order of its derivative.
    Integration(usize),
}

/// A canonical nonplanar symbol. Integration adds an edge; product identifies roots.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct RegularityTree(DecoratedTree<Decoration>);

/// An unordered forest of cut or extracted components, with multiplicities.
pub type RegularityForest = DecoratedForest<Decoration>;

impl RegularityTree {
    /// The noise symbol `Ξ`.
    #[must_use]
    pub fn noise() -> Self {
        Self::product_root([((), DecoratedTree::with_labels(Decoration::Noise, []))])
    }

    /// Heat integration of this symbol, with a derivative of the given parabolic order.
    #[must_use]
    pub fn integrate(&self, derivative_order: usize) -> Self {
        Self::product_root([(
            (),
            DecoratedTree::with_labels(
                Decoration::Integration(derivative_order),
                self.0.branches().iter().cloned(),
            ),
        )])
    }

    /// Commutative product of symbols. The empty product is the symbol `1`.
    #[must_use]
    pub fn product<'a>(factors: impl IntoIterator<Item = &'a Self>) -> Self {
        Self::product_root(
            factors
                .into_iter()
                .flat_map(|factor| factor.0.branches().iter().cloned()),
        )
    }

    /// Inspects the underlying canonical decorated tree.
    #[must_use]
    pub const fn decorated(&self) -> &DecoratedTree<Decoration> {
        &self.0
    }

    fn product_root(branches: impl IntoIterator<Item = ((), DecoratedTree<Decoration>)>) -> Self {
        Self(DecoratedTree::with_labels(Decoration::Root, branches))
    }
}

/// The exact grading and coactions for the zero-Taylor sector.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegularityStructure {
    noise_degree: BigRational,
}

impl RegularityStructure {
    /// Space-time white noise with scaling `(2, 1, …, 1)` in `space_dimension`
    /// spatial dimensions: `|Ξ| = −(2 + d)/2 − κ`. Heat integration gains two.
    /// For example, KPZ uses `d = 1`, while `Φ⁴₂` and `Φ⁴₃` use `d = 2` and `3`.
    ///
    /// # Errors
    /// Returns an error unless `kappa` is strictly positive.
    pub fn parabolic(space_dimension: usize, kappa: &BigRational) -> Result<Self> {
        if !kappa.is_positive() {
            return Err(RoughPathError::NonPositiveSlack);
        }
        let two = BigRational::from_integer(2.into());
        let dimension = BigRational::from_integer(space_dimension.into());
        Ok(Self {
            noise_degree: -(dimension + &two) / two - kappa,
        })
    }

    /// Exact parabolic homogeneity, summed over all edges.
    #[must_use]
    pub fn homogeneity(&self, tree: &RegularityTree) -> BigRational {
        self.degree_of(&tree.0)
    }

    /// The positive coaction `Δ⁺τ = Σ trunk ⊗ jets` at Taylor index zero.
    ///
    /// Each jet is a pruned integration branch of strictly positive homogeneity.
    /// The cut multiplicities and canonical nonplanar forests are inherited from
    /// the decorated-tree Hopf core. Its cut limit measures vertices, including the product root.
    ///
    /// # Errors
    /// Returns an error when the Hopf limits are exhausted.
    pub fn positive_coproduct(
        &self,
        tree: &RegularityTree,
        limits: HopfLimits,
    ) -> HopfResult<HopfElement<(RegularityTree, RegularityForest)>> {
        let cuts = tree.0.admissible_cuts(limits)?;
        let mut budget = HopfBudget::new(limits);
        budget.check_terms(1)?;
        let mut result = HopfElement::basis((tree.clone(), RegularityForest::empty()));
        for ((pruned, trunk), coefficient) in cuts.terms() {
            budget.step()?;
            if self.all_positive_jets(pruned) {
                let [trunk] = trunk.trees() else {
                    unreachable!("an admissible tree cut has one trunk")
                };
                result.add_term(
                    (RegularityTree(trunk.clone()), pruned.clone()),
                    coefficient.clone(),
                );
                budget.check_terms(result.len())?;
            }
        }
        Ok(result)
    }

    /// Connected positive Hopf coproduct on a forest of positive integration jets.
    /// The left factor is the trunk forest and the right factor is the pruned forest.
    ///
    /// # Errors
    /// Returns an error for an invalid jet forest or exhausted Hopf limits.
    pub fn positive_jet_coproduct(
        &self,
        forest: &RegularityForest,
        limits: HopfLimits,
    ) -> HopfResult<TensorElement<RegularityForest>> {
        let mut budget = HopfBudget::new(limits);
        budget.check_degree(forest.order())?;
        if !forest.trees().iter().all(is_symbol_branch) || !self.all_positive_jets(forest) {
            return Err(HopfError::Invalid(
                "expected a forest of positive integration jets",
            ));
        }
        let cuts = ConnesKreimer::new().coproduct_basis(forest, &mut budget)?;
        let mut result = TensorElement::new();
        for ((pruned, trunks), coefficient) in cuts.terms() {
            budget.step()?;
            if self.all_positive_jets(trunks) && self.all_positive_jets(pruned) {
                result.add_term((trunks.clone(), pruned.clone()), coefficient.clone());
            }
        }
        Ok(result)
    }

    /// The negative coaction `Δ⁻τ = Σ extracted ⊗ contracted` at Taylor index zero.
    ///
    /// Extract vertex-disjoint, edge-nonempty connected subtrees of strictly negative
    /// homogeneity, then contract each to a vertex. Adjacent selected edges belong
    /// to the same component. Identical outcomes sum with their exact multiplicities.
    /// The extraction limit measures edges, ignoring decoration-free roots.
    ///
    /// # Errors
    /// Returns an error when enumeration exhausts the Hopf limits.
    pub fn negative_coproduct(
        &self,
        tree: &RegularityTree,
        limits: HopfLimits,
    ) -> HopfResult<HopfElement<(RegularityForest, RegularityTree)>> {
        let mut budget = HopfBudget::new(limits);
        let tensor = self.extract(slice::from_ref(&tree.0), tree.0.order() - 1, &mut budget)?;
        Ok(tensor
            .terms()
            .map(|((extracted, quotient), coefficient)| {
                let quotient = match quotient.trees() {
                    [] => RegularityTree::product([]),
                    [tree] => RegularityTree(tree.clone()),
                    _ => unreachable!("contraction cannot split a rooted tree"),
                };
                ((extracted.clone(), quotient), coefficient.clone())
            })
            .collect())
    }

    /// Connected negative Hopf coproduct, projecting both factors onto negative forests.
    ///
    /// # Errors
    /// Returns an error for a forest other than the unit or strictly negative extracted
    /// components, or when the Hopf limits are exhausted.
    pub fn negative_forest_coproduct(
        &self,
        forest: &RegularityForest,
        limits: HopfLimits,
    ) -> HopfResult<TensorElement<RegularityForest>> {
        let mut budget = HopfBudget::new(limits);
        budget.check_degree(forest.order() - forest.trees().len())?;
        if !forest.trees().iter().all(|tree| {
            *tree.node() == Decoration::Root
                && tree
                    .branches()
                    .iter()
                    .all(|(_, child)| is_symbol_branch(child))
                && self.degree_of(tree).is_negative()
        }) {
            return Err(HopfError::Invalid(
                "expected a forest of negative extracted symbols",
            ));
        }
        let coproduct =
            NegativeHopf(self).coproduct_basis(&NegativeBasis(forest.clone()), &mut budget)?;
        Ok(coproduct
            .terms()
            .map(|((left, right), weight)| ((left.0.clone(), right.0.clone()), weight.clone()))
            .collect())
    }

    /// Exact zero-Taylor BPHZ counterterm on a negative tree, zero on other symbols.
    ///
    /// The callback supplies the bare expectation at the origin of each connected
    /// extracted component. Expectations on forest products are character evaluations
    /// (products of the component values), not joint moments. Birkhoff recursion
    /// with the identity projection gives the negative character on this sector.
    ///
    /// # Errors
    /// Propagates an expectation failure or exhausted Hopf limits.
    pub fn bphz_counterterm<E>(
        &self,
        tree: &RegularityTree,
        expectation: impl FnMut(&RegularityTree) -> std::result::Result<BigRational, E>,
        limits: HopfLimits,
    ) -> std::result::Result<BigRational, RenormalizationError<E>> {
        HopfBudget::new(limits).check_degree(tree.0.order() - 1)?;
        if !self.homogeneity(tree).is_negative() {
            return Ok(BigRational::zero());
        }
        self.counterterm(
            &RegularityForest::singleton(tree.0.clone()),
            expectation,
            limits,
        )
    }

    /// Applies `(g₋ ⊗ id) Δ⁻` to a symbol, giving exact rational coefficients.
    ///
    /// This also renormalizes nonnegative trees that contain negative subtrees.
    /// The expectation has the same contract as in [`Self::bphz_counterterm`];
    /// each delegated Birkhoff computation has its own `limits`.
    ///
    /// # Errors
    /// Propagates an expectation failure or exhausted Hopf limits.
    pub fn renormalize<E>(
        &self,
        tree: &RegularityTree,
        mut expectation: impl FnMut(&RegularityTree) -> std::result::Result<BigRational, E>,
        limits: HopfLimits,
    ) -> std::result::Result<HopfElement<RegularityTree>, RenormalizationError<E>> {
        use std::collections::{BTreeMap, btree_map::Entry};

        let mut result = HopfElement::new();
        let coproduct = self.negative_coproduct(tree, limits)?;
        let mut counterterms = BTreeMap::new();
        for ((forest, quotient), multiplicity) in coproduct.terms() {
            let counterterm = match counterterms.entry(forest) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    entry.insert(self.counterterm(forest, &mut expectation, limits)?)
                }
            };
            result.add_term(quotient.clone(), &*counterterm * multiplicity);
        }
        Ok(result)
    }

    fn counterterm<E>(
        &self,
        forest: &RegularityForest,
        mut expectation: impl FnMut(&RegularityTree) -> std::result::Result<BigRational, E>,
        limits: HopfLimits,
    ) -> std::result::Result<BigRational, RenormalizationError<E>> {
        Ok(birkhoff_decompose(
            &NegativeHopf(self),
            &HopfElement::basis(NegativeBasis(forest.clone())),
            &ExpectationTarget(PhantomData),
            |basis| {
                basis
                    .0
                    .trees()
                    .iter()
                    .try_fold(BigRational::one(), |value, tree| {
                        Ok(value * expectation(&RegularityTree(tree.clone()))?)
                    })
            },
            limits,
        )?
        .counterterm)
    }

    fn extract(
        &self,
        trees: &[DecoratedTree<Decoration>],
        edges: usize,
        budget: &mut HopfBudget,
    ) -> HopfResult<TensorElement<RegularityForest>> {
        budget.check_degree(edges)?;
        let mut selection = vec![false; edges];
        let mut result = TensorElement::new();
        loop {
            budget.step()?;
            budget.spend(edges)?;
            let mut selected = selection.iter().copied();
            let mut extracted = Vec::new();
            let mut quotient = Vec::new();
            for tree in trees {
                let (component, remaining) = contract(tree, &mut selected, &mut extracted);
                push_root(&mut extracted, component);
                push_root(&mut quotient, remaining);
            }
            debug_assert!(selected.next().is_none());
            if self.all_negative(&extracted) {
                result.add_term(
                    (
                        RegularityForest::new(extracted),
                        RegularityForest::new(quotient),
                    ),
                    BigRational::one(),
                );
                budget.check_terms(result.len())?;
            }
            if !advance_selection(&mut selection) {
                return Ok(result);
            }
        }
    }

    fn all_positive_jets(&self, forest: &RegularityForest) -> bool {
        forest.trees().iter().all(|branch| {
            matches!(branch.node(), Decoration::Integration(_))
                && self.degree_of(branch).is_positive()
        })
    }

    fn all_negative(&self, trees: &[DecoratedTree<Decoration>]) -> bool {
        trees.iter().all(|tree| self.degree_of(tree).is_negative())
    }

    fn degree_of(&self, tree: &DecoratedTree<Decoration>) -> BigRational {
        let root = match *tree.node() {
            Decoration::Root => BigRational::zero(),
            Decoration::Noise => self.noise_degree.clone(),
            Decoration::Integration(order) => {
                BigRational::from_integer(2.into()) - BigRational::from_integer(order.into())
            }
        };
        tree.branches()
            .iter()
            .fold(root, |sum, (_, child)| sum + self.degree_of(child))
    }
}

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
struct NegativeBasis(RegularityForest);

impl GradedBasis for NegativeBasis {
    fn degree(&self) -> usize {
        self.0.order() - self.0.trees().len()
    }
}

// Killing trees of nonnegative homogeneity defines a Hopf quotient: in an
// extraction term the total homogeneity is conserved across all components.
struct NegativeHopf<'a>(&'a RegularityStructure);

impl GradedConnectedHopf for NegativeHopf<'_> {
    type Basis = NegativeBasis;

    fn unit(&self) -> Self::Basis {
        NegativeBasis(RegularityForest::empty())
    }

    fn multiply_basis(
        &self,
        left: &Self::Basis,
        right: &Self::Basis,
        budget: &mut HopfBudget,
    ) -> HopfResult<HopfElement<Self::Basis>> {
        budget.check_degree(
            left.degree()
                .checked_add(right.degree())
                .ok_or(HopfError::LimitExceeded("degree"))?,
        )?;
        budget.spend(left.0.order())?;
        budget.spend(right.0.order())?;
        budget.check_terms(1)?;
        Ok(HopfElement::basis(NegativeBasis(RegularityForest::new(
            left.0.trees().iter().chain(right.0.trees()).cloned(),
        ))))
    }

    fn reduced_coproduct_basis(
        &self,
        basis: &Self::Basis,
        budget: &mut HopfBudget,
    ) -> HopfResult<TensorElement<Self::Basis>> {
        let extracted = self.0.extract(basis.0.trees(), basis.degree(), budget)?;
        let mut reduced = TensorElement::new();
        for ((left, right), weight) in extracted.terms() {
            budget.step()?;
            if !left.trees().is_empty()
                && !right.trees().is_empty()
                && self.0.all_negative(right.trees())
            {
                reduced.add_term(
                    (NegativeBasis(left.clone()), NegativeBasis(right.clone())),
                    weight.clone(),
                );
            }
        }
        Ok(reduced)
    }
}

fn is_symbol_branch(branch: &DecoratedTree<Decoration>) -> bool {
    match branch.node() {
        Decoration::Root => false,
        Decoration::Noise => branch.branches().is_empty(),
        Decoration::Integration(_) => branch
            .branches()
            .iter()
            .all(|(_, child)| is_symbol_branch(child)),
    }
}

type Branches = Vec<((), DecoratedTree<Decoration>)>;

fn contract(
    tree: &DecoratedTree<Decoration>,
    selected: &mut impl Iterator<Item = bool>,
    extracted: &mut Vec<DecoratedTree<Decoration>>,
) -> (Branches, Branches) {
    let mut component = Vec::new();
    let mut quotient = Vec::new();
    for (_, child) in tree.branches() {
        let contract_edge = selected.next().expect("one selection bit per edge");
        let (below, remaining) = contract(child, selected, extracted);
        if contract_edge {
            component.push(((), DecoratedTree::with_labels(*child.node(), below)));
            quotient.extend(remaining);
        } else {
            push_root(extracted, below);
            quotient.push(((), DecoratedTree::with_labels(*child.node(), remaining)));
        }
    }
    (component, quotient)
}

fn push_root(forest: &mut Vec<DecoratedTree<Decoration>>, branches: Branches) {
    if !branches.is_empty() {
        forest.push(RegularityTree::product_root(branches).0);
    }
}

fn advance_selection(bits: &mut [bool]) -> bool {
    for bit in bits {
        *bit = !*bit;
        if *bit {
            return true;
        }
    }
    false
}

struct ExpectationTarget<E>(PhantomData<fn() -> E>);

impl<E> RotaBaxterTarget for ExpectationTarget<E> {
    type Value = BigRational;
    type Error = E;

    fn zero(&self) -> std::result::Result<Self::Value, E> {
        Ok(BigRational::zero())
    }

    fn one(&self) -> std::result::Result<Self::Value, E> {
        Ok(BigRational::one())
    }

    fn add(&self, left: &Self::Value, right: &Self::Value) -> std::result::Result<Self::Value, E> {
        Ok(left + right)
    }

    fn multiply(
        &self,
        left: &Self::Value,
        right: &Self::Value,
    ) -> std::result::Result<Self::Value, E> {
        Ok(left * right)
    }

    fn scale(
        &self,
        value: &Self::Value,
        coefficient: &BigRational,
    ) -> std::result::Result<Self::Value, E> {
        Ok(value * coefficient)
    }

    fn project(&self, value: &Self::Value) -> std::result::Result<Self::Value, E> {
        Ok(value.clone())
    }
}

#[cfg(test)]
mod tests;
