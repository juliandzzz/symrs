//! Scalar ultraviolet graph contractions and algebraic minimal subtraction.

//! The positive-loop 1PI generators carry loop grading. Disjoint union is the
//! product. Proper edge subsets enter the coproduct when each connected
//! component has positive loop number, is 1PI, and has nonnegative UV degree.
//! See Connes and Kreimer, [arXiv:hep-th/9912092](https://arxiv.org/abs/hep-th/9912092),
//! eqs. (3)–(7) for this subgraph/contraction construction.
//!
//! In this scalar version each quotient vertex records the local UV order of the
//! collapsed subgraph. It does not choose tensor, momentum, or mass insertion
//! channels, evaluate integrals, or separate IR from UV poles. The supplied rules
//! must factorize on this graph algebra. A nonconstant counterterm inserted on
//! an internal momentum line generally needs channel-resolved Feynman rules.

mod graphs;
mod series;

use std::collections::{BTreeMap, btree_map::Entry};

use num_rational::BigRational;
use num_traits::One;
use symrs::math::hopf::core::{
    GradedBasis, GradedConnectedHopf, HopfBudget, HopfElement, TensorElement,
};
use symrs::math::hopf::decorated::{
    BirkhoffDecomposition, RenormalizationError, RotaBaxterTarget, birkhoff_decompose,
};
use symrs::math::hopf::{HopfLimits, Result};

pub use graphs::{GraphGenerator, ProperContraction, ScalarPowerCounting, ZimmermannForest};
use series::MinimalSubtraction;
pub use series::{LocalityError, MsError, MsLaurentSeries};

/// Apply the Bogoliubov preparation and MS projection using the shared Birkhoff engine.
///
/// `bare` supplies a consistent Laurent rule for each connected graph or
/// contracted graph. Its values on disjoint unions are computed multiplicatively.
/// No intermediate ε powers are truncated: to use asymptotic input, supply
/// enough positive orders to reach the desired final order when multiplied by
/// upstream poles. The highest returned powers need not be physically known.
pub fn minimal_subtraction<E>(
    graph: GraphGenerator,
    mut bare: impl FnMut(&GraphGenerator) -> std::result::Result<MsLaurentSeries, E>,
    limits: HopfLimits,
) -> std::result::Result<BirkhoffDecomposition<MsLaurentSeries>, MsError<E>> {
    let target = MinimalSubtraction::new();
    let mut values = BTreeMap::<GraphGenerator, MsLaurentSeries>::new();
    let element = HopfElement::basis(GraphForest::from_iter([graph]));
    birkhoff_decompose(
        &GraphHopf,
        &element,
        &target,
        |forest| {
            let mut product = target.one()?;
            for graph in forest.components() {
                let value = match values.entry(graph.clone()) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(bare(graph).map_err(MsError::Rule)?),
                };
                product = target.multiply(&product, value)?;
            }
            Ok(product)
        },
        limits,
    )
    .map_err(|error| match error {
        RenormalizationError::Hopf(error) => MsError::Hopf(error),
        RenormalizationError::Target(error) => error,
    })
}

/// A disjoint union of 1PI connected graphs, sorted up to isomorphism.
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct GraphForest(Vec<GraphGenerator>);

impl GraphForest {
    pub fn components(&self) -> &[GraphGenerator] {
        &self.0
    }

    fn union(&self, other: &Self) -> Self {
        self.0.iter().chain(&other.0).cloned().collect()
    }
}

impl FromIterator<GraphGenerator> for GraphForest {
    fn from_iter<I: IntoIterator<Item = GraphGenerator>>(iter: I) -> Self {
        let mut components: Vec<_> = iter.into_iter().collect();
        components.sort_unstable();
        Self(components)
    }
}

impl GradedBasis for GraphForest {
    fn degree(&self) -> usize {
        self.0.iter().map(GraphGenerator::loop_number).sum()
    }
}

/// The loop-graded, commutative Connes–Kreimer Hopf algebra of scalar graphs.
#[derive(Clone, Copy, Debug, Default)]
pub struct GraphHopf;

impl GradedConnectedHopf for GraphHopf {
    type Basis = GraphForest;

    fn unit(&self) -> Self::Basis {
        GraphForest::default()
    }

    fn multiply_basis(
        &self,
        left: &Self::Basis,
        right: &Self::Basis,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Self::Basis>> {
        budget.spend(left.components().len() + right.components().len() + 1)?;
        Ok(HopfElement::basis(left.union(right)))
    }

    fn reduced_coproduct_basis(
        &self,
        basis: &Self::Basis,
        budget: &mut HopfBudget,
    ) -> Result<TensorElement<Self::Basis>> {
        match basis.components() {
            [] => Ok(TensorElement::new()),
            [graph] => generator_reduced_coproduct(graph, budget),
            graphs => self.forest_reduced_coproduct(graphs, budget),
        }
    }
}

impl GraphHopf {
    fn forest_reduced_coproduct(
        &self,
        graphs: &[GraphGenerator],
        budget: &mut HopfBudget,
    ) -> Result<TensorElement<GraphForest>> {
        let mut product = TensorElement::basis((self.unit(), self.unit()));
        for graph in graphs {
            let delta = self.coproduct_basis(&GraphForest::from_iter([graph.clone()]), budget)?;
            let mut next = TensorElement::new();
            for ((l1, r1), n1) in product.terms() {
                for ((l2, r2), n2) in delta.terms() {
                    budget.step()?;
                    next.add_term((l1.union(l2), r1.union(r2)), n1 * n2);
                    budget.check_terms(next.len())?;
                }
            }
            product = next;
        }
        Ok(product
            .terms()
            .filter(|((left, right), _)| !left.0.is_empty() && !right.0.is_empty())
            .map(|(factors, multiplicity)| (factors.clone(), multiplicity.clone()))
            .collect())
    }
}

fn generator_reduced_coproduct(
    graph: &GraphGenerator,
    budget: &mut HopfBudget,
) -> Result<TensorElement<GraphForest>> {
    let mut result = TensorElement::new();
    graph.visit_contractions(budget, |contraction, budget| {
        let (components, quotient) = contraction.into_factors();
        result.add_term(
            (components.collect(), GraphForest::from_iter([quotient])),
            BigRational::one(),
        );
        budget.check_terms(result.len())
    })?;
    Ok(result)
}

#[cfg(test)]
mod tests;
