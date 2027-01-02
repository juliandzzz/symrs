//! Canonical non-planar rooted forests and the Connes–Kreimer Hopf algebra.

use std::marker::PhantomData;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;

use super::core::{GradedBasis, GradedConnectedHopf, HopfBudget, HopfElement, TensorElement};
use super::{HopfError, HopfLimits, Result};

/// Isomorphism class of a rooted tree; the child multiset is stored in structural order.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Tree<N = (), E = ()> {
    node: N,
    branches: Vec<(E, Self)>,
    order: usize,
}

pub type RootedTree = Tree<(), ()>;

impl RootedTree {
    pub fn new(children: impl IntoIterator<Item = Self>) -> Self {
        Self::with_labels((), children.into_iter().map(|tree| ((), tree)))
    }

    pub fn leaf() -> Self {
        Self::new([])
    }

    pub fn children(&self) -> impl ExactSizeIterator<Item = &Self> {
        self.branches.iter().map(|(_, tree)| tree)
    }

    /// Butcher density γ(t), the tree factorial in the B-series order conditions.
    pub fn density(&self) -> BigInt {
        self.tree_factorial()
    }

    /// Runge–Kutta order conditions in order of generation (not structural sort).
    /// Use [`enumerate_rooted_trees`] for interruptible, bounded Hopf computations.
    pub fn through_order(max_order: usize) -> Vec<Self> {
        let mut trees = Vec::new();
        for order in 1..=max_order {
            let previous: Vec<_> = trees.iter().collect();
            let mut next = Vec::new();
            let Ok(()) = Self::visit_multisets(
                order - 1,
                &previous,
                &mut Vec::new(),
                &mut |children, remaining| {
                    if remaining == 0 {
                        next.push(Self::new(children.iter().copied().cloned()));
                    }
                    Ok::<_, std::convert::Infallible>(())
                },
            );
            trees.extend(next);
        }
        trees
    }

    fn visit_multisets<'a, E>(
        remaining: usize,
        previous: &[&'a Self],
        children: &mut Vec<&'a Self>,
        visit: &mut impl FnMut(&[&Self], usize) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        visit(children, remaining)?;
        for (index, &tree) in previous.iter().enumerate() {
            if tree.order() > remaining {
                break;
            }
            children.push(tree);
            Self::visit_multisets(
                remaining - tree.order(),
                &previous[index..],
                children,
                visit,
            )?;
            children.pop();
        }
        Ok(())
    }
}

impl<N, E> Tree<N, E> {
    pub fn node(&self) -> &N {
        &self.node
    }

    pub fn branches(&self) -> &[(E, Self)] {
        &self.branches
    }

    pub const fn order(&self) -> usize {
        self.order
    }

    /// The density is the product of the orders of all rooted subtrees at vertices.
    pub fn tree_factorial(&self) -> BigInt {
        self.branches
            .iter()
            .fold(BigInt::from(self.order), |density, (_, tree)| {
                density * tree.tree_factorial()
            })
    }
}

impl<N: Ord, E: Ord> Tree<N, E> {
    pub fn with_labels(node: N, branches: impl IntoIterator<Item = (E, Self)>) -> Self {
        let mut branches: Vec<_> = branches.into_iter().collect();
        branches.sort_unstable();
        let order = branches
            .iter()
            .try_fold(1usize, |n, (_, tree)| n.checked_add(tree.order()))
            .expect("tree nodes fit in addressable storage");
        Self {
            node,
            branches,
            order,
        }
    }

    /// Order of the rooted automorphism group, preserving all node and edge labels.
    pub fn symmetry_factor(&self) -> BigInt {
        multiset_symmetry(&self.branches, |(_, tree)| tree.symmetry_factor())
    }
}

impl<N: Clone + Ord, E: Clone + Ord> Tree<N, E> {
    /// Nonempty admissible edge cuts as pruned forest ⊗ singleton trunk.
    /// Isomorphic outcomes are collected with their exact cut multiplicity.
    pub fn admissible_cuts(&self, limits: HopfLimits) -> Result<TensorElement<Forest<N, E>>> {
        tree_cuts(self, &mut HopfBudget::new(limits))
    }
}

/// A commutative monomial of trees (the empty forest is the unit).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Forest<N = (), E = ()> {
    trees: Vec<Tree<N, E>>,
    order: usize,
}

impl<N, E> Forest<N, E> {
    pub const fn empty() -> Self {
        Self {
            trees: Vec::new(),
            order: 0,
        }
    }

    pub fn singleton(tree: Tree<N, E>) -> Self {
        Self {
            order: tree.order(),
            trees: vec![tree],
        }
    }

    pub fn trees(&self) -> &[Tree<N, E>] {
        &self.trees
    }

    pub const fn order(&self) -> usize {
        self.order
    }
}

impl<N: Ord, E: Ord> Forest<N, E> {
    pub fn new(trees: impl IntoIterator<Item = Tree<N, E>>) -> Self {
        let mut trees: Vec<_> = trees.into_iter().collect();
        trees.sort_unstable();
        let order = trees.iter().map(Tree::order).sum();
        Self { trees, order }
    }

    pub fn symmetry_factor(&self) -> BigInt {
        multiset_symmetry(&self.trees, Tree::symmetry_factor)
    }
}

impl<N: Clone + Ord, E: Clone + Ord> GradedBasis for Forest<N, E> {
    fn degree(&self) -> usize {
        self.order()
    }
}

/// Connes–Kreimer algebra, graded by the number of vertices.
#[derive(Clone, Copy, Debug)]
pub struct ConnesKreimer<N = (), E = ()>(PhantomData<fn() -> (N, E)>);

impl<N, E> ConnesKreimer<N, E> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<N, E> Default for ConnesKreimer<N, E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N: Clone + Ord, E: Clone + Ord> GradedConnectedHopf for ConnesKreimer<N, E> {
    type Basis = Forest<N, E>;

    fn unit(&self) -> Self::Basis {
        Forest::empty()
    }

    fn multiply_basis(
        &self,
        left: &Self::Basis,
        right: &Self::Basis,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Self::Basis>> {
        check_product_degree(left.order(), right.order(), budget)?;
        budget.step()?;
        budget.check_terms(1)?;
        Ok(HopfElement::basis(forest_product(left, right)))
    }

    fn reduced_coproduct_basis(
        &self,
        basis: &Self::Basis,
        budget: &mut HopfBudget,
    ) -> Result<TensorElement<Self::Basis>> {
        budget.check_degree(basis.order())?;
        match basis.trees() {
            [] => Ok(TensorElement::new()),
            [tree] => tree_cuts(tree, budget),
            trees => {
                let mut delta = TensorElement::basis((Forest::empty(), Forest::empty()));
                for tree in trees {
                    delta =
                        forest_tensor_product(&delta, &full_tree_coproduct(tree, budget)?, budget)?;
                }
                Ok(delta
                    .terms()
                    .filter(|((a, b), _)| a.order() > 0 && b.order() > 0)
                    .map(|(pair, weight)| (pair.clone(), weight.clone()))
                    .collect())
            }
        }
    }
}

/// Enumerate every unlabeled rooted tree once; bucket `i` contains order-`i` trees.
/// Bucket zero is empty, because the order-zero element is a forest, not a tree.
pub fn enumerate_rooted_trees(
    max_order: usize,
    limits: HopfLimits,
) -> Result<Vec<Vec<RootedTree>>> {
    enumerate_with_budget(max_order, &mut HopfBudget::new(limits))
}

/// Enumerate commutative forest monomials by order, including the empty forest.
pub fn enumerate_forests(max_order: usize, limits: HopfLimits) -> Result<Vec<Vec<Forest>>> {
    let mut budget = HopfBudget::new(limits);
    let trees = enumerate_with_budget(max_order, &mut budget)?;
    let previous: Vec<&RootedTree> = trees.iter().flatten().collect();
    let mut buckets = Vec::new();
    let mut count = 0;
    for order in 0..=max_order {
        let forests = enumerate_multisets(order, &previous, count, &mut budget, Forest::new)?;
        count += forests.len();
        buckets.push(forests);
    }
    Ok(buckets)
}

/// Grossman–Larson product in the symmetry-normalized graded dual of Connes–Kreimer.
/// Graft each left component to a vertex of the right forest or leave it as a new root.
/// The dual pairing on forest basis elements is `δ(F,G) σ(F)`.
pub fn grossman_larson_product(
    left: &Forest,
    right: &Forest,
    limits: HopfLimits,
) -> Result<HopfElement<Forest>> {
    let mut budget = HopfBudget::new(limits);
    check_product_degree(left.order(), right.order(), &budget)?;
    budget.spend(right.order())?;
    let mut at_vertices = vec![Vec::new(); right.order()];
    let mut at_root = Vec::new();
    let mut result = HopfElement::new();
    graft_assignments(
        left.trees(),
        right,
        &mut at_vertices,
        &mut at_root,
        &mut result,
        &mut budget,
    )?;
    Ok(result)
}

pub(crate) fn enumerate_with_budget(
    max_order: usize,
    budget: &mut HopfBudget,
) -> Result<Vec<Vec<RootedTree>>> {
    budget.check_degree(max_order)?;
    let mut buckets = vec![Vec::new()];
    let mut count = 0;
    for order in 1..=max_order {
        let previous: Vec<&RootedTree> = buckets.iter().flatten().collect();
        let trees = enumerate_multisets(order - 1, &previous, count, budget, RootedTree::new)?;
        count += trees.len();
        buckets.push(trees);
    }
    Ok(buckets)
}

fn enumerate_multisets<T: Ord>(
    order: usize,
    previous: &[&RootedTree],
    count: usize,
    budget: &mut HopfBudget,
    build: impl Fn(Vec<RootedTree>) -> T,
) -> Result<Vec<T>> {
    let mut terms = Vec::new();
    RootedTree::visit_multisets(
        order,
        previous,
        &mut Vec::new(),
        &mut |children, remaining| {
            budget.step()?;
            if remaining == 0 {
                let size = count
                    .checked_add(terms.len())
                    .and_then(|n| n.checked_add(1))
                    .ok_or(HopfError::LimitExceeded("terms"))?;
                budget.check_terms(size)?;
                terms.push(build(children.iter().copied().cloned().collect()));
            }
            Ok::<_, HopfError>(())
        },
    )?;
    terms.sort_unstable();
    Ok(terms)
}

fn full_tree_coproduct<N: Clone + Ord, E: Clone + Ord>(
    tree: &Tree<N, E>,
    budget: &mut HopfBudget,
) -> Result<TensorElement<Forest<N, E>>> {
    let mut cuts = tree_cuts(tree, budget)?;
    let tree = Forest::singleton(tree.clone());
    cuts.add_term((tree.clone(), Forest::empty()), BigRational::one());
    cuts.add_term((Forest::empty(), tree), BigRational::one());
    budget.check_terms(cuts.len())?;
    Ok(cuts)
}

fn tree_cuts<N: Clone + Ord, E: Clone + Ord>(
    tree: &Tree<N, E>,
    budget: &mut HopfBudget,
) -> Result<TensorElement<Forest<N, E>>> {
    budget.check_degree(tree.order())?;
    if tree.branches().is_empty() {
        return Ok(TensorElement::new());
    }
    Ok(edge_cuts(tree, budget)?
        .terms()
        .filter(|((p, _), _)| p.order() > 0)
        .map(|((p, r), weight)| ((p.clone(), Forest::singleton(r.clone())), weight.clone()))
        .collect())
}

// Intermediate cuts allow the empty cut and always have a surviving root.
type EdgeCuts<N, E> = HopfElement<(Forest<N, E>, Tree<N, E>)>;

fn edge_cuts<N: Clone + Ord, E: Clone + Ord>(
    tree: &Tree<N, E>,
    budget: &mut HopfBudget,
) -> Result<EdgeCuts<N, E>> {
    budget.step()?;
    budget.check_terms(1)?;
    let root = Tree::with_labels(tree.node().clone(), []);
    let mut partial = EdgeCuts::basis((Forest::empty(), root));
    for (edge, child) in tree.branches() {
        let child_cuts = edge_cuts(child, budget)?;
        let whole_child = Forest::singleton(child.clone());
        let mut extended = EdgeCuts::new();
        for ((pruned, trunk), weight) in partial.terms() {
            budget.step()?;
            extended.add_term(
                (forest_product(pruned, &whole_child), trunk.clone()),
                weight.clone(),
            );
            budget.check_terms(extended.len())?;
            for ((p, r), coefficient) in child_cuts.terms() {
                budget.step()?;
                let retained = trunk
                    .branches()
                    .iter()
                    .cloned()
                    .chain([(edge.clone(), r.clone())]);
                let trunk = Tree::with_labels(trunk.node().clone(), retained);
                extended.add_term((forest_product(pruned, p), trunk), weight * coefficient);
                budget.check_terms(extended.len())?;
            }
        }
        partial = extended;
    }
    Ok(partial)
}

fn forest_tensor_product<N: Clone + Ord, E: Clone + Ord>(
    left: &TensorElement<Forest<N, E>>,
    right: &TensorElement<Forest<N, E>>,
    budget: &mut HopfBudget,
) -> Result<TensorElement<Forest<N, E>>> {
    let mut result = TensorElement::new();
    for ((a, b), x) in left.terms() {
        for ((c, d), y) in right.terms() {
            budget.step()?;
            result.add_term((forest_product(a, c), forest_product(b, d)), x * y);
            budget.check_terms(result.len())?;
        }
    }
    Ok(result)
}

fn forest_product<N: Clone + Ord, E: Clone + Ord>(
    left: &Forest<N, E>,
    right: &Forest<N, E>,
) -> Forest<N, E> {
    Forest::new(left.trees().iter().chain(right.trees()).cloned())
}

fn multiset_symmetry<T: Eq>(items: &[T], symmetry: impl Fn(&T) -> BigInt) -> BigInt {
    items
        .chunk_by(|a, b| a == b)
        .fold(BigInt::one(), |factor, same| {
            let local = symmetry(&same[0]);
            (1..=same.len()).fold(factor, |factor, i| factor * &local * i)
        })
}

fn check_product_degree(left: usize, right: usize, budget: &HopfBudget) -> Result<()> {
    budget.check_degree(
        left.checked_add(right)
            .ok_or(HopfError::LimitExceeded("degree"))?,
    )
}

fn graft_assignments<'a>(
    left: &'a [RootedTree],
    right: &Forest,
    at_vertices: &mut [Vec<&'a RootedTree>],
    at_root: &mut Vec<&'a RootedTree>,
    result: &mut HopfElement<Forest>,
    budget: &mut HopfBudget,
) -> Result<()> {
    budget.step()?;
    let Some((tree, rest)) = left.split_first() else {
        let mut grafts = at_vertices.iter();
        let combined = right
            .trees()
            .iter()
            .map(|tree| graft_tree(tree, &mut grafts))
            .chain(at_root.iter().map(|&tree| tree.clone()));
        result.add_term(Forest::new(combined), BigRational::one());
        return budget.check_terms(result.len());
    };
    for vertex in 0..at_vertices.len() {
        at_vertices[vertex].push(tree);
        graft_assignments(rest, right, at_vertices, at_root, result, budget)?;
        at_vertices[vertex].pop();
    }
    at_root.push(tree);
    graft_assignments(rest, right, at_vertices, at_root, result, budget)?;
    at_root.pop();
    Ok(())
}

fn graft_tree<'a>(
    tree: &RootedTree,
    grafts: &mut impl Iterator<Item = &'a Vec<&'a RootedTree>>,
) -> RootedTree {
    let here = grafts.next().expect("one graft list per right vertex");
    RootedTree::new(
        tree.children()
            .map(|child| graft_tree(child, grafts))
            .chain(here.iter().map(|&tree| tree.clone())),
    )
}
