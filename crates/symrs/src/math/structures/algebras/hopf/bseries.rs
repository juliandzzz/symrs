//! Exact truncated B-series and Runge–Kutta order conditions.
//!
//! The coefficients are elementary weights: a tree `t` contributes
//! `a(t) h^|t| F(t)/σ(t)`, where `σ` is the tree symmetry factor. A series
//! is a character on the Connes–Kreimer forests: it is 1 on the empty
//! forest and multiplicative on its component trees.

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::{PolynomialError, RationalFunction, RationalFunctionError};
use symrs_core::Expr;

use super::core::{GradedConnectedHopf, HopfBudget};
use super::rooted_trees::{ConnesKreimer, Forest, RootedTree, enumerate_with_budget};
use super::{HopfError, HopfLimits, Result};

/// A B-series over the exact rational-function field, through `max_order`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BSeries {
    max_order: usize,
    weights: BTreeMap<RootedTree, RationalFunction>,
}

impl BSeries {
    /// The identity map, with zero weights on all nonempty trees.
    pub fn identity(max_order: usize, limits: HopfLimits) -> Result<Self> {
        HopfBudget::new(limits).check_degree(max_order)?;
        Ok(Self::empty(max_order))
    }

    /// Constructs a series from distinct tree coefficients. Missing weights are zero.
    ///
    /// Inputs are interpreted as formal rational functions; removable poles and
    /// other expression guards are not retained. Trees past `max_order` are rejected.
    pub fn from_coefficients(
        max_order: usize,
        weights: impl IntoIterator<Item = (RootedTree, Expr)>,
        limits: HopfLimits,
    ) -> Result<Self> {
        let mut budget = HopfBudget::new(limits);
        budget.check_degree(max_order)?;
        let mut series = Self::empty(max_order);
        for (tree, coefficient) in weights {
            budget.step()?;
            if tree.order() > max_order {
                return Err(HopfError::Invalid(
                    "B-series coefficient exceeds truncation order",
                ));
            }
            match series.weights.entry(tree) {
                Entry::Vacant(entry) => {
                    entry.insert(rational_coefficient(&coefficient)?);
                }
                Entry::Occupied(_) => {
                    return Err(HopfError::Invalid("duplicate B-series tree coefficient"));
                }
            }
            budget.check_terms(series.weights.len())?;
        }
        series.weights.retain(|_, weight| !weight.is_zero());
        Ok(series)
    }

    /// The formal time-`h` flow of the underlying vector field, with `a(t) = 1/t!`.
    pub fn exact_flow(max_order: usize, limits: HopfLimits) -> Result<Self> {
        let mut budget = HopfBudget::new(limits);
        Self::tabulate(max_order, &mut budget, |tree, _| Ok(exact_weight(tree)))
    }

    /// Largest tree order known in this truncation.
    pub const fn max_order(&self) -> usize {
        self.max_order
    }

    /// Weight on `tree`, including zero. Returns `None` outside the truncation.
    pub fn coefficient(&self, tree: &RootedTree) -> Option<RationalFunction> {
        (tree.order() <= self.max_order).then(|| self.weight(tree))
    }

    /// Nonzero tree weights in canonical tree order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&RootedTree, &RationalFunction)> {
        self.weights.iter()
    }

    /// Forms `self ∘ inner`, applying `inner` first, to the common order.
    ///
    /// With the coproduct ordered as pruned forest ⊗ trunk, this is the
    /// convolution `inner ⋆ self` of the corresponding characters.
    pub fn compose(&self, inner: &Self, limits: HopfLimits) -> Result<Self> {
        inner.convolve(self, limits)
    }

    /// Forms `self ⋆ right` with `self` on the pruned forest and `right` on the trunk.
    pub fn convolve(&self, right: &Self, limits: HopfLimits) -> Result<Self> {
        self.convolve_with_budget(right, &mut HopfBudget::new(limits))
    }

    /// The composition inverse through the same order.
    pub fn inverse(&self, limits: HopfLimits) -> Result<Self> {
        let mut budget = HopfBudget::new(limits);
        let mut inverse = Self::empty(self.max_order);
        for tree in trees_through(self.max_order, &mut budget)? {
            budget.step()?;
            let cross = self.cross_terms(&inverse, &tree, &mut budget)?;
            let weight = -self.weight(&tree).add(&cross).map_err(coefficient_error)?;
            record(&mut inverse.weights, tree, weight, &budget)?;
        }
        Ok(inverse)
    }

    /// Nonzero residuals `a(t) - 1/t!` through the truncation order.
    pub fn order_conditions(
        &self,
        limits: HopfLimits,
    ) -> Result<BTreeMap<RootedTree, RationalFunction>> {
        let mut budget = HopfBudget::new(limits);
        let mut residuals = BTreeMap::new();
        for tree in trees_through(self.max_order, &mut budget)? {
            budget.step()?;
            let residual = self
                .weight(&tree)
                .sub(&exact_weight(&tree))
                .map_err(coefficient_error)?;
            record(&mut residuals, tree, residual, &budget)?;
        }
        Ok(residuals)
    }

    /// Nonzero tree coefficients of the modified vector field `log⋆(self)/h`.
    ///
    /// Each returned weight multiplies `h^(|t|-1) F(t)/σ(t)`. Missing
    /// coefficients through the truncation are zero. The convolution logarithm
    /// is infinitesimal, not a character: it vanishes on the empty forest and
    /// on products of at least two nonempty trees.
    pub fn modified_equation(
        &self,
        limits: HopfLimits,
    ) -> Result<BTreeMap<RootedTree, RationalFunction>> {
        let mut budget = HopfBudget::new(limits);
        let mut powers = BTreeMap::<RootedTree, Vec<RationalFunction>>::new();
        let mut stored_powers = 0usize;
        let mut generator = BTreeMap::new();
        for tree in trees_through(self.max_order, &mut budget)? {
            let order = tree.order();
            let keep_powers = order < self.max_order;
            budget.check_terms(checked_size(stored_powers.checked_add(order))?)?;
            budget.spend(order)?;
            let mut values = vec![RationalFunction::zero(); order];
            values[0] = self.weight(&tree);
            // X = a - ε vanishes on the unit. X ⋆ X^(⋆k) evaluates only
            // nontrivial cuts, and every such trunk of a tree is a singleton.
            self.for_each_weighted_cut(&tree, &mut budget, |trunk, weight, budget| {
                let lower = &powers[trunk];
                budget.spend(lower.len())?;
                for (sum, lower_power) in values[1..].iter_mut().zip(lower) {
                    add_product(sum, &weight, lower_power)?;
                }
                Ok(())
            })?;
            let mut logarithm = RationalFunction::zero();
            for (index, power) in values.iter().enumerate() {
                let sign = if index.is_multiple_of(2) { 1 } else { -1 };
                let scale = RationalFunction::from_rational(BigRational::new(
                    BigInt::from(sign),
                    BigInt::from(index + 1),
                ));
                add_product(&mut logarithm, power, &scale)?;
            }
            if keep_powers {
                powers.insert(tree.clone(), values);
                stored_powers += order;
            }
            record(&mut generator, tree, logarithm, &budget)?;
        }
        Ok(generator)
    }

    /// Nonzero canonical Hamiltonian symplecticity conditions through the truncation.
    ///
    /// For each unordered pair with `|u| + |v| <= max_order`, the residual
    /// is `a(u ∘ v) + a(v ∘ u) - a(u)a(v)`, with `u ∘ v` obtained by
    /// attaching `v` as a new child of the root of `u`.
    /// Pair keys are ordered first by degree, then by canonical tree order.
    pub fn symplectic_conditions(
        &self,
        limits: HopfLimits,
    ) -> Result<BTreeMap<(RootedTree, RootedTree), RationalFunction>> {
        let mut budget = HopfBudget::new(limits);
        let trees: Vec<_> = trees_through(self.max_order, &mut budget)?.collect();
        let mut residuals = BTreeMap::new();
        for (i, u) in trees.iter().enumerate() {
            let remaining = self.max_order - u.order();
            for v in trees[i..].iter().take_while(|v| v.order() <= remaining) {
                budget.step()?;
                let grafts = self
                    .weight(&root_graft(u, v))
                    .add(&self.weight(&root_graft(v, u)))
                    .map_err(coefficient_error)?;
                let product = self
                    .weight(u)
                    .mul(&self.weight(v))
                    .map_err(coefficient_error)?;
                let residual = grafts.sub(&product).map_err(coefficient_error)?;
                record(&mut residuals, (u.clone(), v.clone()), residual, &budget)?;
            }
        }
        Ok(residuals)
    }

    /// Substitutes `h ↦ -h` by negating weights of odd-order trees.
    #[must_use]
    pub fn reverse_step(&self) -> Self {
        let mut reversed = self.clone();
        for (tree, weight) in &mut reversed.weights {
            if !tree.order().is_multiple_of(2) {
                *weight = -&*weight;
            }
        }
        reversed
    }

    /// Nonzero coefficients of `B(-h) ∘ B(h) - id`; empty iff reversible to this order.
    pub fn reversibility_conditions(
        &self,
        limits: HopfLimits,
    ) -> Result<BTreeMap<RootedTree, RationalFunction>> {
        let mut budget = HopfBudget::new(limits);
        budget.check_degree(self.max_order)?;
        budget.check_terms(self.weights.len())?;
        budget.spend(self.weights.len())?;
        Ok(self
            .convolve_with_budget(&self.reverse_step(), &mut budget)?
            .weights)
    }

    fn convolve_with_budget(&self, right: &Self, budget: &mut HopfBudget) -> Result<Self> {
        Self::tabulate(
            self.max_order.min(right.max_order),
            budget,
            |tree, budget| {
                let extremes = self
                    .weight(tree)
                    .add(&right.weight(tree))
                    .map_err(coefficient_error)?;
                let cross = self.cross_terms(right, tree, budget)?;
                extremes.add(&cross).map_err(coefficient_error)
            },
        )
    }

    fn tabulate(
        max_order: usize,
        budget: &mut HopfBudget,
        mut weight: impl FnMut(&RootedTree, &mut HopfBudget) -> Result<RationalFunction>,
    ) -> Result<Self> {
        let mut series = Self::empty(max_order);
        for tree in trees_through(max_order, budget)? {
            budget.step()?;
            let coefficient = weight(&tree, budget)?;
            record(&mut series.weights, tree, coefficient, budget)?;
        }
        Ok(series)
    }

    fn empty(max_order: usize) -> Self {
        Self {
            max_order,
            weights: BTreeMap::new(),
        }
    }

    fn weight(&self, tree: &RootedTree) -> RationalFunction {
        self.weights
            .get(tree)
            .cloned()
            .unwrap_or_else(RationalFunction::zero)
    }

    fn cross_terms(
        &self,
        outer: &Self,
        tree: &RootedTree,
        budget: &mut HopfBudget,
    ) -> Result<RationalFunction> {
        let mut sum = RationalFunction::zero();
        self.for_each_weighted_cut(tree, budget, |trunk, weight, _| {
            if let Some(value) = outer.weights.get(trunk) {
                add_product(&mut sum, &weight, value)?;
            }
            Ok(())
        })?;
        Ok(sum)
    }

    fn for_each_weighted_cut(
        &self,
        tree: &RootedTree,
        budget: &mut HopfBudget,
        mut accumulate: impl FnMut(&RootedTree, RationalFunction, &mut HopfBudget) -> Result<()>,
    ) -> Result<()> {
        let cuts = ConnesKreimer::<(), ()>::new()
            .reduced_coproduct_basis(&Forest::singleton(tree.clone()), budget)?;
        'cuts: for ((pruned, trunk), count) in cuts.terms() {
            let [trunk] = trunk.trees() else {
                unreachable!("a cut of a tree has a singleton trunk");
            };
            let mut weight = RationalFunction::from_rational(count.clone());
            for branch in pruned.trees() {
                budget.step()?;
                let Some(value) = self.weights.get(branch) else {
                    continue 'cuts;
                };
                weight = weight.mul(value).map_err(coefficient_error)?;
            }
            accumulate(trunk, weight, budget)?;
        }
        Ok(())
    }
}

/// An explicit or implicit Runge–Kutta tableau with exact `A` and `b` entries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RungeKuttaTableau {
    a: Vec<Vec<RationalFunction>>,
    b: Vec<RationalFunction>,
}

impl RungeKuttaTableau {
    /// Checks dimensions and converts `A` and `b` from formal rational expressions.
    ///
    /// The tableau has at least one stage. Time nodes are not needed for autonomous
    /// B-series. The field coefficients are formal (source expression guards are not retained).
    pub fn new(a: &[Vec<Expr>], b: &[Expr], limits: HopfLimits) -> Result<Self> {
        Self::from_ab(a, b, &mut HopfBudget::new(limits))
    }

    /// Constructs a tableau with given time nodes, requiring `c = A 1`.
    ///
    /// Nodes are compared in the exact rational-function field. Once verified,
    /// they need not be stored: autonomous tree weights depend only on `A` and `b`.
    pub fn from_tableau(
        a: &[Vec<Expr>],
        b: &[Expr],
        c: &[Expr],
        limits: HopfLimits,
    ) -> Result<Self> {
        if c.len() != b.len() {
            return Err(HopfError::Invalid(
                "Runge–Kutta c must have dimension len(b)",
            ));
        }
        let mut budget = HopfBudget::new(limits);
        let tableau = Self::from_ab(a, b, &mut budget)?;
        for (row, node) in tableau.a.iter().zip(c) {
            budget.step()?;
            budget.spend(row.len())?;
            let row_sum = row.iter().try_fold(RationalFunction::zero(), |sum, term| {
                sum.add(term).map_err(coefficient_error)
            })?;
            if row_sum != rational_coefficient(node)? {
                return Err(HopfError::Invalid(
                    "Runge–Kutta c must equal A times the all-ones vector",
                ));
            }
        }
        Ok(tableau)
    }

    fn from_ab(a: &[Vec<Expr>], b: &[Expr], budget: &mut HopfBudget) -> Result<Self> {
        let stages = b.len();
        if stages == 0 || a.len() != stages || a.iter().any(|row| row.len() != stages) {
            return Err(HopfError::Invalid(
                "Runge–Kutta A must be square with dimension len(b) > 0",
            ));
        }
        let size = checked_size(
            stages
                .checked_mul(stages)
                .and_then(|n| n.checked_add(stages)),
        )?;
        budget.check_terms(size)?;
        budget.spend(size)?;
        let convert = |row: &[Expr]| {
            row.iter()
                .map(rational_coefficient)
                .collect::<Result<Vec<_>>>()
        };
        let a = a.iter().map(|row| convert(row)).collect::<Result<_>>()?;
        let b = convert(b)?;
        Ok(Self { a, b })
    }

    /// Computes the elementary weights `bᵀ V(t)`, where `V(•) = 1`
    /// and `V_i(t) = ∏ (A V(child))_i` over all children of the root.
    pub fn b_series(&self, max_order: usize, limits: HopfLimits) -> Result<BSeries> {
        let mut budget = HopfBudget::new(limits);
        let stages = self.b.len();
        let mut projected = BTreeMap::<RootedTree, Vec<RationalFunction>>::new();
        BSeries::tabulate(max_order, &mut budget, |tree, budget| {
            budget.check_terms(stages)?;
            let mut weights = vec![RationalFunction::one(); stages];
            for child in tree.children() {
                budget.spend(stages)?;
                for (weight, child_weight) in weights.iter_mut().zip(&projected[child]) {
                    *weight = weight.mul(child_weight).map_err(coefficient_error)?;
                }
            }
            let coefficient = dot(&self.b, &weights, budget)?;
            if tree.order() < max_order {
                budget.check_terms(checked_size((projected.len() + 1).checked_mul(stages))?)?;
                let projection = self
                    .a
                    .iter()
                    .map(|row| dot(row, &weights, budget))
                    .collect::<Result<_>>()?;
                projected.insert(tree.clone(), projection);
            }
            Ok(coefficient)
        })
    }

    /// Nonzero tableau residuals `b_i a_ij + b_j a_ji - b_i b_j` for `i <= j`.
    /// Indices are zero-based. Their vanishing guarantees symplecticity.
    pub fn symplectic_conditions(
        &self,
        limits: HopfLimits,
    ) -> Result<BTreeMap<(usize, usize), RationalFunction>> {
        let mut budget = HopfBudget::new(limits);
        let mut residuals = BTreeMap::new();
        for (i, bi) in self.b.iter().enumerate() {
            for (j, bj) in self.b.iter().enumerate().skip(i) {
                budget.step()?;
                let mut residual = RationalFunction::zero();
                add_product(&mut residual, bi, &self.a[i][j])?;
                add_product(&mut residual, bj, &self.a[j][i])?;
                let product = bi.mul(bj).map_err(coefficient_error)?;
                let residual = residual.sub(&product).map_err(coefficient_error)?;
                record(&mut residuals, (i, j), residual, &budget)?;
            }
        }
        Ok(residuals)
    }
}

fn trees_through(
    max_order: usize,
    budget: &mut HopfBudget,
) -> Result<std::iter::Flatten<std::vec::IntoIter<Vec<RootedTree>>>> {
    Ok(enumerate_with_budget(max_order, budget)?
        .into_iter()
        .flatten())
}

fn exact_weight(tree: &RootedTree) -> RationalFunction {
    RationalFunction::from_rational(BigRational::new(BigInt::from(1), tree.tree_factorial()))
}

fn root_graft(root: &RootedTree, branch: &RootedTree) -> RootedTree {
    RootedTree::new(
        root.children()
            .cloned()
            .chain(std::iter::once(branch.clone())),
    )
}

fn rational_coefficient(expr: &Expr) -> Result<RationalFunction> {
    RationalFunction::from_expr_algebraic(expr).map_err(coefficient_error)
}

fn add_product(
    sum: &mut RationalFunction,
    left: &RationalFunction,
    right: &RationalFunction,
) -> Result<()> {
    if !left.is_zero() && !right.is_zero() {
        let term = left.mul(right).map_err(coefficient_error)?;
        *sum = sum.add(&term).map_err(coefficient_error)?;
    }
    Ok(())
}

fn dot(
    left: &[RationalFunction],
    right: &[RationalFunction],
    budget: &mut HopfBudget,
) -> Result<RationalFunction> {
    budget.spend(left.len())?;
    let mut sum = RationalFunction::zero();
    for (left, right) in left.iter().zip(right) {
        add_product(&mut sum, left, right)?;
    }
    Ok(sum)
}

fn record<K: Ord>(
    records: &mut BTreeMap<K, RationalFunction>,
    key: K,
    value: RationalFunction,
    budget: &HopfBudget,
) -> Result<()> {
    if !value.is_zero() {
        records.insert(key, value);
        budget.check_terms(records.len())?;
    }
    Ok(())
}

fn checked_size(size: Option<usize>) -> Result<usize> {
    size.ok_or(HopfError::LimitExceeded("B-series workspace size"))
}

fn coefficient_error(error: RationalFunctionError) -> HopfError {
    match error {
        RationalFunctionError::ExponentOverflow
        | RationalFunctionError::Polynomial(PolynomialError::ExponentOverflow) => {
            HopfError::LimitExceeded("B-series rational-function exponent")
        }
        RationalFunctionError::GcdInvariant(message) => HopfError::Invalid(message),
        _ => HopfError::Invalid("invalid rational-function coefficient in B-series"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tableau_time_nodes_require_exact_row_sums() {
        let q = Expr::symbol("q");
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let a = [
            vec![q.clone(), Expr::add([one.clone(), -q.clone()])],
            vec![q.clone(), -q],
        ];
        let b = [one.clone(), zero.clone()];
        let limits = HopfLimits::default();
        let tableau =
            RungeKuttaTableau::from_tableau(&a, &b, &[one.clone(), zero.clone()], limits).unwrap();
        assert_eq!(tableau, RungeKuttaTableau::new(&a, &b, limits).unwrap());
        assert!(matches!(
            RungeKuttaTableau::from_tableau(&a, &b, &[zero], limits),
            Err(HopfError::Invalid(_))
        ));
        assert!(matches!(
            RungeKuttaTableau::from_tableau(&a, &b, &[one.clone(), one], limits),
            Err(HopfError::Invalid(_))
        ));
    }
}
