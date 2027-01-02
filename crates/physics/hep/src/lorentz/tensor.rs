//! Abstract-index tensors with projected metrics, momentum, and 4D antisymmetry.
//!
//! A TensorExpr is a sum of TensorTerms. Each term is a scalar coefficient times a
//! commutative product of tensor factors. Contraction is a terminating rewrite
//! system over the factor list followed by deterministic alpha-renaming of dummy
//! indices, which makes algebraically equal tensor terms combine.

use std::collections::{BTreeMap, BTreeSet};

use symrs_core::{Expr, Symbol};
use thiserror::Error;

use crate::index::{Dimensions, Index, IndexPosition, IndexSpace};
use crate::kinematics::{Momentum, dot};

/// Errors raised by tensor construction and contraction.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TensorError {
    /// The caller cancelled this operation or reached its deadline.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// Insufficient capacity to store a tensor expansion.
    #[error("cannot allocate tensor expansion")]
    Allocation,
    /// A metric factor was built from non-Lorentz indices.
    #[error("a metric tensor requires Lorentz indices, found {0}")]
    MetricSpace(IndexSpace),
    /// A metric factor was built from indices with different positions.
    #[error("metric indices must have the same position")]
    MetricPosition,
    /// A Kronecker delta was built from indices with equal positions.
    #[error("a Kronecker delta requires one upper and one lower index")]
    DeltaPosition,
    /// A Kronecker delta was built from different index spaces.
    #[error("Kronecker delta indices must live in the same space")]
    DeltaSpace,
    /// A Levi-Civita tensor was built from non-Lorentz indices.
    #[error("a Levi-Civita tensor requires Lorentz indices, found {0}")]
    LeviCivitaSpace(IndexSpace),
}

/// A single tensor factor.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TensorFactor {
    /// A symmetric metric factor g with two indices of equal position.
    Metric {
        /// The first metric index.
        left: Index,
        /// The second metric index.
        right: Index,
    },
    /// A Kronecker delta with one upper and one lower index.
    Delta {
        /// The upper index.
        upper: Index,
        /// The lower index.
        lower: Index,
    },
    /// A momentum carrying one Lorentz index, written p^mu or p_mu.
    Momentum {
        /// The momentum.
        momentum: Momentum,
        /// The carried Lorentz index.
        index: Index,
    },
    /// A generic tensor with named free indices.
    Tensor {
        /// The tensor name.
        name: Symbol,
        /// The ordered index slots.
        indices: Vec<Index>,
    },
    /// The physical Levi-Civita tensor, with `ε^{0123} = +1` in signature `(+---)`.
    LeviCivita([Index; 4]),
    /// A metric restricted to a Lorentz sector, with ambient or subspace endpoints.
    ProjectedMetric {
        /// The sector onto which the metric projects.
        space: IndexSpace,
        /// The first index.
        left: Index,
        /// The second index.
        right: Index,
    },
    /// A momentum restricted to a Lorentz sector, carrying an ambient index.
    ProjectedMomentum {
        /// The sector onto which the momentum projects.
        space: IndexSpace,
        /// The momentum.
        momentum: Momentum,
        /// The carried index.
        index: Index,
    },
}

impl TensorFactor {
    /// Returns the indices of this factor in slot order.
    pub fn indices(&self) -> Vec<&Index> {
        match self {
            Self::Metric { left, right } | Self::ProjectedMetric { left, right, .. } => {
                vec![left, right]
            }
            Self::Delta { upper, lower } => vec![upper, lower],
            Self::Momentum { index, .. } | Self::ProjectedMomentum { index, .. } => vec![index],
            Self::Tensor { indices, .. } => indices.iter().collect(),
            Self::LeviCivita(indices) => indices.iter().collect(),
        }
    }

    fn contains(&self, needle: &Index) -> bool {
        self.indices().into_iter().any(|index| index == needle)
    }

    fn map_indices(&mut self, mut map: impl FnMut(&mut Index)) {
        match self {
            Self::Metric { left, right } | Self::ProjectedMetric { left, right, .. } => {
                map(left);
                map(right);
            }
            Self::Delta { upper, lower } => {
                map(upper);
                map(lower);
            }
            Self::Momentum { index, .. } | Self::ProjectedMomentum { index, .. } => map(index),
            Self::Tensor { indices, .. } => indices.iter_mut().for_each(map),
            Self::LeviCivita(indices) => indices.iter_mut().for_each(map),
        }
    }

    fn metric_data(&self) -> Option<(IndexSpace, &Index, &Index)> {
        match self {
            Self::ProjectedMetric { space, left, right } => Some((*space, left, right)),
            Self::Metric { left, right }
            | Self::Delta {
                upper: left,
                lower: right,
            } => Some((left.space().intersection(right.space())?, left, right)),
            _ => None,
        }
    }

    fn momentum_data(&self) -> Option<(IndexSpace, &Momentum, &Index)> {
        match self {
            Self::Momentum { momentum, index } => Some((index.space(), momentum, index)),
            Self::ProjectedMomentum {
                space,
                momentum,
                index,
            } => Some((*space, momentum, index)),
            _ => None,
        }
    }

    fn display_key(&self, dummies: &BTreeSet<(IndexSpace, Symbol)>) -> String {
        let index_key = |index: &Index| -> String {
            if dummies.contains(&(index.space(), index.label().clone())) {
                format!("@{}", position_code(index.position()))
            } else {
                format!(
                    "{}:{}:{}",
                    index.space().name(),
                    index.label().name(),
                    position_code(index.position())
                )
            }
        };
        match self {
            Self::Metric { left, right } => format!("M({},{})", index_key(left), index_key(right)),
            Self::ProjectedMetric { space, left, right } => {
                format!("M:{space}({},{})", index_key(left), index_key(right))
            }
            Self::Delta { upper, lower } => format!("D({},{})", index_key(upper), index_key(lower)),
            Self::Momentum { momentum, index } => {
                format!("P({},{})", momentum.name(), index_key(index))
            }
            Self::ProjectedMomentum {
                space,
                momentum,
                index,
            } => format!("P:{space}({},{})", momentum.name(), index_key(index)),
            Self::LeviCivita(indices) => format!(
                "E({})",
                indices.iter().map(index_key).collect::<Vec<_>>().join(",")
            ),
            Self::Tensor { name, indices } => {
                let slots: Vec<String> = indices.iter().map(index_key).collect();
                format!("T({};{})", name.name(), slots.join(","))
            }
        }
    }
}

fn position_code(position: IndexPosition) -> &'static str {
    match position {
        IndexPosition::Upper => "u",
        IndexPosition::Lower => "d",
    }
}

/// A scalar coefficient times a product of tensor factors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorTerm {
    coefficient: Expr,
    factors: Vec<TensorFactor>,
}

impl TensorTerm {
    /// Creates an unreduced tensor term.
    pub fn new(coefficient: Expr, factors: Vec<TensorFactor>) -> Self {
        Self {
            coefficient,
            factors,
        }
    }

    /// Returns the scalar coefficient.
    pub fn coefficient(&self) -> &Expr {
        &self.coefficient
    }

    /// Returns the tensor factors.
    pub fn factors(&self) -> &[TensorFactor] {
        &self.factors
    }

    /// Returns the free (uncontracted) indices of this term.
    pub fn free_indices(&self) -> Vec<Index> {
        let mut counts: BTreeMap<(IndexSpace, Symbol), usize> = BTreeMap::new();
        for factor in &self.factors {
            for index in factor.indices() {
                *counts
                    .entry((index.space(), index.label().clone()))
                    .or_insert(0) += 1;
            }
        }
        let mut seen = BTreeSet::new();
        let mut free = Vec::new();
        for factor in &self.factors {
            for index in factor.indices() {
                let key = (index.space(), index.label().clone());
                if counts.get(&key) == Some(&1) && seen.insert(key) {
                    free.push(index.clone());
                }
            }
        }
        free
    }

    fn simplify(&mut self, dimensions: &Dimensions) -> Result<(), TensorError> {
        if !self.normalize_factors(dimensions)? {
            self.coefficient = Expr::integer(0);
            return Ok(());
        }
        while self.reduce_metric(dimensions) || self.reduce_momentum_pair(dimensions) {
            if self.coefficient == Expr::integer(0) {
                return Ok(());
            }
        }
        if !self.order_epsilon_slots() {
            self.coefficient = Expr::integer(0);
            return Ok(());
        }
        self.canonicalize_dummies();
        self.project_epsilon_momenta();
        for factor in &mut self.factors {
            if let Some((space, left, right)) = factor.metric_data() {
                *factor = metric_factor(space, left.clone(), right.clone())
                    .expect("compatible metric indices");
            }
        }
        self.factors.sort();
        Ok(())
    }

    fn normalize_factors(&mut self, dimensions: &Dimensions) -> Result<bool, TensorError> {
        let four_dim = *dimensions.lorentz() == crate::index::Dimension::exact(4);
        for factor in &mut self.factors {
            if four_dim
                && factor
                    .indices()
                    .iter()
                    .any(|i| i.space() == IndexSpace::LorentzEps)
            {
                return Ok(false);
            }
            let normalized = match factor {
                TensorFactor::Metric { left, right } => {
                    require_lorentz(left, right)?;
                    metric_factor(IndexSpace::Lorentz, left.clone(), right.clone())
                }
                TensorFactor::ProjectedMetric { space, left, right } => {
                    require_lorentz(left, right)?;
                    metric_factor(
                        collapse_sector(*space, four_dim),
                        left.clone(),
                        right.clone(),
                    )
                    .filter(|_| !four_dim || *space != IndexSpace::LorentzEps)
                }
                TensorFactor::Delta { upper, lower } => {
                    if !upper.space().is_lorentz() || !lower.space().is_lorentz() {
                        if upper.space() != lower.space() {
                            return Err(TensorError::DeltaSpace);
                        }
                        continue;
                    }
                    metric_factor(IndexSpace::Lorentz, upper.clone(), lower.clone())
                }
                TensorFactor::ProjectedMomentum {
                    space,
                    momentum,
                    index,
                } => momentum_factor(
                    collapse_sector(*space, four_dim),
                    momentum.clone(),
                    index.clone(),
                )
                .filter(|_| !four_dim || *space != IndexSpace::LorentzEps),
                TensorFactor::LeviCivita(indices) => {
                    if !valid_epsilon(indices)? {
                        return Ok(false);
                    }
                    continue;
                }
                TensorFactor::Momentum { .. } | TensorFactor::Tensor { .. } => continue,
            };
            let Some(normalized) = normalized else {
                return Ok(false);
            };
            *factor = normalized;
        }
        Ok(true)
    }

    fn reduce_metric(&mut self, dimensions: &Dimensions) -> bool {
        for (position, factor) in self.factors.iter().enumerate() {
            let Some((space, left, right)) = factor.metric_data() else {
                continue;
            };
            let (left, right) = (left.clone(), right.clone());
            if left.same_leg(&right) {
                self.coefficient =
                    Expr::mul([self.coefficient.clone(), dimensions.dimension(space)]);
                self.factors.remove(position);
                return true;
            }
            for (bound, free) in [(&left, &right), (&right, &left)] {
                let target = bound.flipped();
                for (other, factor) in self.factors.iter().enumerate() {
                    if other == position || !factor.contains(&target) {
                        continue;
                    }
                    let replacement = if let Some((sector, a, b)) = factor.metric_data() {
                        let unshared = if *a == target { b } else { a };
                        space.intersection(sector).and_then(|sector| {
                            metric_factor(sector, free.clone(), unshared.clone())
                        })
                    } else if let Some((sector, momentum, _)) = factor.momentum_data() {
                        space.intersection(sector).and_then(|sector| {
                            momentum_factor(sector, momentum.clone(), free.clone())
                        })
                    } else if matches!(factor, TensorFactor::LeviCivita(_)) {
                        space
                            .intersection(IndexSpace::Lorentz4)
                            .map(|_| substitute(factor, &target, free))
                    } else if space == free.space() {
                        Some(substitute(factor, &target, free))
                    } else {
                        continue;
                    };
                    if let Some(replacement) = replacement {
                        self.factors[other] = replacement;
                        self.factors.remove(position);
                    } else {
                        self.coefficient = Expr::integer(0);
                    }
                    return true;
                }
            }
        }
        false
    }

    fn reduce_momentum_pair(&mut self, dimensions: &Dimensions) -> bool {
        for (first, factor) in self.factors.iter().enumerate() {
            let Some((left_space, left, index)) = factor.momentum_data() else {
                continue;
            };
            for (second, factor) in self.factors.iter().enumerate().skip(first + 1) {
                let Some((right_space, right, other)) = factor.momentum_data() else {
                    continue;
                };
                if *other == index.flipped() {
                    let coefficient = left_space.intersection(right_space).map_or_else(
                        || Expr::integer(0),
                        |space| projected_dot_in(space, left, right, dimensions),
                    );
                    self.coefficient = Expr::mul([self.coefficient.clone(), coefficient]);
                    self.factors.remove(second);
                    self.factors.remove(first);
                    return true;
                }
            }
        }
        false
    }

    fn order_epsilon_slots(&mut self) -> bool {
        let momentum_slots: BTreeMap<_, _> = self
            .factors
            .iter()
            .filter_map(|factor| {
                factor
                    .momentum_data()
                    .map(|(space, p, index)| (index.flipped(), (space, p.clone())))
            })
            .collect();
        for factor in &mut self.factors {
            if let TensorFactor::LeviCivita(indices) = factor {
                if epsilon_repeats(indices) {
                    return false;
                }
                let mut momenta = BTreeSet::new();
                for index in &*indices {
                    if let Some((space, momentum)) = momentum_slots.get(index)
                        && (*space == IndexSpace::LorentzEps || !momenta.insert(momentum))
                    {
                        return false;
                    }
                }
                let sign = sort_with_sign(indices, |index| {
                    (
                        momentum_slots.get(index).map(|(_, p)| p.clone()),
                        index.clone(),
                    )
                });
                self.coefficient = Expr::mul([self.coefficient.clone(), Expr::integer(sign)]);
            }
        }
        true
    }

    fn project_epsilon_momenta(&mut self) {
        let epsilon_indices: BTreeSet<_> = self
            .factors
            .iter()
            .filter_map(|factor| match factor {
                TensorFactor::LeviCivita(indices) => Some(indices),
                _ => None,
            })
            .flatten()
            .cloned()
            .collect();
        if epsilon_indices.is_empty() {
            return;
        }
        let mut projected = BTreeSet::new();
        for factor in &mut self.factors {
            if let Some((_, momentum, index)) = factor.momentum_data() {
                let epsilon_index = index.flipped();
                if epsilon_indices.contains(&epsilon_index) {
                    projected.insert(epsilon_index);
                    *factor = TensorFactor::Momentum {
                        momentum: momentum.clone(),
                        index: Index::down(IndexSpace::Lorentz4, index.label().name()),
                    };
                }
            }
        }
        for factor in &mut self.factors {
            if let TensorFactor::LeviCivita(indices) = factor {
                for index in indices {
                    if projected.contains(index) {
                        *index = Index::up(IndexSpace::Lorentz4, index.label().name());
                    }
                }
            }
        }
    }

    fn canonicalize_dummies(&mut self) {
        let occurrences = index_occurrences(&self.factors);
        let dummies = occurrences
            .iter()
            .filter(|(_, positions)| **positions == [1, 1])
            .map(|(key, _)| key.clone())
            .collect::<BTreeSet<_>>();
        if dummies.is_empty() {
            return;
        }
        let mut occupied = occurrences
            .into_iter()
            .filter(|(key, _)| !dummies.contains(key))
            .map(|((_, name), _)| name)
            .collect::<BTreeSet<_>>();
        self.factors
            .sort_by_key(|factor| factor.display_key(&dummies));
        let mut names = BTreeMap::new();
        let mut next = 0;
        for factor in &mut self.factors {
            factor.map_indices(|index| {
                let key = (index.space(), index.label().clone());
                if dummies.contains(&key) {
                    let name = names.entry(key).or_insert_with(|| {
                        loop {
                            let candidate = Symbol::new(format!("_d{next}"));
                            next += 1;
                            if occupied.insert(candidate.clone()) {
                                break candidate;
                            }
                        }
                    });
                    *index = Index::new(index.space(), name.name(), index.position());
                }
            });
        }
    }
}

/// A sum of tensor terms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TensorExpr {
    terms: Vec<TensorTerm>,
}

impl TensorExpr {
    /// Creates the zero tensor.
    pub fn zero() -> Self {
        Self { terms: Vec::new() }
    }

    /// Creates the identity tensor (scalar one).
    pub fn one() -> Self {
        Self::scalar(Expr::integer(1))
    }

    /// Creates a scalar tensor expression.
    pub fn scalar(coefficient: Expr) -> Self {
        Self {
            terms: vec![TensorTerm::new(coefficient, Vec::new())],
        }
    }

    /// Creates a symmetric metric on two Lorentz indices of equal variance.
    /// A subspace endpoint restricts the metric to that sector.
    pub fn metric(left: Index, right: Index) -> Result<Self, TensorError> {
        require_lorentz(&left, &right)?;
        if left.position() != right.position() {
            return Err(TensorError::MetricPosition);
        }
        Ok(Self::from_factor(metric_factor(
            IndexSpace::Lorentz,
            left,
            right,
        )))
    }

    /// Creates a Lorentz metric with explicit sector support, in either variance.
    /// `Lorentz` is the full metric, the sum of `Lorentz4` and `LorentzEps`.
    /// An endpoint orthogonal to the requested sector makes the result zero.
    pub fn projected_metric(
        space: IndexSpace,
        left: Index,
        right: Index,
    ) -> Result<Self, TensorError> {
        require_lorentz(&left, &right)?;
        if !space.is_lorentz() {
            return Err(TensorError::MetricSpace(space));
        }
        Ok(Self::from_factor(metric_factor(space, left, right)))
    }

    /// Creates a Kronecker delta, or a Lorentz projector for mixed Lorentz sectors.
    pub fn delta(upper: Index, lower: Index) -> Result<Self, TensorError> {
        if upper.position() != IndexPosition::Upper || lower.position() != IndexPosition::Lower {
            return Err(TensorError::DeltaPosition);
        }
        if upper.space().is_lorentz() && lower.space().is_lorentz() {
            return Self::projected_metric(IndexSpace::Lorentz, upper, lower);
        }
        if upper.space() != lower.space() {
            return Err(TensorError::DeltaSpace);
        }
        Ok(Self::from_factor(Some(TensorFactor::Delta {
            upper,
            lower,
        })))
    }

    /// Creates a momentum factor `p^μ` or `p_μ`.
    pub fn momentum(momentum: Momentum, index: Index) -> Self {
        Self::from_factor(Some(TensorFactor::Momentum { momentum, index }))
    }

    /// Creates a projected momentum without changing the type of its exposed index.
    pub fn projected_momentum(
        space: IndexSpace,
        momentum: Momentum,
        index: Index,
    ) -> Result<Self, TensorError> {
        for space in [space, index.space()] {
            if !space.is_lorentz() {
                return Err(TensorError::MetricSpace(space));
            }
        }
        Ok(Self::from_factor(momentum_factor(space, momentum, index)))
    }

    /// Creates the physical Levi-Civita tensor. In signature `(+---)`,
    /// `ε^{0123} = +1` and `ε_{0123} = -1`. Non-Lorentz slots are an error;
    /// an evanescent slot or a repeated abstract index gives zero.
    pub fn levi_civita(mut indices: [Index; 4]) -> Result<Self, TensorError> {
        if !valid_epsilon(&indices)? {
            return Ok(Self::zero());
        }
        let sign = sort_with_sign(&mut indices, Index::clone);
        Ok(Self::from_term(TensorTerm::new(
            Expr::integer(sign),
            vec![TensorFactor::LeviCivita(indices)],
        )))
    }

    /// Contracts the physical Levi-Civita tensor slotwise with four momenta.
    pub fn levi_civita_momenta(momenta: [Momentum; 4]) -> Self {
        let mut signed_order = momenta;
        let sign = sort_with_sign(&mut signed_order, Momentum::clone);
        if signed_order.windows(2).any(|p| p[0] == p[1]) {
            return Self::zero();
        }
        let indices = std::array::from_fn(|i| Index::up(IndexSpace::Lorentz4, format!("_d{i}")));
        let mut factors = signed_order
            .into_iter()
            .zip(&indices)
            .map(|(momentum, index)| TensorFactor::Momentum {
                momentum,
                index: index.flipped(),
            })
            .collect::<Vec<_>>();
        factors.push(TensorFactor::LeviCivita(indices));
        Self::from_term(TensorTerm::new(Expr::integer(sign), factors))
    }

    /// Rewrites `g₄(a, x) ε(b,c,d,e)` as four terms by antisymmetrizing
    /// over `[a,b,c,d,e]`. This is the 4D Schouten identity; `x` is not
    /// antisymmetrized. The result is not automatically expanded by `contract`.
    pub fn schouten(indices: [Index; 5], spectator: Index) -> Result<Self, TensorError> {
        let mut result = Self::zero();
        for i in 1..5 {
            let epsilon = Self::levi_civita(std::array::from_fn(|j| {
                indices[j + usize::from(j >= i)].clone()
            }))?;
            let metric = Self::projected_metric(
                IndexSpace::Lorentz4,
                indices[i].clone(),
                spectator.clone(),
            )?;
            result = result.add(&epsilon.mul(&metric).scale(Expr::integer(if i % 2 == 1 {
                1
            } else {
                -1
            })));
        }
        Ok(result)
    }

    fn from_factor(factor: Option<TensorFactor>) -> Self {
        factor.map_or_else(Self::zero, |factor| {
            Self::from_term(TensorTerm::new(Expr::integer(1), vec![factor]))
        })
    }

    /// Creates a generic tensor factor.
    pub fn tensor(name: impl AsRef<str>, indices: Vec<Index>) -> Self {
        Self {
            terms: vec![TensorTerm::new(
                Expr::integer(1),
                vec![TensorFactor::Tensor {
                    name: Symbol::new(name),
                    indices,
                }],
            )],
        }
    }

    /// Creates an expression from a single unreduced term.
    pub fn from_term(term: TensorTerm) -> Self {
        Self { terms: vec![term] }
    }

    /// Returns the terms.
    pub fn terms(&self) -> &[TensorTerm] {
        &self.terms
    }

    /// Returns whether this expression is structurally zero.
    pub fn is_zero(&self) -> bool {
        self.terms
            .iter()
            .all(|term| *term.coefficient() == Expr::integer(0))
    }

    pub(crate) fn push_product<'a>(
        &mut self,
        coefficient: Expr,
        terms: impl DoubleEndedIterator<Item = &'a TensorTerm>,
    ) -> Result<(), TensorError> {
        self.terms
            .try_reserve(1)
            .map_err(|_| TensorError::Allocation)?;
        let count = terms
            .size_hint()
            .0
            .checked_add(1)
            .ok_or(TensorError::Allocation)?;
        let mut coefficients = Vec::new();
        coefficients
            .try_reserve_exact(count)
            .map_err(|_| TensorError::Allocation)?;
        coefficients.push(coefficient);
        let mut factors = Vec::new();
        for term in terms.rev() {
            coefficients.push(term.coefficient.clone());
            if !term.factors.is_empty() {
                factors = multiply_factors(&term.factors, &factors);
            }
        }
        self.terms
            .push(TensorTerm::new(Expr::mul(coefficients), factors));
        Ok(())
    }

    /// Adds two expressions.
    pub fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        terms.extend(other.terms.clone());
        Self { terms }
    }

    /// Multiplies two expressions, distributing over sums.
    pub fn mul(&self, other: &Self) -> Self {
        let mut terms = Vec::with_capacity(self.terms.len() * other.terms.len());
        for left in &self.terms {
            for right in &other.terms {
                let factors = multiply_factors(&left.factors, &right.factors);
                terms.push(TensorTerm::new(
                    Expr::mul([left.coefficient.clone(), right.coefficient.clone()]),
                    factors,
                ));
            }
        }
        Self { terms }
    }

    /// Multiplies every term by a scalar coefficient.
    pub fn scale(&self, coefficient: Expr) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|term| {
                    TensorTerm::new(
                        Expr::mul([term.coefficient.clone(), coefficient.clone()]),
                        term.factors.clone(),
                    )
                })
                .collect(),
        }
    }

    /// Reduces contractions, including products of two 4D Levi-Civita tensors.
    pub fn contract(&self, dimensions: &Dimensions) -> Result<Self, TensorError> {
        symrs_core::check_cancelled()?;
        self.clone().into_contracted(dimensions)
    }

    pub(crate) fn into_contracted(self, dimensions: &Dimensions) -> Result<Self, TensorError> {
        let mut grouped = BTreeMap::<_, Vec<Expr>>::new();
        let mut work = self.terms;
        while let Some(mut term) = work.pop() {
            symrs_core::check_cancelled()?;
            term.simplify(dimensions)?;
            if term.coefficient == Expr::integer(0) {
                continue;
            }
            if let Some(expanded) = expand_epsilon_pair(&mut term) {
                work.extend(expanded);
            } else {
                let terms = grouped.entry(term.factors).or_default();
                terms.try_reserve(1).map_err(|_| TensorError::Allocation)?;
                terms.push(term.coefficient);
            }
        }
        // N-ary addition normalizes each coefficient once, even when every
        // contraction in a large Wick expansion yields the same scalar key.
        let mut combined = grouped
            .into_iter()
            .map(|(factors, terms)| {
                let coefficient = match terms.as_slice() {
                    [only] => only.clone(),
                    _ => Expr::add(terms),
                };
                (factors, coefficient)
            })
            .collect();
        combine_projectors(&mut combined);
        let terms = combined
            .into_iter()
            .filter_map(|(factors, coefficient)| {
                (coefficient != Expr::integer(0)).then_some(TensorTerm::new(coefficient, factors))
            })
            .collect();
        Ok(Self { terms })
    }

    /// Returns the scalar expression if every index is paired with opposite variance.
    pub fn scalar_value(&self) -> Option<Expr> {
        self.terms
            .iter()
            .filter(|term| term.coefficient != Expr::integer(0))
            .all(|term| {
                index_occurrences(&term.factors)
                    .values()
                    .all(|count| *count == [1, 1])
            })
            .then(|| self.to_expr())
    }

    /// Renders the tensor expression as a scalar expression with named factors.
    pub fn to_expr(&self) -> Expr {
        if let [term] = self.terms.as_slice()
            && term.factors.is_empty()
        {
            return term.coefficient.clone();
        }
        self.terms
            .iter()
            .map(|term| {
                std::iter::once(term.coefficient.clone())
                    .chain(term.factors.iter().map(factor_to_expr))
                    .product::<Expr>()
            })
            .sum()
    }
}

impl std::fmt::Display for TensorExpr {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.to_expr())
    }
}

fn multiply_factors(left: &[TensorFactor], right: &[TensorFactor]) -> Vec<TensorFactor> {
    if left.is_empty() || right.is_empty() {
        return left.iter().chain(right).cloned().collect();
    }
    let left_names = index_occurrences(left);
    let right_names = index_occurrences(right);
    let mut factors = Vec::with_capacity(left.len() + right.len());
    let mut occupied = left_names
        .keys()
        .chain(right_names.keys())
        .map(|(_, label)| label.clone())
        .collect::<BTreeSet<_>>();
    let mut next = 0;
    for (part, own, other) in [
        (left, &left_names, &right_names),
        (right, &right_names, &left_names),
    ] {
        let mut renamed = BTreeMap::new();
        for (key, positions) in own {
            if *positions == [1, 1] && other.contains_key(key) {
                let label = loop {
                    let label = Symbol::new(format!("_d{next}"));
                    next += 1;
                    if occupied.insert(label.clone()) {
                        break label;
                    }
                };
                renamed.insert(key, label);
            }
        }
        for mut factor in part.iter().cloned() {
            factor.map_indices(|index| {
                if let Some(label) = renamed.get(&(index.space(), index.label().clone())) {
                    *index = Index::new(index.space(), label.name(), index.position());
                }
            });
            factors.push(factor);
        }
    }
    factors
}

fn index_occurrences(factors: &[TensorFactor]) -> BTreeMap<(IndexSpace, Symbol), [usize; 2]> {
    let mut occurrences = BTreeMap::<_, [usize; 2]>::new();
    for index in factors.iter().flat_map(TensorFactor::indices) {
        let counts = occurrences
            .entry((index.space(), index.label().clone()))
            .or_default();
        counts[usize::from(index.position() == IndexPosition::Lower)] += 1;
    }
    occurrences
}

fn expand_epsilon_pair(term: &mut TensorTerm) -> Option<Vec<TensorTerm>> {
    let mut epsilons = term.factors.iter().enumerate().filter_map(|(i, factor)| {
        if let TensorFactor::LeviCivita(slots) = factor {
            Some((i, slots.clone()))
        } else {
            None
        }
    });
    let (a, mut left) = epsilons.next()?;
    let (b, mut right) = epsilons.next()?;
    term.factors.remove(b);
    term.factors.remove(a);
    let mut contracted = 0;
    // The volume form has negative squared norm in signature (+---).
    let mut sign = -1;
    for i in 0..4 {
        if let Some(j) = (contracted..4).find(|j| right[*j] == left[i].flipped()) {
            if (i + j) % 2 == 1 {
                sign = -sign;
            }
            left[contracted..=i].rotate_right(1);
            right[contracted..=j].rotate_right(1);
            contracted += 1;
        }
    }
    let coefficient = Expr::mul([
        term.coefficient.clone(),
        Expr::integer(sign * [1, 1, 2, 6, 24][contracted]),
    ]);
    let mut terms = Vec::new();
    determinant(
        &left[contracted..],
        &mut right[contracted..],
        &coefficient,
        &mut term.factors,
        &mut terms,
    );
    Some(terms)
}

fn determinant(
    rows: &[Index],
    columns: &mut [Index],
    coefficient: &Expr,
    factors: &mut Vec<TensorFactor>,
    terms: &mut Vec<TensorTerm>,
) {
    let Some((first, rest)) = rows.split_first() else {
        terms.push(TensorTerm::new(coefficient.clone(), factors.clone()));
        return;
    };
    for i in 0..columns.len() {
        let Some(metric) = metric_factor(IndexSpace::Lorentz4, first.clone(), columns[i].clone())
        else {
            continue;
        };
        factors.push(metric);
        columns.swap(0, i);
        let signed = if i == 0 {
            coefficient.clone()
        } else {
            Expr::mul([Expr::integer(-1), coefficient.clone()])
        };
        determinant(rest, &mut columns[1..], &signed, factors, terms);
        columns.swap(0, i);
        factors.pop();
    }
}

fn combine_projectors(terms: &mut BTreeMap<Vec<TensorFactor>, Expr>) {
    while let Some((barred, hatted, full)) = terms.iter().find_map(|(factors, coefficient)| {
        if *coefficient == Expr::integer(0) {
            return None;
        }
        factors.iter().enumerate().find_map(|(i, factor)| {
            let TensorFactor::ProjectedMetric {
                space: IndexSpace::Lorentz4,
                left,
                right,
            } = factor
            else {
                return None;
            };
            let mut hatted = factors.clone();
            hatted[i] = metric_factor(IndexSpace::LorentzEps, left.clone(), right.clone())?;
            hatted.sort();
            if terms.get(&hatted) != Some(coefficient) {
                return None;
            }
            let mut full = factors.clone();
            full[i] = metric_factor(IndexSpace::Lorentz, left.clone(), right.clone())?;
            full.sort();
            Some((factors.clone(), hatted, full))
        })
    }) {
        let coefficient = terms.remove(&barred).expect("matched projector term");
        terms.remove(&hatted);
        terms
            .entry(full)
            .and_modify(|previous| *previous += &coefficient)
            .or_insert(coefficient);
    }
}

fn metric_factor(space: IndexSpace, mut left: Index, mut right: Index) -> Option<TensorFactor> {
    let implied = left.space().intersection(right.space())?;
    let space = implied.intersection(space)?;
    if left.position() != right.position() {
        if left.position() == IndexPosition::Lower {
            std::mem::swap(&mut left, &mut right);
        }
        if space == implied {
            return Some(TensorFactor::Delta {
                upper: left,
                lower: right,
            });
        }
    } else {
        if left > right {
            std::mem::swap(&mut left, &mut right);
        }
        if space == implied {
            return Some(TensorFactor::Metric { left, right });
        }
    }
    Some(TensorFactor::ProjectedMetric { space, left, right })
}

fn momentum_factor(space: IndexSpace, momentum: Momentum, index: Index) -> Option<TensorFactor> {
    let space = index.space().intersection(space)?;
    Some(if space == index.space() {
        TensorFactor::Momentum { momentum, index }
    } else {
        TensorFactor::ProjectedMomentum {
            space,
            momentum,
            index,
        }
    })
}

pub(crate) fn projected_dot_in(
    space: IndexSpace,
    left: &Momentum,
    right: &Momentum,
    dimensions: &Dimensions,
) -> Expr {
    let space = collapse_sector(
        space,
        *dimensions.lorentz() == crate::index::Dimension::exact(4),
    );
    let head = match space {
        IndexSpace::Lorentz => return dot(left, right),
        IndexSpace::Lorentz4 => "dot4",
        IndexSpace::LorentzEps if dimensions.dimension(space) == Expr::integer(0) => {
            return Expr::integer(0);
        }
        IndexSpace::LorentzEps => "dotEps",
        _ => return dot(left, right),
    };
    let [first, second] = if left <= right {
        [left, right]
    } else {
        [right, left]
    };
    Expr::apply(head, [first.to_expr(), second.to_expr()])
}

fn collapse_sector(space: IndexSpace, four_dim: bool) -> IndexSpace {
    if four_dim && space == IndexSpace::Lorentz4 {
        IndexSpace::Lorentz
    } else {
        space
    }
}

fn substitute(factor: &TensorFactor, from: &Index, to: &Index) -> TensorFactor {
    let mut factor = factor.clone();
    factor.map_indices(|index| {
        if index == from {
            *index = to.clone();
        }
    });
    factor
}

fn require_lorentz(left: &Index, right: &Index) -> Result<(), TensorError> {
    for index in [left, right] {
        if !index.space().is_lorentz() {
            return Err(TensorError::MetricSpace(index.space()));
        }
    }
    Ok(())
}

fn valid_epsilon(indices: &[Index; 4]) -> Result<bool, TensorError> {
    for index in indices {
        if !index.space().is_lorentz() {
            return Err(TensorError::LeviCivitaSpace(index.space()));
        }
    }
    Ok(!epsilon_repeats(indices))
}

fn epsilon_repeats(indices: &[Index; 4]) -> bool {
    indices.iter().enumerate().any(|(i, slot)| {
        slot.space() == IndexSpace::LorentzEps
            || indices[..i].iter().any(|prior| prior.same_leg(slot))
    })
}

fn sort_with_sign<T, K: Ord>(slots: &mut [T], key: impl Fn(&T) -> K) -> i32 {
    let mut sign = 1;
    for i in 1..slots.len() {
        let mut j = i;
        while j > 0 && key(&slots[j - 1]) > key(&slots[j]) {
            slots.swap(j - 1, j);
            sign = -sign;
            j -= 1;
        }
    }
    sign
}

fn factor_to_expr(factor: &TensorFactor) -> Expr {
    match factor {
        TensorFactor::Metric { left, right } => {
            Expr::apply("g", [index_to_expr(left), index_to_expr(right)])
        }
        TensorFactor::Delta { upper, lower } => {
            Expr::apply("delta", [index_to_expr(upper), index_to_expr(lower)])
        }
        TensorFactor::Momentum { momentum, index } => {
            Expr::apply("momentum", [momentum.to_expr(), index_to_expr(index)])
        }
        TensorFactor::ProjectedMetric { space, left, right } => Expr::apply(
            match space {
                IndexSpace::Lorentz4 => "g4",
                IndexSpace::LorentzEps => "gEps",
                _ => unreachable!("projected sector"),
            },
            [index_to_expr(left), index_to_expr(right)],
        ),
        TensorFactor::ProjectedMomentum {
            space,
            momentum,
            index,
        } => Expr::apply(
            match space {
                IndexSpace::Lorentz4 => "momentum4",
                IndexSpace::LorentzEps => "momentumEps",
                _ => unreachable!("projected sector"),
            },
            [momentum.to_expr(), index_to_expr(index)],
        ),
        TensorFactor::LeviCivita(indices) => {
            Expr::apply("levi_civita", indices.iter().map(index_to_expr))
        }
        TensorFactor::Tensor { name, indices } => Expr::apply(
            name.name(),
            indices.iter().map(index_to_expr).collect::<Vec<_>>(),
        ),
    }
}

fn index_to_expr(index: &Index) -> Expr {
    let position = match index.position() {
        IndexPosition::Upper => "upper",
        IndexPosition::Lower => "lower",
    };
    Expr::apply(
        position,
        [
            Expr::symbol(index.label().name()),
            Expr::symbol(index.space().name()),
        ],
    )
}
