//! Exact polynomial expressions in boson or fermion ladder operators and indexed coefficients.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{BudgetExceeded, WorkGuard};
use thiserror::Error;

pub(super) mod canonical;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum OrbitalSpace {
    Occupied,
    Virtual,
    General,
}

/// An orbital in a common spin-orbital basis. Dummy labels are summed locally
/// to each monomial; free labels name external indices and are never renamed.
/// Abstract labels in different spaces denote different indices.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Index {
    space: OrbitalSpace,
    label: IndexLabel,
}

/// Semantic label of a spin-orbital index.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum IndexLabel {
    Concrete(u64),
    Free(Arc<str>),
    Dummy(Arc<str>),
    /// A canonical dummy label introduced by algebraic operations.
    Generated(usize),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Statistics {
    Fermionic,
    Bosonic,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Vacuum {
    True,
    Fermi,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum LadderKind {
    Create,
    Annihilate,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Ladder {
    kind: LadderKind,
    index: Index,
}

/// A central tensor component with optional disjoint alternating slot groups.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Tensor {
    name: Arc<str>,
    alternating: Vec<Vec<usize>>,
    indices: Vec<Index>,
}

/// Equality of two orbital indices in a specified orbital subspace.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Delta {
    left: Index,
    right: Index,
    space: OrbitalSpace,
}

/// One word, either raw or enclosed by one reference-normal-ordering colon.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct OperatorBlock {
    vacuum: Option<Vacuum>,
    word: Vec<Ladder>,
}

/// Monomial key: central factors and a product of operator blocks.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct SqTerm {
    tensors: Vec<Tensor>,
    deltas: Vec<Delta>,
    blocks: Vec<OperatorBlock>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SqExpr {
    statistics: Statistics,
    terms: BTreeMap<SqTerm, BigRational>,
}

/// Shared budgets for symbolic products, Wick enumeration and alpha-normalization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SqLimits {
    term_width: usize,
    steps: usize,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SqError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("second-quantized product or sum mixes bosonic and fermionic statistics")]
    StatisticsMismatch,
    #[error("Fermi-vacuum normal ordering requires fermionic operators")]
    BosonicFermiVacuum,
    #[error("normal-ordered input block uses a different reference vacuum")]
    VacuumMismatch,
    #[error(
        "alternating tensor slots must be in bounds and in disjoint groups of size at least two"
    )]
    InvalidAlternatingSlots,
    #[error("concrete orbital {orbital} is declared both occupied and virtual")]
    InconsistentOrbitalSpace { orbital: u64 },
    #[error("second-quantized computation exceeded its term-width limit")]
    TermWidthLimit,
    #[error("second-quantized computation exhausted its step budget")]
    StepLimit,
}

impl From<BudgetExceeded> for SqError {
    fn from(error: BudgetExceeded) -> Self {
        match error {
            BudgetExceeded::Cancelled(reason) => Self::Cancelled(reason),
            BudgetExceeded::Exhausted { .. } | BudgetExceeded::Overflow => Self::StepLimit,
        }
    }
}

impl Index {
    /// Concrete orbital IDs are global across subspaces.
    pub fn concrete(space: OrbitalSpace, orbital: u64) -> Self {
        Self {
            space,
            label: IndexLabel::Concrete(orbital),
        }
    }

    pub fn free(space: OrbitalSpace, label: impl Into<Arc<str>>) -> Self {
        Self {
            space,
            label: IndexLabel::Free(label.into()),
        }
    }

    pub fn dummy(space: OrbitalSpace, label: impl Into<Arc<str>>) -> Self {
        Self {
            space,
            label: IndexLabel::Dummy(label.into()),
        }
    }

    pub fn space(&self) -> OrbitalSpace {
        self.space
    }

    pub fn label(&self) -> &IndexLabel {
        &self.label
    }

    pub fn is_dummy(&self) -> bool {
        matches!(self.label, IndexLabel::Dummy(_) | IndexLabel::Generated(_))
    }

    fn generated(space: OrbitalSpace, id: usize) -> Self {
        Self {
            space,
            label: IndexLabel::Generated(id),
        }
    }
}

impl Ladder {
    pub fn create(index: Index) -> Self {
        Self {
            kind: LadderKind::Create,
            index,
        }
    }

    pub fn annihilate(index: Index) -> Self {
        Self {
            kind: LadderKind::Annihilate,
            index,
        }
    }

    pub fn kind(&self) -> LadderKind {
        self.kind
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    fn quasi_kind(&self, vacuum: Vacuum) -> Option<LadderKind> {
        match (vacuum, self.index.space, self.kind) {
            (Vacuum::Fermi, OrbitalSpace::General, _) => None,
            (Vacuum::Fermi, OrbitalSpace::Occupied, LadderKind::Create) => {
                Some(LadderKind::Annihilate)
            }
            (Vacuum::Fermi, OrbitalSpace::Occupied, LadderKind::Annihilate) => {
                Some(LadderKind::Create)
            }
            (_, _, kind) => Some(kind),
        }
    }
}

impl Tensor {
    pub fn new(name: impl Into<Arc<str>>, indices: impl IntoIterator<Item = Index>) -> Self {
        Self {
            name: name.into(),
            alternating: Vec::new(),
            indices: indices.into_iter().collect(),
        }
    }

    pub fn alternating(
        mut self,
        groups: impl IntoIterator<Item = Vec<usize>>,
    ) -> Result<Self, SqError> {
        let mut occupied = BTreeSet::new();
        let mut alternating = Vec::new();
        for mut group in groups {
            if group.len() < 2
                || group
                    .iter()
                    .any(|&slot| slot >= self.indices.len() || !occupied.insert(slot))
            {
                return Err(SqError::InvalidAlternatingSlots);
            }
            group.sort_unstable();
            alternating.push(group);
        }
        alternating.sort_unstable();
        self.alternating = alternating;
        Ok(self)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn indices(&self) -> &[Index] {
        &self.indices
    }

    fn is_incident(&self, index: &Index) -> bool {
        self.indices.contains(index)
    }

    fn map_indices(&mut self, map: &mut impl FnMut(&Index) -> Index) {
        for index in &mut self.indices {
            *index = map(index);
        }
    }
}

impl Delta {
    pub fn equality(left: Index, right: Index) -> Self {
        Self::restricted(left, right, OrbitalSpace::General)
    }

    pub fn restricted(mut left: Index, mut right: Index, space: OrbitalSpace) -> Self {
        if right < left {
            std::mem::swap(&mut left, &mut right);
        }
        Self { left, right, space }
    }

    pub fn indices(&self) -> (&Index, &Index) {
        (&self.left, &self.right)
    }

    pub fn space(&self) -> OrbitalSpace {
        self.space
    }

    pub(super) fn contraction(left: &Ladder, right: &Ladder, vacuum: Vacuum) -> Option<Self> {
        let space = match (vacuum, left.kind, right.kind) {
            (Vacuum::True, LadderKind::Annihilate, LadderKind::Create) => OrbitalSpace::General,
            (Vacuum::Fermi, LadderKind::Annihilate, LadderKind::Create) => OrbitalSpace::Virtual,
            (Vacuum::Fermi, LadderKind::Create, LadderKind::Annihilate) => OrbitalSpace::Occupied,
            _ => return None,
        };
        space
            .intersection(left.index.space)?
            .intersection(right.index.space)?;
        if let (IndexLabel::Concrete(p), IndexLabel::Concrete(q)) =
            (&left.index.label, &right.index.label)
            && p != q
        {
            return None;
        }
        Some(Self::restricted(
            left.index.clone(),
            right.index.clone(),
            space,
        ))
    }
}

impl OperatorBlock {
    pub fn raw(word: impl IntoIterator<Item = Ladder>) -> Self {
        Self {
            vacuum: None,
            word: word.into_iter().collect(),
        }
    }

    /// Constructs a colon around a word, not the raw operator with that word.
    /// Its order is significant up to the graded permutation sign.
    pub fn normal(vacuum: Vacuum, word: impl IntoIterator<Item = Ladder>) -> Self {
        Self {
            vacuum: Some(vacuum),
            word: word.into_iter().collect(),
        }
    }

    pub fn reference(&self) -> Option<Vacuum> {
        self.vacuum
    }

    pub fn word(&self) -> &[Ladder] {
        &self.word
    }
}

impl SqTerm {
    pub fn new(
        tensors: impl IntoIterator<Item = Tensor>,
        deltas: impl IntoIterator<Item = Delta>,
        blocks: impl IntoIterator<Item = OperatorBlock>,
    ) -> Self {
        Self {
            tensors: tensors.into_iter().collect(),
            deltas: deltas.into_iter().collect(),
            blocks: blocks
                .into_iter()
                .filter(|block| !block.word.is_empty())
                .collect(),
        }
    }

    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    pub fn deltas(&self) -> &[Delta] {
        &self.deltas
    }

    pub fn blocks(&self) -> &[OperatorBlock] {
        &self.blocks
    }

    /// Visits every index occurrence in the tensors, operator words and deltas.
    pub fn indices(&self) -> impl Iterator<Item = &Index> {
        self.factor_indices()
            .chain(self.deltas.iter().flat_map(|d| [&d.left, &d.right]))
    }

    /// Local incidence of an index, retaining the ordered operator word.
    fn neighborhood(&self, focus: &Index) -> Self {
        Self::new(
            self.tensors
                .iter()
                .filter(|t| t.is_incident(focus))
                .cloned(),
            self.deltas
                .iter()
                .filter(|d| &d.left == focus || &d.right == focus)
                .cloned(),
            self.blocks.iter().cloned(),
        )
    }

    fn factor_indices(&self) -> impl Iterator<Item = &Index> {
        self.tensors.iter().flat_map(Tensor::indices).chain(
            self.blocks
                .iter()
                .flat_map(|b| b.word.iter().map(|op| &op.index)),
        )
    }

    pub fn operator_degree(&self) -> usize {
        self.blocks.iter().map(|block| block.word.len()).sum()
    }

    fn width(&self) -> usize {
        self.tensors.len() + self.indices().count()
    }

    fn multiply(&self, rhs: &Self) -> Self {
        let mut left = self.clone();
        let mut right = rhs.clone();
        let mut fresh = 0;
        left.freshen_dummies(&mut fresh);
        right.freshen_dummies(&mut fresh);
        left.tensors.extend(right.tensors);
        left.deltas.extend(right.deltas);
        left.blocks.extend(right.blocks);
        left
    }

    fn freshen_dummies(&mut self, next: &mut usize) {
        let mut labels = BTreeMap::new();
        self.map_indices(|i| {
            if !i.is_dummy() {
                return i.clone();
            }
            labels
                .entry(i.clone())
                .or_insert_with(|| {
                    let index = Index::generated(i.space, *next);
                    *next += 1;
                    index
                })
                .clone()
        });
    }

    fn with_resolved_concrete_spaces(&self) -> Result<Self, SqError> {
        let mut spaces = BTreeMap::<u64, OrbitalSpace>::new();
        for index in self.indices() {
            if let IndexLabel::Concrete(orbital) = index.label {
                let known = spaces.entry(orbital).or_insert(OrbitalSpace::General);
                *known = known
                    .intersection(index.space)
                    .ok_or(SqError::InconsistentOrbitalSpace { orbital })?;
            }
        }
        let mut resolved = self.clone();
        if !spaces.is_empty() {
            resolved.map_indices(|i| match i.label {
                IndexLabel::Concrete(id) => Index::concrete(spaces[&id], id),
                _ => i.clone(),
            });
        }
        Ok(resolved)
    }

    fn map_indices(&mut self, mut map: impl FnMut(&Index) -> Index) {
        for tensor in &mut self.tensors {
            tensor.map_indices(&mut map);
        }
        for op in self.blocks.iter_mut().flat_map(|b| &mut b.word) {
            op.index = map(&op.index);
        }
        for delta in &mut self.deltas {
            *delta = Delta::restricted(map(&delta.left), map(&delta.right), delta.space);
        }
    }
}

impl SqExpr {
    pub fn from_terms(
        statistics: Statistics,
        terms: impl IntoIterator<Item = (SqTerm, BigRational)>,
    ) -> Self {
        let mut result = Self::zero(statistics);
        for (term, coefficient) in terms {
            result.accumulate(term, coefficient);
        }
        result
    }

    pub fn zero(statistics: Statistics) -> Self {
        Self {
            statistics,
            terms: BTreeMap::new(),
        }
    }

    pub fn scalar(statistics: Statistics, coefficient: BigRational) -> Self {
        Self::from_terms(statistics, [(SqTerm::new([], [], []), coefficient)])
    }

    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&SqTerm, &BigRational)> {
        self.terms.iter()
    }

    pub fn statistics(&self) -> Statistics {
        self.statistics
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn add(&self, rhs: &Self) -> Result<Self, SqError> {
        self.combine(rhs, &BigRational::one())
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self, SqError> {
        self.combine(rhs, &-BigRational::one())
    }

    pub fn scale(&self, scalar: &BigRational) -> Self {
        Self::from_terms(
            self.statistics,
            self.terms().map(|(key, c)| (key.clone(), scalar * c)),
        )
    }

    /// Products bind summation indices independently in the two factors.
    pub fn multiply(&self, rhs: &Self, limits: SqLimits) -> Result<Self, SqError> {
        self.multiply_bounded(rhs, &mut limits.budget())
    }

    pub(super) fn multiply_bounded(
        &self,
        rhs: &Self,
        budget: &mut SqContext,
    ) -> Result<Self, SqError> {
        self.check_statistics(rhs)?;
        let mut result = Self::zero(self.statistics);
        for (left, a) in self.terms() {
            for (right, b) in rhs.terms() {
                budget.step()?;
                budget.check_width(left.width().saturating_add(right.width()))?;
                result.accumulate(left.multiply(right), a * b);
            }
        }
        Ok(result)
    }

    pub(super) fn accumulate(&mut self, key: SqTerm, coefficient: BigRational) {
        if !coefficient.is_zero() {
            match self.terms.entry(key) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(coefficient);
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    *slot.get_mut() += coefficient;
                    if slot.get().is_zero() {
                        slot.remove();
                    }
                }
            }
        }
    }

    fn check_statistics(&self, rhs: &Self) -> Result<(), SqError> {
        if self.statistics == rhs.statistics {
            Ok(())
        } else {
            Err(SqError::StatisticsMismatch)
        }
    }

    fn combine(&self, rhs: &Self, sign: &BigRational) -> Result<Self, SqError> {
        self.check_statistics(rhs)?;
        let mut result = self.clone();
        for (key, c) in rhs.terms() {
            result.accumulate(key.clone(), sign * c);
        }
        Ok(result)
    }
}

impl SqLimits {
    /// Width counts tensor factors, their slots, delta endpoints and ladders.
    #[must_use]
    pub const fn new(term_width: usize, steps: usize) -> Self {
        Self { term_width, steps }
    }

    #[must_use]
    pub const fn unbounded() -> Self {
        Self::new(usize::MAX, usize::MAX)
    }

    #[must_use]
    pub const fn with_term_width(mut self, term_width: usize) -> Self {
        self.term_width = term_width;
        self
    }

    #[must_use]
    pub const fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    pub(super) fn budget(self) -> SqContext {
        SqContext {
            width: self.term_width,
            steps: WorkGuard::with_limit(Some(self.steps)),
        }
    }
}

impl Default for SqLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl OrbitalSpace {
    fn intersection(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::General, x) | (x, Self::General) => Some(x),
            (x, y) if x == y => Some(x),
            _ => None,
        }
    }
}

pub(super) struct SqContext {
    width: usize,
    steps: WorkGuard,
}

impl SqContext {
    pub(super) fn step(&mut self) -> Result<(), SqError> {
        self.steps.tick().map_err(SqError::from)
    }

    pub(super) fn resolve_term(&mut self, term: &SqTerm) -> Result<SqTerm, SqError> {
        self.check_term(term)?;
        term.with_resolved_concrete_spaces()
    }

    pub(super) fn check_term(&mut self, term: &SqTerm) -> Result<(), SqError> {
        self.step()?;
        self.check_width(term.width())
    }

    fn check_width(&self, width: usize) -> Result<(), SqError> {
        if width <= self.width {
            Ok(())
        } else {
            Err(SqError::TermWidthLimit)
        }
    }
}
