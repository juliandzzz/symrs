//! Relation closure and exact sparse straightening.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroUsize;
use std::sync::Arc;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::Cancelled;
use symrs::math::linear::exact_field::FieldError;
use symrs::math::linear::online_basis::{OnlineBasis, PivotDirection, PrimitiveBasis};

use super::budget::{Budget, RelationBudget, TensorError};
use super::butler_portugal::{ProductCanonicalization, SlotRotations};
use super::coefficient::TensorCoefficient;
use super::group::next_subset;
use super::model::{Grading, Label, TensorFactor, TensorProduct, TensorTerms, Variance, add_term};
use super::relation_lift::{IntegerRow, certified_pivots, integral_row};
use super::schouten::Selections;

// Amortize two sparse prime images over a nontrivial closure frontier.
const MODULAR_ROWS: usize = 32;

type Row<C = BigRational> = BTreeMap<RelationMonomial, C>;
pub(super) type Relation = Vec<(TensorProduct, BigRational)>;

/// Lower-order commutator terms precede their sources; IBP prefers balanced derivatives.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct RelationMonomial {
    // Descending pivots consume auxiliary columns before the input support.
    auxiliary: bool,
    total_order: usize,
    priority: Priority,
    max_order: usize,
    product: Arc<TensorProduct>,
}

pub(super) fn canonicalize<C: TensorCoefficient>(
    sum: &crate::TensorSum<C>,
    dimension: Option<NonZeroUsize>,
    limits: crate::TensorLimits,
) -> Result<TensorTerms<C>, TensorError> {
    use rayon::prelude::*;

    symrs::check_cancelled()?;
    let mut result = TensorTerms::new();
    // A finite orbit budget counts misses in the per-operation minima map.
    // Keep that map and its debit order intact even when workers are available.
    if sum.terms().len() < crate::PARALLEL_THRESHOLD || limits != crate::TensorLimits::unbounded() {
        let mut budget = Budget::new(limits);
        let mut canonicalization = ProductCanonicalization::default();
        for (coefficient, product) in sum.terms() {
            if let Some((key, factor)) =
                canonicalization.metric_minimum(product, dimension, &mut budget)?
            {
                add_term(&mut result, key, coefficient.scaled(&factor));
            }
        }
        return Ok(result);
    }

    let active = symrs::ActiveCancellation::snapshot();
    let products: Vec<_> = sum.terms().map(|(_, product)| product).collect();
    // Splitting too finely rebuilds the same local dummy minima per task.
    let grain = (products.len() / rayon::current_num_threads() / 2).max(8);
    let images: Vec<_> = products
        .into_par_iter()
        .with_min_len(grain)
        .map_init(
            || (ProductCanonicalization::default(), Budget::new(limits)),
            |(search, budget), product| {
                active.enter(|| search.metric_minimum(product, dimension, budget))
            },
        )
        .collect();
    // Symbolic coefficient addition must follow the same order as serial work.
    for ((coefficient, _), image) in sum.terms().zip(images) {
        symrs::check_cancelled()?;
        if let Some((key, factor)) = image? {
            add_term(&mut result, key, coefficient.scaled(&factor));
        }
    }
    Ok(result)
}

pub(super) fn meld<C: TensorCoefficient>(
    sum: &crate::TensorSum<C>,
    dimension: Option<NonZeroUsize>,
    budget: &mut Budget,
) -> Result<TensorTerms<C>, TensorError> {
    eliminate(
        sum.terms(),
        dimension,
        budget,
        ColumnOrder::InputLast,
        |_, _, _| Ok(Vec::new()),
    )
}

#[derive(Eq, PartialEq)]
pub(super) enum ColumnOrder {
    Canonical,
    Integral {
        curvature: crate::TensorHead,
        metric: crate::TensorMetric,
    },
    InputLast,
}

pub(super) fn reduce<'a, C: TensorCoefficient + 'a>(
    terms: impl IntoIterator<Item = (&'a C, &'a TensorProduct)>,
    dimension: Option<NonZeroUsize>,
    budget: &mut Budget,
) -> Result<TensorTerms<C>, TensorError> {
    eliminate(
        terms,
        dimension,
        budget,
        ColumnOrder::Canonical,
        |_, _, _| Ok(Vec::new()),
    )
}

pub(super) fn eliminate<'a, C: TensorCoefficient + 'a>(
    terms: impl IntoIterator<Item = (&'a C, &'a TensorProduct)>,
    dimension: Option<NonZeroUsize>,
    budget: &mut Budget,
    order: ColumnOrder,
    extra_relations: impl FnMut(&TensorProduct, &mut Budget, bool) -> Result<Vec<Relation>, TensorError>,
) -> Result<TensorTerms<C>, TensorError> {
    symrs::check_cancelled()?;
    let protect = order == ColumnOrder::InputLast;
    let mut closure = RelationClosure::new(dimension, order);
    let mut input = Row::new();
    for (coefficient, product) in terms {
        closure.collect(&mut input, product, coefficient, budget)?;
    }
    if protect {
        closure.protect_support(&input)?;
    }
    Ok(closure
        .straighten(input, budget, extra_relations)?
        .into_iter()
        .map(|(key, coefficient)| (Arc::unwrap_or_clone(key.product), coefficient))
        .collect())
}

impl RelationClosure {
    fn new(dimension: Option<NonZeroUsize>, order: ColumnOrder) -> Self {
        // All input columns start on an equal footing. Only after cancellations
        // do we protect the surviving support from auxiliary pivots.
        let order = if order == ColumnOrder::InputLast {
            ColumnOrder::Canonical
        } else {
            order
        };
        Self {
            dimension,
            order,
            frozen: BTreeSet::new(),
            canonicalization: ProductCanonicalization::default(),
            pending: BTreeMap::new(),
            local: Vec::new(),
            enqueued: BTreeSet::new(),
            cuts: crate::schouten::Cuts::default(),
        }
    }

    fn protect_support<C>(&mut self, input: &Row<C>) -> Result<(), TensorError> {
        self.order = ColumnOrder::InputLast;
        // Cancellations after graph canonicalization must not leave a
        // protected zero column. Seed in graph order, not encounter order.
        self.enqueued = input.keys().cloned().collect();
        self.pending = BTreeMap::from([(0, input.keys().cloned().collect())]);
        if self.dimension.is_some() {
            return Ok(());
        }
        // Local slot identities never change the free labels incident to a
        // vertex. Within each graph class a unique free Young word spans a
        // nonzero line, so its orbit need not multiply the orbit of the rest.
        // Schouten can move labels between vertices, hence the guard above.
        let mut words = BTreeMap::new();
        for factor in input.keys().flat_map(|key| key.product.factors()) {
            symrs::check_cancelled()?;
            if factor.head().young_height().is_none()
                || factor.indices().iter().any(|i| i.name().is_none())
            {
                continue;
            }
            let mut labels: Vec<_> = factor.indices().iter().collect();
            labels.sort_unstable();
            let word = words.entry((factor.head(), labels)).or_insert(Some(factor));
            if *word != Some(factor) {
                *word = None;
            }
        }
        self.frozen.extend(words.into_values().flatten().cloned());
        Ok(())
    }

    fn collect<C: TensorCoefficient>(
        &mut self,
        row: &mut Row<C>,
        product: &TensorProduct,
        coefficient: &C,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        // The first column is a wedge of this height, even underneath
        // differentiation. This minor needs no graph or tableau enumeration.
        if let Some(d) = self.dimension
            && product.factors().iter().any(|f| {
                let (base, _) = f.head().derivative_data();
                base.young_height().is_some_and(|height| height > d.get())
            })
        {
            budget.check_size(product.factors().len(), product.indices().count())?;
            return budget.relation_steps(1);
        }
        if let Some((key, factor)) =
            self.canonicalization
                .metric_minimum(product, self.dimension, budget)?
        {
            add_term(row, self.intern(key), coefficient.scaled(&factor));
        }
        Ok(())
    }

    // A sparse pivot can occur in thousands of later row updates. Share
    // its canonical product across the queue, basis and all remainders.
    fn intern(&mut self, product: TensorProduct) -> RelationMonomial {
        let mut key = RelationMonomial::new(product);
        if key.total_order != 0 {
            key.priority = self.order.jet_priority(&key.product, self.dimension);
        }
        if let Some(known) = self.enqueued.get(&key) {
            return known.clone();
        }
        if self.order == ColumnOrder::InputLast {
            key.auxiliary = true;
            if let Some(known) = self.enqueued.get(&key) {
                return known.clone();
            }
        }
        self.enqueued.insert(key.clone());
        let grade = if matches!(self.order, ColumnOrder::Integral { .. }) {
            key.total_order
        } else {
            0
        };
        self.pending
            .entry(grade)
            .or_default()
            .push_back(key.clone());
        key
    }

    fn straighten<C: TensorCoefficient>(
        mut self,
        input: Row<C>,
        budget: &mut Budget,
        mut extra_relations: impl FnMut(
            &TensorProduct,
            &mut Budget,
            bool,
        ) -> Result<Vec<Relation>, TensorError>,
    ) -> Result<Row<C>, TensorError> {
        let integral = matches!(self.order, ColumnOrder::Integral { .. });
        let graded = self.dimension.is_none() && self.order != ColumnOrder::InputLast;
        // A cancelled seed cannot initiate a current or block a certificate.
        if graded && self.enqueued.len() != input.len() {
            self.enqueued.retain(|key| input.contains_key(key));
            self.pending.retain(|_, queue| {
                queue.retain(|key| self.enqueued.contains(key));
                !queue.is_empty()
            });
        }
        let mut state = Straightening::new(input, budget);
        let mut settled = Row::new();
        let mut extra = Vec::new();
        let mut coupled = false;
        let mut need_currents = false;
        let mut minors = Vec::new();
        let mut for_schouten = VecDeque::new();
        let mut try_minor = self.dimension;
        loop {
            // A completed higher grade is final. In the active grade only
            // paired columns have a symbol certificate. After a commutator
            // couples grades, its leading syzygies can constrain lower tails.
            let mut leading_order = self.enqueued.last().map(|key| key.total_order);
            if integral && let Some((&grade, queue)) = self.pending.last_key_value() {
                leading_order = Some(grade);
                // Polarize leading curvature jets as pᵏ(p∧u)². These span the
                // (k+2,2) Young module; momentum conservation eliminates precisely
                // pᵢ² and pᵢ·uᵢ, leaving every off-diagonal Gram entry independent.
                // Thus IBP adds no relations among loopless diagrams beyond local
                // identities and derivative commutations. Each Ricci tail splits one
                // vertex in two joined by a new edge: neither can acquire a loop.
                // The same argument applies inductively at every lower jet order.
                need_currents = grade != 0
                    && ((coupled && need_currents)
                        || queue.iter().any(|key| key.priority == Priority::Ordinary));
            }
            let certified_order = leading_order.filter(|_| graded && !coupled);
            let standard = |key: &RelationMonomial| match certified_order {
                Some(grade) if key.total_order == grade => {
                    key.priority == Priority::Paired
                        || (key.max_order == 1 && first_loopless_jet_pairing(key.product.factors()))
                }
                Some(grade) => key.total_order > grade,
                None => false,
            };
            // Cheap dimension-independent identities may prove zero before
            // generating any Schouten orbit.
            while let Some(unresolved) = state.peel_standard(&mut settled, standard)? {
                let Some(mut block) = self.pending.last_entry() else {
                    break;
                };
                // A homogeneous identity may have just settled this entire grade.
                if !coupled && *block.key() > unresolved {
                    block.remove();
                    break;
                }
                let Some(source) = block.get_mut().pop_front() else {
                    block.remove();
                    break;
                };
                let product = &source.product;
                self.slot_relations(&source, &mut state, budget)?;
                if state.resolved() {
                    return Ok(settled);
                }
                for relation in extra_relations(product, budget, need_currents)? {
                    budget.relation_steps(relation.len())?;
                    let mut row = Row::new();
                    for (term, coefficient) in relation {
                        symrs::check_cancelled()?;
                        if term == **product {
                            add_term(&mut row, source.clone(), coefficient);
                        } else {
                            self.collect(&mut row, &term, &coefficient, budget)?;
                        }
                    }
                    let Some((lowest, _)) = row.first_key_value() else {
                        continue;
                    };
                    coupled |= lowest.total_order < source.total_order;
                    if state.can_resolve(&row, standard) {
                        state.insert(row, budget)?;
                        if state.resolved() {
                            return Ok(settled);
                        }
                    } else {
                        extra
                            .try_reserve(1)
                            .map_err(|_| TensorError::SizeOverflow)?;
                        extra.push(row);
                    }
                }
                if self.dimension.is_some() {
                    for_schouten.push_back(source.product);
                }
            }
            // Commutators and divergences couple otherwise disjoint Bianchi
            // orbits. Finish the sparse local identities before connecting
            // them, then take short rows first to limit elimination fill-in.
            if !self.local.is_empty() {
                state.insert_block(&mut self.local, budget)?;
            }
            if extra.len() >= MODULAR_ROWS && budget.unbounded() {
                state.insert_block(&mut extra, budget)?;
            }
            extra.sort_unstable_by_key(Row::len);
            for row in extra.drain(..) {
                if state.resolved() {
                    return Ok(settled);
                }
                state.insert(row, budget)?;
            }
            if !minors.is_empty() {
                state.insert_block(&mut minors, budget)?;
            }
            if state.resolved() {
                break;
            }
            if !self.pending.is_empty() {
                continue;
            }
            // A trace term has two more factors than an open contraction.
            // Try its maximal minor before processing the (smaller) open
            // products that come first in canonical order.
            if let Some(d) = try_minor.take()
                && let Some((source, slots)) = state.trace_minor(d)
            {
                let row = self.alternation(
                    source,
                    &slot_labels(source),
                    &slots,
                    budget,
                    |permutation| crate::schouten::column_orbit(permutation, [slots.len() / 2; 2]),
                )?;
                state.insert(row, budget)?;
                continue;
            }
            let Some((product, dimension)) = for_schouten.pop_front().zip(self.dimension) else {
                break;
            };
            symrs::check_cancelled()?;
            self.schouten(&product, dimension, &mut minors, &mut state, budget)?;
        }
        state.finish(settled)
    }

    // Keep early zero detection on small or bounded orbits. Once a frontier
    // is large, gather its local identities before coupling distinct orbits.
    fn local_relation<C: TensorCoefficient>(
        &mut self,
        row: Row,
        state: &mut Straightening<C>,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        let frontier = self
            .pending
            .last_key_value()
            .map_or(0, |(_, queue)| queue.len());
        if self.local.is_empty() && (frontier < MODULAR_ROWS || !budget.unbounded()) {
            return state.insert(row, budget);
        }
        if !row.is_empty() {
            self.local
                .try_reserve(1)
                .map_err(|_| TensorError::SizeOverflow)?;
            self.local.push(row);
        }
        Ok(())
    }

    fn slot_relations<C: TensorCoefficient>(
        &mut self,
        source: &RelationMonomial,
        state: &mut Straightening<C>,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        if !source
            .product
            .factors()
            .iter()
            .any(|f| f.head().bianchi_offset().is_some() || !f.head().identities().is_empty())
        {
            return Ok(());
        }
        let rotations = SlotRotations::new(&source.product)?;
        let mut offset = 0;
        for factor in rotations.core().factors() {
            symrs::check_cancelled()?;
            if self.frozen.contains(factor) {
                offset += factor.indices().len();
                continue;
            }
            let base = offset + factor.derivative_slots().len();
            for identity in factor.head().identities() {
                let tail = identity
                    .0
                    .iter()
                    .map(|(weight, swaps)| (weight, swaps.as_slice()));
                let row = self.slot_row(source, &rotations, base, tail, budget)?;
                self.local_relation(row, state, budget)?;
                if state.resolved() {
                    return Ok(());
                }
            }
            if let Some(prefix) = factor.head().bianchi_offset() {
                let start = offset + prefix;
                let mut cycles = vec![[start + 1, start + 2, start + 3]];
                // The innermost even derivative obeys differential Bianchi;
                // any outer derivatives act on this entire linear identity.
                if let Some(inner) = factor.head().differential_bianchi_slot() {
                    let inner = offset + inner;
                    cycles.push([inner, start, start + 1]);
                    cycles.push([inner, start + 2, start + 3]);
                }
                for [i, j, k] in cycles {
                    let unit = BigRational::one();
                    let directions = [[(i, j), (j, k)], [(k, j), (j, i)]];
                    let tail = directions.iter().map(|swaps| (&unit, swaps.as_slice()));
                    let row = self.slot_row(source, &rotations, 0, tail, budget)?;
                    self.local_relation(row, state, budget)?;
                }
            }
            offset += factor.indices().len();
        }
        Ok(())
    }

    fn slot_row<'a>(
        &mut self,
        source: &RelationMonomial,
        rotations: &SlotRotations<'_>,
        offset: usize,
        tail: impl ExactSizeIterator<Item = (&'a BigRational, &'a [(usize, usize)])>,
        budget: &mut Budget,
    ) -> Result<Row, TensorError> {
        // All relations have unit coefficient on the canonical word just
        // removed from the queue. Only the tail needs another BP search.
        budget.relation_steps(1 + tail.len())?;
        let mut row = Row::from([(source.clone(), BigRational::one())]);
        for (weight, swaps) in tail {
            if let Some((key, sign)) =
                rotations.permute(offset, swaps, &mut self.canonicalization, budget)?
            {
                add_term(&mut row, self.intern(key), sign.apply(weight.clone()));
            }
        }
        Ok(row)
    }

    fn schouten<C: TensorCoefficient>(
        &mut self,
        product: &TensorProduct,
        dimension: NonZeroUsize,
        minors: &mut Vec<Row>,
        state: &mut Straightening<C>,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        let labels = slot_labels(product);
        if dimension.get() >= labels.len() {
            return Ok(());
        }
        let rank = dimension.get() + 1;
        match self.cuts.selections(product, rank, budget)? {
            Selections::Curvature(cuts) => {
                // Each new monomial still needs its Bianchi orbit. Delay the
                // cross-orbit minors until those sparse pivots are in place.
                return cuts.visit_curvature(
                    rank,
                    &labels,
                    budget,
                    |labels, indices, doubles, budget| {
                        let row = self.alternation(product, labels, indices, budget, |p| {
                            crate::schouten::column_orbit(p, doubles)
                        })?;
                        if !row.is_empty() {
                            minors
                                .try_reserve(1)
                                .map_err(|_| TensorError::SizeOverflow)?;
                            minors.push(row);
                        }
                        Ok(())
                    },
                );
            }
            Selections::Metric(selections) => {
                for indices in selections {
                    let row = self.alternation(product, &labels, &indices, budget, |_| {
                        Some(BigRational::one())
                    })?;
                    self.local_relation(row, state, budget)?;
                    if state.resolved() {
                        break;
                    }
                }
                return Ok(());
            }
            Selections::General => {}
        }
        for variance in [Variance::Covariant, Variance::Contravariant] {
            let slots: Vec<_> = product
                .indices()
                .enumerate()
                .filter_map(|(i, index)| (index.variance() == variance).then_some(i))
                .collect();
            if rank > slots.len() {
                continue;
            }
            let mut selected: Vec<_> = (0..rank).collect();
            loop {
                let indices: Vec<_> = selected.iter().map(|&i| slots[i]).collect();
                let row = self.alternation(product, &labels, &indices, budget, |_| {
                    Some(BigRational::one())
                })?;
                self.local_relation(row, state, budget)?;
                if state.resolved() || !next_subset(&mut selected, slots.len()) {
                    break;
                }
            }
            if state.resolved() {
                break;
            }
        }
        Ok(())
    }

    fn alternation(
        &mut self,
        product: &TensorProduct,
        labels: &[Label],
        indices: &[usize],
        budget: &mut Budget,
        weight: impl Fn(&[usize]) -> Option<BigRational>,
    ) -> Result<Row, TensorError> {
        // A contradictory slot character can kill a whole subset before
        // emitting terms. Charge the selection itself even in that case.
        budget.relation_steps(1)?;
        let mut row = Row::new();
        let mut permuted = labels.to_vec();
        crate::young::alternating_cosets(product, indices, |permutation, sign| {
            let Some(weight) = weight(permutation) else {
                return Ok(());
            };
            budget.relation_steps(1)?;
            for (i, &j) in permutation.iter().enumerate() {
                permuted[indices[i]] = labels[indices[j]].clone();
            }
            self.collect(
                &mut row,
                &product.relabeled(permuted.iter().cloned()),
                &sign.apply(weight),
                budget,
            )
        })?;
        Ok(row)
    }
}

// At leading derivative order all derivatives commute. For 2k identical
// first jets, a smaller balanced contraction than the lexicographically
// first loopless pairing must trace a jet. A dual symbol separates them:
// polarize into k copies of p and k copies of q, with nonzero multiples
// summing to zero on each side (k >= 2). Use dual totally null frames
// (p,u,...) and (q,v,...), with curvature (p∧u)² and (q∧v)², or dual
// slot projections for ordinary tensors. This kills traces, Bianchi,
// divergences and lower orders, but every cross-pairing contributes the
// same nonzero product. Thus this column cannot be a pivot.
fn first_loopless_jet_pairing(factors: &[TensorFactor]) -> bool {
    let first = factors[0].head();
    let (rows, columns) = factors.split_at(factors.partition_point(|f| f.head() == first));
    let Some(second) = columns.first() else {
        return false;
    };
    let (jets, metrics) = if first.is_metric() {
        (columns, rows)
    } else {
        (rows, columns)
    };
    let jet = jets[0].head();
    if jets.len() < 4
        || !jets.len().is_multiple_of(2)
        || !metrics[0].head().is_metric()
        || !columns.iter().all(|f| f.head() == second.head())
        || !jet.identities().is_empty()
        || jet.grading() != Grading::Bosonic
        || jet.derivative_data().1 != [Grading::Bosonic]
        || !jets[0]
            .indices()
            .iter()
            .all(|i| i.variance() == Variance::Covariant)
    {
        return false;
    }

    // In either head order, the least untraced word numbers the first
    // block consecutively and transposes each two-jet × rank rectangle.
    let rows = rows.chunks_exact(second.indices().len());
    let columns = columns.chunks_exact(factors[0].indices().len());
    if !rows.remainder().is_empty()
        || !columns.remainder().is_empty()
        || rows.len() != columns.len()
    {
        return false;
    }
    let mut next = 0;
    for (rows, columns) in rows.zip(columns) {
        for (i, row) in rows.iter().enumerate() {
            for (slot, column) in row.indices().iter().zip(columns) {
                if slot.dummy_id() != Some(next) || column.indices()[i].dummy_id() != Some(next) {
                    return false;
                }
                next += 1;
            }
        }
    }
    true
}

fn slot_labels(product: &TensorProduct) -> Vec<Label> {
    product
        .indices()
        .map(|index| index.label().clone())
        .collect()
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Priority {
    Paired,
    Preferred,
    Ordinary,
}

impl ColumnOrder {
    fn jet_priority(&self, product: &TensorProduct, dimension: Option<NonZeroUsize>) -> Priority {
        if dimension.is_some() {
            // Keep Ricci terms explicit, without imposing any vacuum equation.
            return match curvature_trace(product) {
                Some(Trace::Ricci) => Priority::Preferred,
                _ => Priority::Ordinary,
            };
        }
        let Self::Integral { curvature, metric } = self else {
            return Priority::Ordinary;
        };
        for factor in product.factors() {
            let head = factor.head();
            if head.is_metric() {
                if head.name() != metric.name() {
                    return Priority::Ordinary;
                }
            } else if head.derivative_data().0 != curvature {
                return Priority::Ordinary;
            }
        }
        match curvature_trace(product) {
            Some(Trace::Paired) => Priority::Paired,
            Some(Trace::Loopless) => Priority::Preferred,
            _ => Priority::Ordinary,
        }
    }
}

/// In a closed curvature graph, distinguish loops through derivative slots
/// from Ricci contractions on the four slots of a curvature itself.
#[derive(Clone, Copy, Eq, PartialEq)]
enum Trace {
    Paired,
    Loopless,
    Derivative,
    Ricci,
}

fn curvature_trace(product: &TensorProduct) -> Option<Trace> {
    let factors = product.factors();
    let mut owners = vec![None; product.indices().count() / 2];
    let mut metric = None;
    let mut curvature = None;
    let mut vertices = 0;
    for factor in factors {
        let head = factor.head();
        if head.is_metric() {
            if *metric.get_or_insert(head) != head {
                return None;
            }
            continue;
        }
        let (base, prefix) = head.derivative_data();
        if base.bianchi_offset().is_none()
            || *curvature.get_or_insert(base) != base
            || base.grading() != Grading::Bosonic
            || prefix.iter().any(|&g| g != Grading::Bosonic)
            || (!prefix.is_empty() && head.differential_bianchi_slot().is_none())
        {
            return None;
        }
        for (i, slot) in factor.indices().iter().enumerate() {
            if slot.variance() != Variance::Covariant {
                return None;
            }
            let derivative = i < prefix.len();
            let position = if derivative { i } else { i - prefix.len() };
            *owners.get_mut(slot.dummy_id()?)? = Some((vertices, derivative, position));
        }
        vertices += 1;
    }
    // Keep the quadratic Ricci normal form: two momenta are collinear.
    if vertices < 3 {
        return None;
    }
    // A pairing matches whole rank-four blocks and whole ordered derivative
    // prefixes, not necessarily to the same partner. Its symbol has a unique
    // Gram monomial: take (uᵢ·uⱼ)²(pᵢ·pⱼ)² on every curvature edge. The
    // remaining p·p powers reconstruct the derivative matching, so these
    // columns are independent even modulo commutation and IBP.
    let mut partners = vec![[None; 2]; vertices];
    let mut trace = Trace::Paired;
    for bridge in factors.iter().filter(|f| f.head().is_metric()) {
        let [a, b] = bridge.indices() else {
            unreachable!()
        };
        let (i, left, x) = owners.get(a.dummy_id()?)?.as_ref().copied()?;
        let (j, right, y) = owners.get(b.dummy_id()?)?.as_ref().copied()?;
        if i == j {
            if !left && !right {
                return Some(Trace::Ricci);
            }
            trace = Trace::Derivative;
        } else if trace == Trace::Paired
            && (left != right
                || x != y
                || *partners[i][usize::from(left)].get_or_insert(j) != j
                || *partners[j][usize::from(right)].get_or_insert(i) != i)
        {
            trace = Trace::Loopless;
        }
    }
    Some(trace)
}

impl RelationMonomial {
    fn new(product: TensorProduct) -> Self {
        let (total_order, max_order) =
            product
                .factors()
                .iter()
                .fold((0, 0), |(total, max), factor| {
                    let n = factor.derivative_slots().len();
                    (total + n, max.max(n))
                });
        Self {
            auxiliary: false,
            priority: Priority::Ordinary,
            total_order,
            max_order,
            product: Arc::new(product),
        }
    }
}

struct RelationClosure {
    dimension: Option<NonZeroUsize>,
    order: ColumnOrder,
    frozen: BTreeSet<TensorFactor>,
    canonicalization: ProductCanonicalization,
    pending: BTreeMap<usize, VecDeque<RelationMonomial>>,
    local: Vec<Row>,
    enqueued: BTreeSet<RelationMonomial>,
    cuts: crate::schouten::Cuts,
}

struct Straightening<C> {
    input: Row<C>,
    relations: OnlineBasis<BigRational, RelationBudget, RelationMonomial, false>,
}

impl<C: TensorCoefficient> Straightening<C> {
    fn new(input: Row<C>, budget: &Budget) -> Self {
        Self {
            input,
            relations: OnlineBasis::rank_only(budget.relation_budget(), PivotDirection::Descending),
        }
    }

    fn peel_standard(
        &mut self,
        settled: &mut Row<C>,
        standard: impl Fn(&RelationMonomial) -> bool,
    ) -> Result<Option<usize>, TensorError> {
        // Later rows can add to these coefficients. Peel each certified
        // column once rather than scanning the entire input per relation.
        while let Some(entry) = self.input.last_entry() {
            symrs::check_cancelled()?;
            if !standard(entry.key()) {
                return Ok(Some(entry.key().total_order));
            }
            let (key, value) = entry.remove_entry();
            add_term(settled, key, value);
        }
        Ok(None)
    }

    // A row entirely on the current support can cancel a divergence even
    // when none of its individual terms is a certified normal form.
    fn can_resolve(&self, row: &Row, standard: impl Fn(&RelationMonomial) -> bool) -> bool {
        row.keys()
            .all(|key| self.input.contains_key(key) || standard(key))
    }

    fn resolved(&self) -> bool {
        self.input.is_empty()
    }

    fn trace_minor(&self, dimension: NonZeroUsize) -> Option<(&TensorProduct, Vec<usize>)> {
        let (first, _) = self.input.first_key_value()?;
        self.input
            .keys()
            .filter(|m| m.product.factors().len() > first.product.factors().len())
            .find_map(|m| {
                let slots = crate::schouten::curvature_minor(&m.product, dimension.get())?;
                Some((m.product.as_ref(), slots))
            })
    }

    fn finish(mut self, settled: Row<C>) -> Result<Row<C>, TensorError> {
        for (key, value) in settled {
            symrs::check_cancelled()?;
            add_term(&mut self.input, key, value);
        }
        Ok(self.input)
    }

    fn insert(&mut self, row: Row, budget: &mut Budget) -> Result<(), TensorError> {
        let index = self.relations.rank();
        let Some(pivot) = self.relations.insert(row)? else {
            return Ok(());
        };
        // The input can have symbolic coefficients. Apply just the new rational
        // relation: both it and the input are already free of earlier pivots.
        let Some(value) = self.input.remove(&pivot) else {
            return Ok(());
        };
        let (_, relation) = self
            .relations
            .pivot(index)
            .expect("newly accepted relation");
        budget.relation_steps(relation.len())?;
        let mut tail = relation.iter();
        let (_, head) = tail.next_back().expect("descending pivot");
        for (product, coefficient) in tail {
            symrs::check_cancelled()?;
            add_term(
                &mut self.input,
                product.clone(),
                value.scaled(&(-coefficient / head)),
            );
        }
        Ok(())
    }

    /// Project onto the quotient by earlier pivots. For Schouten minors
    /// in particular, the Bianchi quotient is often much smaller than the orbit.
    fn insert_block(
        &mut self,
        block: &mut Vec<Row>,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        let mut columns = BTreeMap::new();
        for row in block.iter_mut() {
            *row = self.relations.remainder(std::mem::take(row))?;
            for key in row.keys() {
                symrs::check_cancelled()?;
                columns.insert(key.clone(), 0);
            }
        }
        for (i, id) in columns.values_mut().enumerate() {
            symrs::check_cancelled()?;
            *id = i;
        }
        block.sort_unstable_by_key(Row::len);
        if budget.unbounded() && block.iter().filter(|row| !row.is_empty()).count() >= MODULAR_ROWS
        {
            let mut rows = Vec::new();
            rows.try_reserve(block.len())
                .map_err(|_| TensorError::SizeOverflow)?;
            for row in block.drain(..).filter(|row| !row.is_empty()) {
                rows.push(integral_row(row, |key| columns[&key])?);
            }
            // No pivot becomes visible before certification. On a bad prime
            // feed the original rows directly to the exact online basis.
            let pivots = certified_pivots(&mut rows, columns.len())?.unwrap_or(rows);
            return self.apply_rows(columns, &pivots, budget);
        }

        let mut pivots = PrimitiveBasis::new(PivotDirection::Descending);
        for row in block.drain(..) {
            budget.relation_steps(row.len())?;
            let row = integral_row(row, |key| columns[&key])?;
            let mut exhausted = None;
            pivots
                .insert_metered(row, &mut |work| {
                    budget.relation_steps(work).map_err(|error| {
                        exhausted = Some(error);
                        Cancelled::requested()
                    })
                })
                .map_err(|reason| exhausted.unwrap_or(TensorError::Cancelled(reason)))?;
        }
        // Apply in descending column order so that no tail reintroduces an applied pivot.
        let mut rows: Vec<_> = (0..pivots.rank())
            .map(|index| pivots.pivot(index).expect("accepted minor"))
            .collect();
        rows.sort_unstable_by_key(|&(col, _)| std::cmp::Reverse(*col));
        self.apply_rows(columns, rows.into_iter().map(|(_, row)| row), budget)
    }

    fn apply_rows<'a>(
        &mut self,
        columns: BTreeMap<RelationMonomial, usize>,
        rows: impl IntoIterator<Item = &'a IntegerRow>,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        let keys: Vec<_> = columns.into_keys().collect();
        for row in rows {
            if self.input.is_empty() {
                break;
            }
            let mut relation = Row::new();
            for (&id, value) in row {
                symrs::check_cancelled()?;
                relation.insert(
                    keys[id].clone(),
                    BigRational::from_integer(value.to_bigint()),
                );
            }
            self.insert(relation, budget)?;
        }
        Ok(())
    }
}

// A relation step is a scaled sparse update or a pivot inversion, not a
// cache probe. The kernel still checks cancellation on every scan.
impl symrs::math::linear::FieldContext<BigRational> for RelationBudget {
    type Error = TensorError;

    fn zero(&self) -> BigRational {
        Zero::zero()
    }
    fn one(&self) -> BigRational {
        One::one()
    }
    fn is_zero(&self, value: &BigRational) -> bool {
        Zero::is_zero(value)
    }
    fn neg(&self, value: &BigRational) -> BigRational {
        -value
    }
    fn sub(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, TensorError> {
        Ok(x - y)
    }
    fn mul(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, TensorError> {
        self.charge(1)?;
        Ok(x * y)
    }
    fn try_inv(&self, value: &BigRational) -> Option<BigRational> {
        (!Zero::is_zero(value)).then(|| value.recip())
    }
    fn try_inverse(&self, value: &BigRational) -> Result<Option<BigRational>, TensorError> {
        self.charge(1)?;
        Ok(self.try_inv(value))
    }
}

impl From<FieldError<TensorError>> for TensorError {
    fn from(error: FieldError<TensorError>) -> Self {
        match error {
            FieldError::Cancelled(reason) => Self::Cancelled(reason),
            FieldError::Arithmetic(error) => error,
            FieldError::Shape(_) | FieldError::NonUnit => {
                unreachable!("sparse rational pivots are units")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CovariantConnection, Grading, Index, TensorFactor, TensorLimits, TensorMetric};

    // All free slot words modulo local signed symmetries and Bianchi.
    fn curvature_words(order: usize) -> BTreeMap<Vec<usize>, Row> {
        let connection = CovariantConnection::torsion_free(TensorMetric::new("g"), "R");
        let mut words = BTreeMap::new();
        let mut slots: Vec<_> = (0..4 + order).collect();
        let mut budget = Budget::new(TensorLimits::unbounded());
        loop {
            let axes: Vec<_> = slots
                .iter()
                .map(|i| Index::covariant(i.to_string()))
                .collect();
            let factor = TensorFactor::new(connection.curvature().clone(), axes[order..].to_vec())
                .unwrap()
                .with_derivative_slots(
                    axes[..order]
                        .iter()
                        .map(|i| (i.clone(), Grading::Bosonic))
                        .collect(),
                );
            let product = TensorProduct::new(vec![factor]).unwrap();
            let normal = reduce([(&BigRational::one(), &product)], None, &mut budget).unwrap();
            words.insert(
                slots.clone(),
                normal
                    .into_iter()
                    .map(|(p, q)| (RelationMonomial::new(p), q))
                    .collect(),
            );
            if crate::group::next_permutation(&mut slots).is_none() {
                return words;
            }
        }
    }

    #[test]
    fn nonunit_minor_scales_symbolic_input_and_preserves_limit_errors() {
        let mut keys = ["A", "B"].map(|name| {
            let head = crate::TensorHead::unsymmetric(name, Vec::new());
            let factor = TensorFactor::new(head, Vec::new()).unwrap();
            RelationMonomial::new(TensorProduct::new(vec![factor]).unwrap())
        });
        keys.sort();
        let [a, b] = keys;
        let x = symrs::Expr::symbol("x");
        let input = Row::from([(b.clone(), x.clone())]);
        let half = BigRational::new(1.into(), 2.into());
        let minor = Row::from([(a.clone(), -&half), (b, BigRational::one())]);
        let mut limited = Budget::new(TensorLimits::unbounded().with_relation_steps(0));
        assert_eq!(
            Straightening::new(input.clone(), &limited).insert(minor.clone(), &mut limited),
            Err(TensorError::LimitExceeded {
                resource: crate::TensorLimit::RelationSteps,
                limit: 0,
            })
        );
        let mut budget = Budget::new(TensorLimits::unbounded());
        let mut state = Straightening::new(input, &budget);
        state.insert_block(&mut vec![minor], &mut budget).unwrap();
        assert_eq!(state.input.len(), 1);
        assert_eq!(state.input[&a], x.scaled(&half));
    }

    #[test]
    fn coupled_bianchi_and_schouten_block_matches_online_reduction() {
        // g^{xy} R_{abcx} S_{defy}: distribute six free labels over both
        // tensors, then alternate two from each across the contraction in 3D.
        let mut budget = Budget::new(TensorLimits::unbounded());
        let mut closure = RelationClosure::new(NonZeroUsize::new(3), ColumnOrder::Canonical);
        let mut minors = Vec::new();
        let mut subset = [0, 1, 2];
        loop {
            let curvature = |head, left, dummy| {
                let indices = (0..6)
                    .filter(|i| subset.contains(i) == left)
                    .map(|i| Index::covariant(i.to_string()))
                    .chain([Index::covariant(dummy)])
                    .collect();
                TensorFactor::new(crate::TensorHead::riemann(head), indices).unwrap()
            };
            let product = TensorProduct::new(vec![
                curvature("R", true, "x"),
                curvature("S", false, "y"),
                TensorMetric::new("g").contravariant("x", "y"),
            ])
            .unwrap();
            for slots in [[0, 1, 4, 5], [0, 2, 4, 6], [1, 2, 5, 6]] {
                let row = closure
                    .alternation(
                        &product,
                        &slot_labels(&product),
                        &slots,
                        &mut budget,
                        |_| Some(BigRational::one()),
                    )
                    .unwrap();
                minors.push(row);
            }
            if !next_subset(&mut subset, 6) {
                break;
            }
        }
        let mut state = Straightening::new(Row::<BigRational>::new(), &budget);
        while let Some(source) = closure.pending.get_mut(&0).unwrap().pop_front() {
            closure
                .slot_relations(&source, &mut state, &mut budget)
                .unwrap();
        }
        let mut rows = closure.local;
        assert_eq!(rows.len(), 360);
        assert_eq!(minors.len(), 60);
        let input: Row = closure
            .enqueued
            .into_iter()
            .enumerate()
            .map(|(i, key)| (key, BigRational::new((i + 1).into(), 7.into())))
            .collect();
        let mut online = Straightening::new(input.clone(), &budget);
        for row in &rows {
            online.insert(row.clone(), &mut budget).unwrap();
        }
        let bianchi_rank = online.relations.rank();
        assert_eq!(input.len(), 180);
        assert_eq!(bianchi_rank, 100);
        for row in &minors {
            online.insert(row.clone(), &mut budget).unwrap();
        }
        assert!(online.relations.rank() > bianchi_rank);
        assert!(!online.resolved());
        rows.extend(minors);
        let mut fast = Straightening::new(input.clone(), &budget);
        fast.insert_block(&mut rows.clone(), &mut budget).unwrap();
        assert_eq!(fast.input, online.input);
        assert_eq!(fast.relations.rank(), online.relations.rank());
        // A certified RREF has no other pivot in any tail.
        let heads: BTreeSet<_> = fast.relations.pivot_factors().map(|(k, _)| k).collect();
        for i in 0..heads.len() {
            let (_, row) = fast.relations.pivot(i).unwrap();
            assert_eq!(row.keys().filter(|k| heads.contains(k)).count(), 1);
        }
        let mut limited = Budget::new(TensorLimits::unbounded().with_relation_steps(1));
        let mut bounded = Straightening::new(input, &limited);
        assert_eq!(
            bounded.insert_block(&mut rows, &mut limited),
            Err(TensorError::LimitExceeded {
                resource: crate::TensorLimit::RelationSteps,
                limit: 1,
            })
        );
    }

    #[test]
    fn unlucky_prime_block_falls_back_to_exact_symbolic_reduction() {
        let mut budget = Budget::new(TensorLimits::unbounded());
        let mut keys: Vec<_> = (0..=MODULAR_ROWS)
            .map(|i| {
                let head = crate::TensorHead::unsymmetric(i.to_string(), Vec::new());
                let factor = TensorFactor::new(head, Vec::new()).unwrap();
                RelationMonomial::new(TensorProduct::new(vec![factor]).unwrap())
            })
            .collect();
        keys.sort();
        let prime = symrs::math::modular::large_primes(1).next().unwrap();
        let scale = BigRational::new(prime.into(), 5.into());
        let mut rows: Vec<_> = keys[1..]
            .iter()
            .map(|key| {
                Row::from([
                    (key.clone(), BigRational::one()),
                    (keys[0].clone(), -&scale),
                ])
            })
            .collect();
        let x = symrs::Expr::symbol("x");
        let mut state = Straightening::new(
            Row::from([(keys[MODULAR_ROWS].clone(), x.clone())]),
            &budget,
        );
        state.insert_block(&mut rows, &mut budget).unwrap();
        assert_eq!(state.input.len(), 1);
        assert_eq!(state.input[&keys[0]], x.scaled(&scale));
    }

    #[test]
    fn fourth_derivative_commutators_preserve_symbolic_lower_order_tails() {
        let connection = CovariantConnection::torsion_free(TensorMetric::new("g"), "R");
        let vector = crate::TensorHead::unsymmetric("v", vec![Variance::Covariant]);
        let jet = TensorFactor::new(vector, vec![Index::covariant("e")])
            .unwrap()
            .with_derivative_slots(
                ["d", "c", "b", "a"]
                    .map(|name| (Index::covariant(name), Grading::Bosonic))
                    .into(),
            );
        let product = TensorProduct::new(vec![jet]).unwrap();
        let x = symrs::Expr::symbol("x");
        let run = |limits| {
            let mut generated = 0;
            let result = eliminate(
                [(&x, &product)],
                None,
                &mut Budget::new(limits),
                ColumnOrder::Canonical,
                |p, b, _| {
                    let rows = connection.derivative_relations(p, b)?;
                    generated += rows.len();
                    Ok(rows)
                },
            )
            .unwrap();
            assert!(generated >= MODULAR_ROWS);
            assert!(
                result
                    .keys()
                    .any(|p| RelationMonomial::new(p.clone()).total_order < 4)
            );
            result
        };
        assert_eq!(
            run(TensorLimits::unbounded()),
            run(TensorLimits::unbounded().with_relation_steps(1_000_000))
        );
    }

    #[test]
    fn local_bianchi_span_of_two_skew_colors() {
        // Each adjacent color exchange adds a relation u + (i i+1)u.
        // Together with all uncut-slot permutations of the selected layout
        // they must span every word. For >2 on either side the layout is
        // empty: the alternating projection itself must then vanish.
        let mut budget = Budget::new(TensorLimits::unbounded());
        for (order, rank) in [(0, 2), (1, 5)] {
            let words = curvature_words(order);
            for left in 0..=4 + order {
                for right in 0..=4 + order - left {
                    let mut state = Straightening::new(Row::<BigRational>::new(), &budget);
                    for (word, row) in &words {
                        let (a, b) = word[order..].split_at(2);
                        if left <= 2
                            && right <= 2
                            && a[..left].iter().copied().eq(0..left)
                            && b[..right].iter().copied().eq(left..left + right)
                        {
                            state.insert(row.clone(), &mut budget).unwrap();
                        }
                        for i in (1..left).chain(left + 1..left + right) {
                            let mut swapped = word.clone();
                            let first = word.iter().position(|&x| x == i - 1).unwrap();
                            let second = word.iter().position(|&x| x == i).unwrap();
                            swapped.swap(first, second);
                            let mut relation = row.clone();
                            for (key, value) in &words[&swapped] {
                                add_term(&mut relation, key.clone(), value.clone());
                            }
                            state.insert(relation, &mut budget).unwrap();
                        }
                    }
                    assert_eq!(
                        state.relations.rank(),
                        rank,
                        "order={order} colors={left},{right}"
                    );
                }
            }
        }
    }
}
