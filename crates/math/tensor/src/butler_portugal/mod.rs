//! Signed double-coset search for variance-preserving Einstein contractions.

mod components;
mod search;

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::num::NonZeroUsize;

use num_rational::BigRational;

use super::budget::{Budget, TensorError};
use super::group::slot_group;
use super::metric::contract_metrics;
use super::model::{Label, Sign, TensorFactor, TensorHead, TensorProduct};
use search::{DummyClasses, SlotSearch};

#[derive(Default)]
pub(super) struct ProductCanonicalization {
    slot_groups: SlotGroups,
}

impl ProductCanonicalization {
    pub(super) fn metric_minimum(
        &mut self,
        product: &TensorProduct,
        dimension: Option<NonZeroUsize>,
        budget: &mut Budget,
    ) -> Result<Option<(TensorProduct, BigRational)>, TensorError> {
        budget.check_size(product.factors().len(), product.indices().count())?;
        let (contracted, scalar) = contract_metrics(product, dimension)?;
        Ok(self
            .slot_minimum(&contracted, budget)?
            .map(|(key, sign)| (key, sign.apply(scalar))))
    }

    pub(super) fn slot_minimum(
        &mut self,
        product: &TensorProduct,
        budget: &mut Budget,
    ) -> Result<Option<(TensorProduct, Sign)>, TensorError> {
        budget.check_size(product.factors().len(), product.indices().count())?;
        budget.orbit_step()?;
        for factor in product.factors() {
            if factor.derivative_slots().len() != 0 && factor.head().is_parallel()? {
                return Ok(None);
            }
        }
        if let Some((components, sign)) = components::split(product)? {
            return self.disconnected(components, sign, budget);
        }
        self.connected(product.clone(), budget)
    }

    fn disconnected(
        &mut self,
        components: Vec<TensorProduct>,
        mut sign: Sign,
        budget: &mut Budget,
    ) -> Result<Option<(TensorProduct, Sign)>, TensorError> {
        let mut normalized = Vec::with_capacity(components.len());
        for component in components {
            symrs::check_cancelled()?;
            let Some((key, orientation)) = self.connected(component, budget)? else {
                return Ok(None);
            };
            sign = sign.times(orientation);
            normalized.push(key);
        }
        components::join(normalized, sign)
    }

    fn connected(
        &mut self,
        mut ordered: TensorProduct,
        budget: &mut Budget,
    ) -> Result<Option<(TensorProduct, Sign)>, TensorError> {
        let sign = ordered.sort_heads()?;
        let (layout, labels, dummies) = IndexLayout::encode(ordered);
        Ok(layout
            .minimum(&mut self.slot_groups, labels, dummies, budget)?
            .map(|(key, orientation)| (key, sign.times(orientation))))
    }
}

/// Rotations within a nonmetric factor preserve every metric bridge and
/// connected component. Encode a connected word only once for all its
/// slot relations; disconnected words still require graded component sorting.
pub(super) struct SlotRotations<'a> {
    source: &'a TensorProduct,
    encoded: Option<(IndexLayout, Vec<usize>, DummyClasses)>,
}

impl<'a> SlotRotations<'a> {
    pub(super) fn new(source: &'a TensorProduct) -> Result<Self, TensorError> {
        let encoded = components::split(source)?
            .is_none()
            .then(|| IndexLayout::encode(source.clone()));
        Ok(Self { source, encoded })
    }

    pub(super) fn core(&self) -> &TensorProduct {
        self.encoded
            .as_ref()
            .map_or(self.source, |(layout, _, _)| &layout.core)
    }

    pub(super) fn permute(
        &self,
        offset: usize,
        swaps: &[(usize, usize)],
        cache: &mut ProductCanonicalization,
        budget: &mut Budget,
    ) -> Result<Option<(TensorProduct, Sign)>, TensorError> {
        if let Some((layout, labels, dummies)) = &self.encoded {
            budget.orbit_step()?;
            let mut labels = labels.clone();
            for &(i, j) in swaps {
                labels.swap(offset + i, offset + j);
            }
            layout.minimum(&mut cache.slot_groups, labels, dummies.clone(), budget)
        } else {
            let mut labels: Vec<_> = self
                .source
                .indices()
                .map(|axis| axis.label().clone())
                .collect();
            for &(i, j) in swaps {
                labels.swap(offset + i, offset + j);
            }
            cache.slot_minimum(&self.source.relabeled(labels), budget)
        }
    }
}

type SlotGroups = BTreeMap<Vec<TensorHead>, SlotSearch>;

fn slot_search<'a>(
    groups: &'a mut SlotGroups,
    factors: &[TensorFactor],
) -> Result<&'a mut SlotSearch, TensorError> {
    let key = factors.iter().map(|factor| factor.head().clone()).collect();
    match groups.entry(key) {
        Entry::Occupied(entry) => Ok(entry.into_mut()),
        Entry::Vacant(entry) => {
            let group = slot_group(entry.key())?;
            Ok(entry.insert(SlotSearch::new(group)))
        }
    }
}

/// An invertible encoding of metric bridges as colored dummy edges. A bridge
/// must have both its legs bound to non-metric slots. Its symmetry and exchange
/// with identical bridges become endpoint reversals and pair exchanges in D.
struct IndexLayout {
    core: TensorProduct,
    free: Vec<Label>,
    bridge_start: usize,
    bridge_heads: Vec<TensorHead>,
}

impl IndexLayout {
    fn encode(ordered: TensorProduct) -> (Self, Vec<usize>, DummyClasses) {
        let free: Vec<_> = ordered
            .free_indices()
            .into_iter()
            .map(|index| index.label().clone())
            .collect();
        let (core, bridges) = extract_bridges(ordered);
        let mut ids: BTreeMap<_, _> = free.iter().cloned().zip(0..).collect();
        let bridge_labels: BTreeSet<_> = bridges.values().flatten().flatten().collect();
        for label in core.indices().map(|index| index.label()) {
            if !bridge_labels.contains(label) {
                let next = ids.len();
                ids.entry(label.clone()).or_insert(next);
            }
        }
        let bridge_start = ids.len();
        let mut classes = vec![bridge_start - free.len()];
        let mut bridge_heads = Vec::new();
        for (head, pairs) in bridges {
            classes.push(pairs.len());
            for [first, second] in pairs {
                let id = bridge_start + bridge_heads.len();
                ids.insert(first, id);
                ids.insert(second, id);
                bridge_heads.push(head.clone());
            }
        }
        let labels = core.indices().map(|index| ids[index.label()]).collect();
        let dummy_classes = DummyClasses::new(free.len(), &classes);
        (
            Self {
                core,
                free,
                bridge_start,
                bridge_heads,
            },
            labels,
            dummy_classes,
        )
    }

    fn minimum(
        &self,
        groups: &mut SlotGroups,
        labels: Vec<usize>,
        dummies: DummyClasses,
        budget: &mut Budget,
    ) -> Result<Option<(TensorProduct, Sign)>, TensorError> {
        if let [factor] = self.core.factors()
            && let Some(symmetry) = factor.head().full_symmetry()
        {
            // A full slot action forces equal variance. Repeated labels can
            // therefore only be the two ends of a symmetric metric bridge.
            let mut sorted = labels;
            let mut sign = Sign::Positive;
            if symmetry == Sign::Negative {
                if sorted.len() != self.free.len() {
                    return Ok(None);
                }
                let permutation = symrs::math::Permutation::new(sorted)?;
                if !permutation.is_even() {
                    sign = Sign::Negative;
                }
                sorted = (0..self.free.len()).collect();
            } else {
                sorted.sort_unstable();
            }
            let (product, orientation) = self.decode(sorted)?;
            return Ok(Some((product, sign.times(orientation))));
        }
        if self.free.len() == self.bridge_start && self.bridge_heads.is_empty() {
            return self.independent_slots(groups, labels, budget);
        }
        let group = slot_search(groups, self.core.factors())?;
        let Some((labels, sign)) = group.cached_minimum(labels, dummies, budget)? else {
            return Ok(None);
        };
        let (product, orientation) = self.decode(labels)?;
        Ok(Some((product, sign.times(orientation))))
    }

    fn independent_slots(
        &self,
        groups: &mut SlotGroups,
        mut labels: Vec<usize>,
        budget: &mut Budget,
    ) -> Result<Option<(TensorProduct, Sign)>, TensorError> {
        // With no dummy edges, the direct product of factor groups can be
        // minimized independently before quotienting by factor exchanges.
        let mut start = 0;
        let mut total_sign = Sign::Positive;
        for factor in self.core.factors() {
            symrs::check_cancelled()?;
            let rank = factor.indices().len();
            let end = start + rank;
            if !factor.head().generators().is_empty() {
                let group = slot_search(groups, std::slice::from_ref(factor))?;
                let Some((best, sign)) = group.cached_minimum(
                    labels[start..end].to_vec(),
                    DummyClasses::new(self.free.len(), &[]),
                    budget,
                )?
                else {
                    return Ok(None);
                };
                labels[start..end].copy_from_slice(&best);
                total_sign = total_sign.times(sign);
            }
            start = end;
        }
        let (mut product, orientation) = self.decode(labels)?;
        let exchanges = product.sort_factors_by(TensorFactor::cmp)?;
        Ok(Some((
            product,
            total_sign.times(orientation).times(exchanges),
        )))
    }

    fn decode(&self, images: Vec<usize>) -> Result<(TensorProduct, Sign), TensorError> {
        let mut metrics = Vec::new();
        let mut pending = vec![None; self.bridge_heads.len()];
        let mut next = self.bridge_start - self.free.len();
        let relabeled = self.core.relabeled(images.into_iter().map(|id| {
            if id < self.free.len() {
                return self.free[id].clone();
            }
            if id < self.bridge_start {
                return Label::Dummy(id - self.free.len());
            }
            let edge = id - self.bridge_start;
            let label = Label::Dummy(next);
            next += 1;
            if let Some(first) = pending[edge].take() {
                metrics.push(TensorFactor::with_labels(
                    self.bridge_heads[edge].clone(),
                    [first, label.clone()],
                ));
            } else {
                pending[edge] = Some(label.clone());
            }
            label
        }));
        if metrics.is_empty() {
            return Ok((relabeled, Sign::Positive));
        }
        let mut factors = relabeled.into_factors();
        factors.extend(metrics);
        let mut expanded = TensorProduct::from_valid_factors(factors);
        let sign = expanded.sort_factors_by(TensorFactor::cmp)?;
        let mut indices = BTreeMap::new();
        let product = expanded.relabeled(expanded.indices().map(|index| match index.label() {
            Label::Named(_) => index.label().clone(),
            Label::Dummy(id) => {
                let next = indices.len();
                Label::Dummy(*indices.entry(*id).or_insert(next))
            }
        }));
        Ok((product, sign))
    }
}

fn extract_bridges(
    product: TensorProduct,
) -> (TensorProduct, BTreeMap<TensorHead, Vec<[Label; 2]>>) {
    let boundary: BTreeSet<_> = product
        .factors()
        .iter()
        .filter(|factor| !factor.head().is_metric())
        .flat_map(TensorFactor::indices)
        .map(|index| index.label().clone())
        .collect();
    let mut bridges = BTreeMap::<_, Vec<_>>::new();
    let core = product
        .into_factors()
        .into_iter()
        .filter(|factor| {
            if factor.head().is_metric()
                && factor
                    .indices()
                    .iter()
                    .all(|index| boundary.contains(index.label()))
            {
                bridges
                    .entry(factor.head().clone())
                    .or_default()
                    .push(std::array::from_fn(|i| factor.indices()[i].label().clone()));
                false
            } else {
                true
            }
        })
        .collect();
    (TensorProduct::from_valid_factors(core), bridges)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, VecDeque};

    use super::*;
    use crate::group::next_permutation;
    use crate::{SignedPermutation, SignedPermutationGroup, TensorLimits};

    #[test]
    fn forced_suffix_breaks_a_dummy_tie_before_orbit_debit() {
        let swap = SignedPermutation::new([1, 0, 2, 3], Sign::Negative).unwrap();
        let group = SignedPermutationGroup::new(4, &[swap]).unwrap();
        let mut scratch = search::SearchScratch::default();
        // Both images start with the first unused dummy. The stabilizer
        // fixes every later slot, so only the least suffix should be charged.
        for (word, sign) in [
            ([0, 1, 0, 1], Sign::Positive),
            ([0, 1, 1, 0], Sign::Negative),
        ] {
            let mut budget = Budget::new(TensorLimits::unbounded().with_orbit_steps(1));
            let result = scratch
                .minimum(&group, &word, DummyClasses::new(0, &[2]), &mut budget)
                .unwrap();
            assert_eq!(result, Some((vec![0, 1, 0, 1], sign)));
        }
    }

    #[test]
    fn prefix_search_matches_exhaustive_signed_orbits() {
        const DEGREE: usize = 8;
        for sign in [Sign::Positive, Sign::Negative] {
            let generators = [
                SignedPermutation::new([1, 0, 2, 3, 4, 5, 6, 7], sign).unwrap(),
                SignedPermutation::new([1, 2, 3, 0, 4, 5, 6, 7], sign).unwrap(),
                SignedPermutation::new([0, 1, 2, 3, 5, 6, 7, 4], Sign::Positive).unwrap(),
            ];
            let group = SignedPermutationGroup::new(DEGREE, &generators).unwrap();
            let mut cached = SlotSearch::new(group.clone().into());
            let exhaustive = enumerate(DEGREE, &generators);
            for (free, sizes, left, mut right) in [
                (0, &[4][..], [0, 1, 2, 3], [0, 1, 2, 3]),
                (0, &[2, 2], [2, 0, 3, 1], [0, 1, 2, 3]),
                (2, &[3], [0, 2, 3, 4], [1, 2, 3, 4]),
                (4, &[2], [0, 1, 4, 5], [2, 3, 4, 5]),
            ] {
                loop {
                    let labels: Vec<_> = left.into_iter().chain(right).collect();
                    let expected = reference_minimum(&labels, free, sizes, &exhaustive);
                    let classes = DummyClasses::new(free, sizes);
                    let reused = cached
                        .cached_minimum(
                            labels.clone(),
                            classes.clone(),
                            &mut Budget::new(TensorLimits::default()),
                        )
                        .unwrap();
                    assert_eq!(reused, expected, "cached minimum on {labels:?}");
                    let actual = search::SearchScratch::default()
                        .minimum(
                            &group,
                            &labels,
                            classes,
                            &mut Budget::new(TensorLimits::default()),
                        )
                        .unwrap();
                    assert_eq!(
                        actual, expected,
                        "free axes: {free}, right slots: {right:?}"
                    );
                    if next_permutation(&mut right).is_none() {
                        break;
                    }
                }
            }
        }
    }

    fn enumerate(degree: usize, generators: &[SignedPermutation]) -> BTreeSet<SignedPermutation> {
        let identity = SignedPermutation::identity(degree);
        let mut group = BTreeSet::from([identity.clone()]);
        let mut pending = VecDeque::from([identity]);
        while let Some(element) = pending.pop_front() {
            for generator in generators {
                let new = element.compose(generator);
                if group.insert(new.clone()) {
                    pending.push_back(new);
                }
            }
        }
        group
    }

    fn reference_minimum(
        labels: &[usize],
        free: usize,
        sizes: &[usize],
        exhaustive: &BTreeSet<SignedPermutation>,
    ) -> Option<(Vec<usize>, Sign)> {
        let mut reached = BTreeMap::new();
        for permutation in exhaustive {
            let mut classes = Vec::new();
            let mut start = free;
            for &size in sizes {
                classes.push((start..start + size, BTreeMap::new()));
                start += size;
            }
            let relabeled: Vec<_> = permutation
                .images()
                .iter()
                .map(|&i| {
                    let value = labels[i];
                    let Some((range, names)) = classes.iter_mut().find(|(r, _)| r.contains(&value))
                    else {
                        return value;
                    };
                    let id = range.start + names.len();
                    *names.entry(value).or_insert(id)
                })
                .collect();
            let sign = permutation.sign();
            if reached
                .insert(relabeled, sign)
                .is_some_and(|other| other != sign)
            {
                return None;
            }
        }
        reached.pop_first()
    }
}
