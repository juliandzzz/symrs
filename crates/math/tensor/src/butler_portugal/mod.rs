//! Signed double-coset search for variance-preserving Einstein contractions.

mod search;

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use num_rational::BigRational;

use super::budget::{Budget, TensorError};
use super::group::SignedPermutationGroup;
use super::metric::contract_metrics;
use super::model::{
    Grading, Label, Sign, SignedPermutation, TensorFactor, TensorHead, TensorProduct,
};
use search::{DummyClasses, minimum};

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
        let (contracted, scalar) = contract_metrics(product, dimension);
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
        if product.factors().iter().any(|factor| {
            let (base, derivatives) = factor.head().derivative_data();
            !derivatives.is_empty() && (base.is_metric() || base.is_identity())
        }) {
            return Ok(None);
        }
        let mut ordered = product.clone();
        let sign = ordered.sort_heads();
        if ordered.factors().windows(2).any(|pair| {
            let head = pair[0].head();
            head.grading() == Grading::Fermionic
                && pair[0].indices().is_empty()
                && head == pair[1].head()
        }) {
            return Ok(None);
        }
        let (layout, labels, dummies) = IndexLayout::encode(ordered);
        Ok(layout
            .minimum(&mut self.slot_groups, labels, dummies, budget)?
            .map(|(key, orientation)| (key, sign.times(orientation))))
    }
}

type SlotGroups = BTreeMap<Vec<TensorHead>, SignedPermutationGroup>;

fn slot_group<'a>(
    groups: &'a mut SlotGroups,
    factors: &[TensorFactor],
) -> &'a SignedPermutationGroup {
    let key = factors.iter().map(|factor| factor.head().clone()).collect();
    groups.entry(key).or_insert_with(|| {
        let degree = factors.iter().map(|factor| factor.indices().len()).sum();
        SignedPermutationGroup::new(degree, &slot_generators(degree, factors))
            .expect("embedded slot generators have the product degree")
    })
}

fn slot_generators(degree: usize, factors: &[TensorFactor]) -> Vec<SignedPermutation> {
    let mut result = Vec::new();
    let mut start = 0;
    for (i, factor) in factors.iter().enumerate() {
        let rank = factor.indices().len();
        let end = start + rank;
        result.extend(factor.head().generators().iter().map(|generator| {
            let mut images: Vec<_> = (0..degree).collect();
            for (image, local) in images[start..end].iter_mut().zip(generator.images()) {
                *image = start + local;
            }
            SignedPermutation::from_valid_images(images, generator.sign())
        }));
        if rank != 0
            && factors
                .get(i + 1)
                .is_some_and(|next| next.head() == factor.head())
        {
            let mut images: Vec<_> = (0..degree).collect();
            images[start..end + rank].rotate_left(rank);
            let grading = factor.head().grading();
            result.push(SignedPermutation::from_valid_images(
                images,
                grading.exchange_sign(grading),
            ));
        }
        start = end;
    }
    result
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
        if self.free.len() == self.bridge_start && self.bridge_heads.is_empty() {
            return self.independent_slots(groups, labels, budget);
        }
        let group = slot_group(groups, self.core.factors());
        Ok(
            minimum(group, labels, dummies, budget)?.map(|(labels, sign)| {
                let (product, orientation) = self.decode(labels);
                (product, sign.times(orientation))
            }),
        )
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
            let rank = factor.indices().len();
            let end = start + rank;
            if !factor.head().generators().is_empty() {
                let group = slot_group(groups, std::slice::from_ref(factor));
                let Some((best, sign)) = minimum(
                    group,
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
        let (mut product, orientation) = self.decode(labels);
        let exchanges = product.sort_factors_by(TensorFactor::cmp);
        Ok(Some((
            product,
            total_sign.times(orientation).times(exchanges),
        )))
    }

    fn decode(&self, images: Vec<usize>) -> (TensorProduct, Sign) {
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
            return (relabeled, Sign::Positive);
        }
        let mut factors = relabeled.into_factors();
        factors.extend(metrics);
        let mut expanded = TensorProduct::from_valid_factors(factors);
        let sign = expanded.sort_factors_by(TensorFactor::cmp);
        let mut indices = BTreeMap::new();
        let product = expanded.relabeled(expanded.indices().map(|index| match index.label() {
            Label::Named(_) => index.label().clone(),
            Label::Dummy(id) => {
                let next = indices.len();
                Label::Dummy(*indices.entry(*id).or_insert(next))
            }
        }));
        (product, sign)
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
    use crate::TensorLimits;
    use crate::group::next_permutation;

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
            let exhaustive = enumerate(DEGREE, &generators);
            for free in [0, 2, 4] {
                let (left, mut right) = match free {
                    0 => ([0, 1, 2, 3], [0, 1, 2, 3]),
                    2 => ([0, 2, 3, 4], [1, 2, 3, 4]),
                    4 => ([0, 1, 4, 5], [2, 3, 4, 5]),
                    _ => unreachable!(),
                };
                loop {
                    let labels: Vec<_> = left.into_iter().chain(right).collect();
                    let expected = reference_minimum(&labels, free, &exhaustive);
                    let classes = DummyClasses::new(free, &[(DEGREE - free) / 2]);
                    let actual = minimum(
                        &group,
                        labels,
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
        exhaustive: &BTreeSet<SignedPermutation>,
    ) -> Option<(Vec<usize>, Sign)> {
        let mut reached = BTreeMap::new();
        for permutation in exhaustive {
            let mut names = BTreeMap::new();
            let relabeled: Vec<_> = permutation
                .images()
                .iter()
                .map(|&i| {
                    if labels[i] < free {
                        labels[i]
                    } else {
                        let id = free + names.len();
                        *names.entry(labels[i]).or_insert(id)
                    }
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
