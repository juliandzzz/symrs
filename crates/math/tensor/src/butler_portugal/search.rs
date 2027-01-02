//! Prefix refinement over the slot BSGS and implicit dummy stabilizer chains.

use std::collections::{BTreeMap, btree_map::Entry};
use std::sync::Arc;

use crate::budget::{Budget, TensorError};
use crate::group::SignedPermutationGroup;
use crate::model::{Sign, SignedPermutation};

/// Work shared by contractions with the same ordered tensor heads. Keys
/// depend on dummy classes and free-label order, not actual index names.
type Image = Option<(Vec<usize>, Sign)>;
pub(super) struct SlotSearch {
    group: Arc<SignedPermutationGroup>,
    minima: BTreeMap<(DummyClasses, Vec<usize>), Image>,
    scratch: SearchScratch,
}

impl SlotSearch {
    pub(super) fn new(group: Arc<SignedPermutationGroup>) -> Self {
        Self {
            group,
            minima: BTreeMap::new(),
            scratch: SearchScratch::default(),
        }
    }

    pub(super) fn cached_minimum(
        &mut self,
        mut labels: Vec<usize>,
        dummies: DummyClasses,
        budget: &mut Budget,
    ) -> Result<Image, TensorError> {
        // Cheap signed generator sweeps coalesce equivalent orientations of
        // repeated factors before the full double-coset search. This key need
        // not be globally minimal: a miss always runs the complete search.
        let mut sign = Sign::Positive;
        let candidate = &mut self.scratch.candidate;
        let scratch = &mut self.scratch.renaming;
        candidate.clear();
        dummies.rename(labels.iter().copied(), candidate, scratch);
        std::mem::swap(candidate, &mut labels);
        for _ in 0..labels.len() {
            let mut changed = false;
            for action in self
                .group
                .base()
                .rev()
                .flat_map(|level| self.group.transversal(level).skip(1))
            {
                symrs::check_cancelled()?;
                candidate.clear();
                dummies.rename(
                    action.images().iter().map(|&i| labels[i]),
                    candidate,
                    scratch,
                );
                if *candidate < labels {
                    std::mem::swap(candidate, &mut labels);
                    sign = sign.times(action.sign());
                    changed = true;
                } else if *candidate == labels && action.sign() == Sign::Negative {
                    return Ok(None);
                }
            }
            if !changed {
                break;
            }
        }
        let value = match self.minima.entry((dummies, labels)) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let (classes, labels) = entry.key();
                let value = self
                    .scratch
                    .minimum(&self.group, labels, classes.clone(), budget)?;
                entry.insert(value)
            }
        };
        Ok(value
            .as_ref()
            .map(|(labels, orientation)| (labels.clone(), sign.times(*orientation))))
    }
}

/// Store rows in one arena. Only the small offset/sign pairs move during
/// deduplication, and both generations retain their capacity across searches.
#[derive(Default)]
struct Frontier {
    words: Vec<usize>,
    rows: Vec<(usize, Sign)>,
}

impl Frontier {
    fn clear(&mut self) {
        self.words.clear();
        self.rows.clear();
    }

    fn push(&mut self, word: &[usize], sign: Sign) -> Result<(), TensorError> {
        self.words
            .try_reserve(word.len())
            .map_err(|_| TensorError::SizeOverflow)?;
        self.rows
            .try_reserve(1)
            .map_err(|_| TensorError::SizeOverflow)?;
        self.rows.push((self.words.len(), sign));
        self.words.extend_from_slice(word);
        Ok(())
    }

    fn iter(&self, degree: usize) -> impl Iterator<Item = (&[usize], Sign)> {
        self.rows
            .iter()
            .map(move |&(start, sign)| (&self.words[start..start + degree], sign))
    }

    // The slot orbit is a full symmetric block. Gather its least color
    // without changing first-occurrence order within that color.
    fn gather(
        &mut self,
        orbit: std::ops::Range<usize>,
        below: usize,
        exchange: Sign,
    ) -> Result<(), TensorError> {
        for (start, sign) in &mut self.rows {
            symrs::check_cancelled()?;
            let slots = &mut self.words[*start..][orbit.clone()];
            let mut dest = 0;
            for i in 0..slots.len() {
                if slots[i] >= below {
                    continue;
                }
                if i != dest {
                    slots.swap(i, dest);
                    *sign = sign.times(exchange);
                }
                dest += 1;
            }
        }
        Ok(())
    }

    fn merge(&mut self, degree: usize, budget: &mut Budget) -> Result<bool, TensorError> {
        let suffix = |offset: usize| &self.words[offset..offset + degree];
        self.rows
            .sort_unstable_by(|a, b| suffix(a.0).cmp(suffix(b.0)));
        let mut consistent = true;
        self.rows.dedup_by(|a, b| {
            let equal = suffix(a.0) == suffix(b.0);
            if equal && a.1 != b.1 {
                consistent = false;
            }
            equal
        });
        for _ in &self.rows {
            budget.orbit_step()?;
        }
        Ok(consistent)
    }
}

#[derive(Default)]
pub(super) struct SearchScratch {
    renaming: RenameScratch,
    candidate: Vec<usize>,
    current: Frontier,
    next: Frontier,
}

impl SearchScratch {
    /// At depth i the remaining slot group fixes slots 0..i. Retain the
    /// least image under the residual dummy group, including any immediately
    /// following forced slots, before interning distinct suffixes.
    pub(super) fn minimum(
        &mut self,
        slots: &SignedPermutationGroup,
        labels: &[usize],
        mut dummies: DummyClasses,
        budget: &mut Budget,
    ) -> Result<Image, TensorError> {
        if slots.has_negative_identity() {
            return Ok(None);
        }
        let Self {
            renaming,
            candidate,
            current,
            next,
        } = self;
        let degree = slots.degree();
        current.clear();
        candidate.clear();
        dummies.rename(labels.iter().copied(), candidate, renaming);
        current.push(candidate, Sign::Positive)?;
        let mut level = 0;
        while level < degree {
            symrs::check_cancelled()?;
            if slots.transversal(level).len() == 1 {
                dummies.fix(current.words[level]);
                level += 1;
                continue;
            }
            let transferred = dummies.transfer_block(slots, current, level)?;
            let suffix = level + transferred;
            let mut end = suffix.max(level + 1);
            while end < degree && slots.transversal(end).len() == 1 {
                end += 1;
            }
            let images = if transferred == 0 {
                slots.transversal(level).len()
            } else {
                1
            };
            let transports = || slots.transversal(level).take(images);
            let least = current
                .iter(degree)
                .flat_map(|(word, _)| transports().map(move |t| word[t.images()[level]]))
                .map(|value| dummies.least_image(value))
                .min()
                .expect("nonempty slot orbit");
            next.clear();
            for (word, sign) in current.iter(degree) {
                symrs::check_cancelled()?;
                for transport in transports() {
                    symrs::check_cancelled()?;
                    let images = transport.images();
                    if dummies.least_image(word[images[level]]) != least {
                        continue;
                    }
                    candidate.clear();
                    candidate.extend_from_slice(&word[..suffix]);
                    let orientation = dummies.rename(
                        images[suffix..].iter().map(|&i| word[i]),
                        candidate,
                        renaming,
                    );
                    if !next.rows.is_empty() && end > level + 1 {
                        match candidate[level + 1..end].cmp(&next.words[level + 1..end]) {
                            std::cmp::Ordering::Greater => continue,
                            std::cmp::Ordering::Less => next.clear(),
                            std::cmp::Ordering::Equal => {}
                        }
                    }
                    next.push(candidate, sign.times(transport.sign()).times(orientation))?;
                }
            }
            if !next.merge(degree, budget)? {
                return Ok(None);
            }
            for &value in &next.words[suffix..end] {
                dummies.fix(value);
            }
            std::mem::swap(current, next);
            level = end;
        }
        debug_assert_eq!(current.rows.len(), 1);
        Ok(Some((current.words[..degree].to_vec(), current.rows[0].1)))
    }
}

// Adjacent transpositions fixing every other slot certify the entire
// orbit as an independent symmetric factor, whatever its presentation.
fn full_block_sign(
    slots: &SignedPermutationGroup,
    level: usize,
    count: usize,
) -> Result<Option<Sign>, TensorError> {
    let swap = |i: usize, sign| {
        let mut images: Vec<_> = slots.base().collect();
        images.swap(i, i + 1);
        slots.contains(&SignedPermutation::from_valid_images(images, sign))
    };
    let Some(sign) = [Sign::Positive, Sign::Negative]
        .into_iter()
        .find(|&sign| swap(level, sign))
    else {
        return Ok(None);
    };
    for i in level + 1..level + count - 1 {
        symrs::check_cancelled()?;
        if !swap(i, sign) {
            return Ok(None);
        }
    }
    Ok(Some(sign))
}

/// Unused pairs admit arbitrary renaming by class. After fixing one end,
/// a symmetric slot block may induce a signed action on the other ends.
#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct DummyClasses {
    class_of: Vec<usize>,
    next: Vec<usize>,
    // Final entries of `next`, one per transferred class (first, end, swap).
    induced: Vec<(usize, usize, Sign)>,
}

impl DummyClasses {
    pub(super) fn new(free: usize, sizes: &[usize]) -> Self {
        let mut class_of = vec![0; free];
        let mut next = vec![free];
        for (i, &size) in sizes.iter().enumerate() {
            next.push(class_of.len());
            class_of.extend(std::iter::repeat_n(i + 1, size));
        }
        Self {
            class_of,
            next,
            induced: Vec::new(),
        }
    }

    fn least_image(&self, value: usize) -> usize {
        value.min(self.next[self.class_of[value]])
    }

    fn fix(&mut self, value: usize) {
        let next = &mut self.next[self.class_of[value]];
        *next += usize::from(value == *next);
    }

    // The full symmetric action on a block of first endpoints is also an
    // action on their partners: swap the slots, then rename both pairs back.
    // Fix the entire block and defer that (possibly alternating) action to
    // the suffix instead of carrying every bijection through the frontier.
    fn transfer_block(
        &mut self,
        slots: &SignedPermutationGroup,
        current: &mut Frontier,
        level: usize,
    ) -> Result<usize, TensorError> {
        let orbit = level..level + slots.transversal(level).len();
        let labels = &current.words[orbit.clone()];
        let first = *labels.iter().min().expect("nonempty slot orbit");
        let class = self.class_of[first];
        if first != self.next[class] || class >= self.next.len() - self.induced.len() {
            return Ok(0);
        }
        let count = labels
            .iter()
            .filter(|&&id| self.class_of[id] == class)
            .count();
        if count < 2 {
            return Ok(0);
        }
        let end = first.checked_add(count).ok_or(TensorError::SizeOverflow)?;
        // Renaming numbers fresh pairs consecutively. A repeated label
        // here would be an internal edge, not a partner in the suffix.
        for (word, _) in current.iter(slots.degree()) {
            symrs::check_cancelled()?;
            let block = &word[orbit.clone()];
            if block.iter().any(|&id| id < first)
                || block
                    .iter()
                    .copied()
                    .filter(|&id| self.class_of[id] == class)
                    .ne(first..end)
            {
                return Ok(0);
            }
        }
        let Some(sign) = full_block_sign(slots, level, orbit.len())? else {
            return Ok(0);
        };
        if count != orbit.len() {
            current.gather(orbit, end, sign)?;
        }
        self.class_of[first..end].fill(self.next.len());
        self.next[class] = end;
        self.next.push(first);
        self.induced.push((first, end, sign));
        Ok(count)
    }

    /// Chooses the unique first-occurrence representative of a suffix under D.
    fn rename(
        &self,
        suffix: impl Iterator<Item = usize>,
        target: &mut Vec<usize>,
        scratch: &mut RenameScratch,
    ) -> Sign {
        scratch.next.clone_from(&self.next);
        scratch.assigned.resize(self.class_of.len(), usize::MAX);
        scratch.assigned.fill(usize::MAX);
        target.extend(suffix.map(|value| {
            let class = self.class_of[value];
            if value < self.next[class] {
                return value;
            }
            let assigned = &mut scratch.assigned[value];
            if *assigned == usize::MAX {
                *assigned = scratch.next[class];
                scratch.next[class] += 1;
            }
            *assigned
        }));
        // On each induced class the unused partners occur exactly once.
        // Undo their permutation in-place; each swap carries the block sign.
        let mut sign = Sign::Positive;
        for &(start, end, exchange) in &self.induced {
            if exchange == Sign::Positive {
                continue;
            }
            for i in start..end {
                while scratch.assigned[i] != usize::MAX && scratch.assigned[i] != i {
                    let j = scratch.assigned[i];
                    scratch.assigned.swap(i, j);
                    sign = sign.times(exchange);
                }
            }
        }
        sign
    }
}

#[derive(Default)]
struct RenameScratch {
    next: Vec<usize>,
    assigned: Vec<usize>,
}
