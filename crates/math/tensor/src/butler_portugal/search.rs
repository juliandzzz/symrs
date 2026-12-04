//! Prefix refinement over the slot BSGS and implicit dummy stabilizer chains.

use std::collections::{BTreeMap, btree_map::Entry};

use crate::budget::{Budget, TensorError};
use crate::group::SignedPermutationGroup;
use crate::model::Sign;

/// At depth i the remaining slot group fixes slots 0..i. Every extension
/// factors into one transversal at i followed by an element fixing also i.
/// Keep only extensions reaching the least index at i under the residual
/// dummy group, retaining distinct suffixes for the next depth.
pub(super) fn minimum(
    slots: &SignedPermutationGroup,
    labels: Vec<usize>,
    mut dummies: DummyClasses,
    budget: &mut Budget,
) -> Result<Option<(Vec<usize>, Sign)>, TensorError> {
    if slots.has_negative_identity() {
        return Ok(None);
    }
    let mut renaming = RenameScratch::default();
    let mut initial = Vec::with_capacity(labels.len());
    dummies.rename(labels.into_iter(), &mut initial, &mut renaming);
    let mut frontier = BTreeMap::from([(initial, Sign::Positive)]);
    for level in 0..slots.degree() {
        if slots.transversal(level).len() == 1 && frontier.len() == 1 {
            dummies.fix(frontier.first_key_value().unwrap().0[level]);
            continue;
        }
        let mut least = usize::MAX;
        let mut next = BTreeMap::new();
        for (labels, sign) in frontier {
            for transport in slots.transversal(level) {
                budget.orbit_step()?;
                let images = transport.images();
                let value = dummies.least_image(labels[images[level]]);
                if value > least {
                    continue;
                }
                if value < least {
                    next.clear();
                    least = value;
                }
                let mut candidate = labels[..level].to_vec();
                dummies.rename(
                    images[level..].iter().map(|&source| labels[source]),
                    &mut candidate,
                    &mut renaming,
                );
                let sign = sign.times(transport.sign());
                match next.entry(candidate) {
                    Entry::Vacant(entry) => {
                        entry.insert(sign);
                    }
                    Entry::Occupied(entry) if *entry.get() != sign => return Ok(None),
                    Entry::Occupied(_) => {}
                }
            }
        }
        frontier = next;
        dummies.fix(least);
    }
    debug_assert_eq!(frontier.len(), 1);
    Ok(frontier.pop_first())
}

/// Implicit stabilizer chain for the left dummy action. Each new pair fixes
/// both endpoints, leaving the full symmetric action on unused pairs of that
/// class. Fixed output-slot variances encode ordinary pair orientation;
/// symmetric metric pairs have no orientation and carry a positive sign.
pub(super) struct DummyClasses {
    class_of: Vec<usize>,
    next: Vec<usize>,
}

impl DummyClasses {
    pub(super) fn new(free: usize, sizes: &[usize]) -> Self {
        let mut class_of = vec![0; free];
        let mut next = vec![free];
        for (i, &size) in sizes.iter().enumerate() {
            next.push(class_of.len());
            class_of.extend(std::iter::repeat_n(i + 1, size));
        }
        Self { class_of, next }
    }

    fn least_image(&self, value: usize) -> usize {
        value.min(self.next[self.class_of[value]])
    }

    fn fix(&mut self, value: usize) {
        let next = &mut self.next[self.class_of[value]];
        *next += usize::from(value == *next);
    }

    /// Chooses the unique first-occurrence representative of a suffix under D.
    fn rename(
        &self,
        suffix: impl Iterator<Item = usize>,
        target: &mut Vec<usize>,
        scratch: &mut RenameScratch,
    ) {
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
    }
}

#[derive(Default)]
struct RenameScratch {
    next: Vec<usize>,
    assigned: Vec<usize>,
}
