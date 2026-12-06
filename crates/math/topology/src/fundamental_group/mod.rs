//! Edge-path presentations and van Kampen pushouts of fundamental groups.

mod edge_path;
mod order;

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::Zero;

use crate::homology::AbelianGroup;
use crate::matrix::matrix;
use crate::{Result, TopologyError};

pub use self::edge_path::{
    cw_fundamental_group, simplicial_fundamental_group, simplicial_van_kampen,
};
pub use self::order::GroupOrderLimits;

/// One occurrence of a zero-based generator or its inverse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GroupLetter {
    pub generator: usize,
    pub inverse: bool,
}

impl GroupLetter {
    /// Reverse the direction of this letter.
    #[must_use]
    pub const fn inverted(self) -> Self {
        Self {
            inverse: !self.inverse,
            ..self
        }
    }
}

/// A finite generator–relator presentation with cyclically reduced nonempty relators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupPresentation {
    generator_count: usize,
    relators: Vec<Vec<GroupLetter>>,
}

impl GroupPresentation {
    /// Construct a presentation, reducing and discarding trivial relators.
    ///
    /// # Errors
    /// Returns [`TopologyError::InvalidGroupWord`] if a letter refers to an absent generator.
    pub fn new(generator_count: usize, relators: Vec<Vec<GroupLetter>>) -> Result<Self> {
        if relators
            .iter()
            .any(|word| !word_in_range(word, generator_count))
        {
            return Err(TopologyError::InvalidGroupWord);
        }
        Ok(Self::from_relators(generator_count, relators))
    }

    /// The number of generators (with indices `0..generator_count`).
    #[must_use]
    pub const fn generator_count(&self) -> usize {
        self.generator_count
    }

    /// The nonempty relators in presentation order.
    #[must_use]
    pub fn relators(&self) -> &[Vec<GroupLetter>] {
        &self.relators
    }

    /// Eliminate any generator occurring exactly once in some relator, repeating
    /// until no such relator remains. This preserves the presented group and
    /// renumbers the remaining generators, but can lengthen the other relators.
    /// It is not a normal form or a word-problem solver.
    #[must_use]
    pub fn tietze_simplify(mut self) -> Self {
        while let Some((relation, position)) = self.elimination_site() {
            let relator = self.relators.remove(relation);
            let letter = relator[position];
            let rotated = relator[position + 1..]
                .iter()
                .chain(&relator[..position])
                .copied();
            let replacement: Vec<_> = if letter.inverse {
                rotated.collect()
            } else {
                rotated.rev().map(GroupLetter::inverted).collect()
            };
            for word in &mut self.relators {
                *word = substitute(std::mem::take(word), letter.generator, &replacement);
            }
            self.relators.retain(|word| !word.is_empty());
            self.generator_count -= 1;
        }
        self
    }

    /// Compute the free rank and invariant factors by Smith reduction of exponent sums.
    ///
    /// # Errors
    /// Returns an error if the presentation matrix or its Smith reduction exceeds limits.
    pub fn abelianization(&self) -> Result<AbelianGroup> {
        let mut relations = matrix(self.generator_count, self.relators.len(), |_, _| {
            BigInt::zero()
        })?;
        for (relation, word) in self.relators.iter().enumerate() {
            for &letter in word {
                let count = &mut relations[(letter.generator, relation)];
                if letter.inverse {
                    *count -= 1u8;
                } else {
                    *count += 1u8;
                }
            }
        }
        AbelianGroup::from_presentation(&relations)
    }

    fn from_relators(
        generator_count: usize,
        relators: impl IntoIterator<Item = Vec<GroupLetter>>,
    ) -> Self {
        let relators = relators
            .into_iter()
            .filter_map(|word| {
                let mut reduced = Vec::with_capacity(word.len());
                for letter in word {
                    push_reduced(&mut reduced, letter);
                }
                cyclically_reduce(&mut reduced);
                (!reduced.is_empty()).then_some(reduced)
            })
            .collect();
        Self {
            generator_count,
            relators,
        }
    }

    fn elimination_site(&self) -> Option<(usize, usize)> {
        self.relators
            .iter()
            .enumerate()
            .find_map(|(relation, word)| {
                let mut positions = BTreeMap::new();
                for (position, letter) in word.iter().enumerate() {
                    positions
                        .entry(letter.generator)
                        .and_modify(|site| *site = None)
                        .or_insert(Some(position));
                }
                positions
                    .into_values()
                    .flatten()
                    .next()
                    .map(|position| (relation, position))
            })
    }
}

/// Present the pushout by identifying the given images of each common generator.
///
/// The two image lists specify homomorphisms from the same free group. If the
/// lists come from maps out of a presented group, this gives the same pushout;
/// the caller is responsible for those maps respecting the source relations.
/// The maps need not be injective.
///
/// # Errors
/// Returns an error if the image counts differ, a word uses a generator absent
/// from its target presentation, or the combined generator count overflows.
pub fn van_kampen(
    left: &GroupPresentation,
    right: &GroupPresentation,
    to_left: &[Vec<GroupLetter>],
    to_right: &[Vec<GroupLetter>],
) -> Result<GroupPresentation> {
    if to_left.len() != to_right.len()
        || to_left
            .iter()
            .any(|word| !word_in_range(word, left.generator_count))
        || to_right
            .iter()
            .any(|word| !word_in_range(word, right.generator_count))
    {
        return Err(TopologyError::InvalidGroupHomomorphism);
    }
    let count = left
        .generator_count
        .checked_add(right.generator_count)
        .ok_or(TopologyError::SizeOverflow)?;
    let offset = |letter: GroupLetter| GroupLetter {
        generator: left.generator_count + letter.generator,
        ..letter
    };
    let right_relators = right
        .relators
        .iter()
        .map(|word| word.iter().copied().map(offset).collect());
    let identifications = to_left.iter().zip(to_right).map(|(lhs, rhs)| {
        lhs.iter()
            .copied()
            .chain(
                rhs.iter()
                    .rev()
                    .copied()
                    .map(GroupLetter::inverted)
                    .map(offset),
            )
            .collect()
    });
    Ok(GroupPresentation::from_relators(
        count,
        left.relators
            .iter()
            .cloned()
            .chain(right_relators)
            .chain(identifications),
    ))
}

fn word_in_range(word: &[GroupLetter], generator_count: usize) -> bool {
    word.iter().all(|letter| letter.generator < generator_count)
}

fn substitute(
    word: Vec<GroupLetter>,
    generator: usize,
    replacement: &[GroupLetter],
) -> Vec<GroupLetter> {
    let mut result = Vec::with_capacity(word.len());
    let mut push = |letter: GroupLetter| {
        let letter = GroupLetter {
            generator: letter.generator - usize::from(letter.generator > generator),
            ..letter
        };
        push_reduced(&mut result, letter);
    };
    for letter in word {
        if letter.generator != generator {
            push(letter);
        } else if letter.inverse {
            replacement
                .iter()
                .rev()
                .copied()
                .map(GroupLetter::inverted)
                .for_each(&mut push);
        } else {
            replacement.iter().copied().for_each(&mut push);
        }
    }
    cyclically_reduce(&mut result);
    result
}

fn push_reduced(word: &mut Vec<GroupLetter>, letter: GroupLetter) {
    if word.last() == Some(&letter.inverted()) {
        word.pop();
    } else {
        word.push(letter);
    }
}

fn cyclically_reduce(word: &mut Vec<GroupLetter>) {
    let trim = word
        .iter()
        .zip(word.iter().rev())
        .take(word.len() / 2)
        .take_while(|(left, right)| **left == right.inverted())
        .count();
    if trim > 0 {
        word.truncate(word.len() - trim);
        word.drain(..trim);
    }
}

#[cfg(test)]
mod tests;
