//! Braid words and their faithful Artin action on a free group.

use std::collections::BTreeMap;

use crate::{Result, TopologyError};

use super::{CrossingSign, KnotsLimits, LinkDiagram, PdCrossing, check_limit};

/// An Artin braid word. Rust equality compares presentations; use
/// [`BraidWord::equivalent`] to compare elements of the braid group.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BraidWord {
    strands: usize,
    letters: Vec<i32>,
}

impl BraidWord {
    /// Letters are signed, one-based generator indices, with the top crossing first.
    pub fn new(strands: usize, letters: impl IntoIterator<Item = i32>) -> Result<Self> {
        if strands == 0 || strands > i32::MAX as usize {
            return Err(TopologyError::InvalidBraidWord { strands });
        }
        let letters = letters.into_iter().collect::<Vec<_>>();
        if letters
            .iter()
            .any(|&letter| letter == 0 || letter.unsigned_abs() as usize >= strands)
        {
            return Err(TopologyError::InvalidBraidWord { strands });
        }
        Ok(Self { strands, letters })
    }

    pub fn strands(&self) -> usize {
        self.strands
    }

    pub fn letters(&self) -> &[i32] {
        &self.letters
    }

    /// Places `rhs` below `self`; both words must be on the same number of strands.
    pub fn multiply(&self, rhs: &Self) -> Result<Self> {
        if self.strands != rhs.strands {
            return Err(TopologyError::IncompatibleDimensions);
        }
        Self::new(
            self.strands,
            self.letters.iter().chain(&rhs.letters).copied(),
        )
    }

    #[must_use]
    pub fn inverse(&self) -> Self {
        Self {
            strands: self.strands,
            letters: self.letters.iter().rev().map(|&x| -x).collect(),
        }
    }

    /// Positive or negative Markov stabilization on the rightmost strand.
    pub fn stabilize(&self, sign: CrossingSign) -> Result<Self> {
        let index = self.strands as i32;
        let letter = if sign == CrossingSign::Positive {
            index
        } else {
            -index
        };
        Self::new(
            self.strands + 1,
            self.letters.iter().copied().chain([letter]),
        )
    }

    /// Decides equality by comparing reduced free-group images under the Artin action.
    pub fn equivalent(&self, rhs: &Self, limits: KnotsLimits) -> Result<bool> {
        if self.strands != rhs.strands {
            return Ok(false);
        }
        Ok(self.artin_action(limits)? == rhs.artin_action(limits)?)
    }

    /// Closes bottom lane `i` to top lane `i` outside the braid.
    pub fn closure(&self) -> Result<LinkDiagram> {
        self.letters
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(self.strands))
            .ok_or(TopologyError::SizeOverflow)?;
        let mut frontier = BTreeMap::new();
        let rows = self
            .letters
            .iter()
            .enumerate()
            .map(|(crossing, &letter)| {
                let lane = letter.unsigned_abs() as usize - 1;
                let left = self.strands + 2 * crossing;
                let right = left + 1;
                let a = frontier.insert(lane, left).unwrap_or(lane);
                let b = frontier.insert(lane + 1, right).unwrap_or(lane + 1);
                if letter > 0 {
                    (CrossingSign::Positive, [b, a, left, right])
                } else {
                    (CrossingSign::Negative, [a, b, right, left])
                }
            })
            .collect::<Vec<_>>();
        let free_circles = self.strands - frontier.len();
        let closing_labels = frontier
            .into_iter()
            .map(|(lane, bottom)| (bottom, lane))
            .collect::<BTreeMap<_, _>>();
        let pd = rows
            .into_iter()
            .map(|(sign, arcs)| {
                PdCrossing::new(
                    sign,
                    arcs.map(|label| closing_labels.get(&label).copied().unwrap_or(label)),
                )
            })
            .collect::<Vec<_>>();
        LinkDiagram::from_pd(&pd, free_circles)
    }

    fn artin_action(&self, limits: KnotsLimits) -> Result<Vec<Vec<i32>>> {
        let limit = limits.max_artin_letters;
        let resource = "Artin image letters";
        let mut total = self.strands;
        check_limit(resource, total, limit)?;
        let mut images = (1..=self.strands as i32)
            .map(|i| vec![i])
            .collect::<Vec<_>>();
        for &letter in &self.letters {
            symrs_core::check_cancelled()?;
            let i = letter.unsigned_abs() as usize - 1;
            let (left, right) = images.split_at_mut(i + 1);
            let a = &mut left[i];
            let b = &mut right[0];
            let previous = if letter > 0 { b.len() } else { a.len() };
            let (conjugator, word) = if letter > 0 { (&*a, &*b) } else { (&*b, &*a) };
            let inv = conjugator.iter().rev().map(|&x| -x);
            let mut reduced = Vec::new();
            if letter > 0 {
                concatenate(
                    &mut reduced,
                    conjugator.iter().chain(word).copied().chain(inv),
                );
            } else {
                concatenate(
                    &mut reduced,
                    inv.chain(word.iter().chain(conjugator).copied()),
                );
            }
            total = (total - previous)
                .checked_add(reduced.len())
                .ok_or(TopologyError::SizeOverflow)?;
            check_limit(resource, total, limit)?;
            if letter > 0 {
                *b = std::mem::replace(a, reduced);
            } else {
                *a = std::mem::replace(b, reduced);
            }
        }
        Ok(images)
    }
}

fn concatenate(reduced: &mut Vec<i32>, word: impl IntoIterator<Item = i32>) {
    for letter in word {
        if reduced.last() == Some(&-letter) {
            reduced.pop();
        } else {
            reduced.push(letter);
        }
    }
}
