//! Bounded Todd–Coxeter enumeration of right cosets.

use crate::math::permutation_group::Permutation;

use super::{FpGroupError, column, validate_word};

/// Resource bounds for a single coset enumeration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CosetEnumerationLimits {
    /// Total provisional cosets allocated, including those later identified.
    pub max_cosets: usize,
    /// Budget for table initialization, scans, and coincidence reconciliation.
    pub max_steps: usize,
}

impl CosetEnumerationLimits {
    /// Sets the maximum total number of provisional cosets.
    #[must_use]
    pub const fn with_max_cosets(mut self, max_cosets: usize) -> Self {
        self.max_cosets = max_cosets;
        self
    }

    /// Sets the enumeration work budget.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }
}

impl Default for CosetEnumerationLimits {
    fn default() -> Self {
        Self {
            max_cosets: 10_000,
            max_steps: 1_000_000,
        }
    }
}

/// A completed right coset table, with the subgroup itself at point zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CosetTable {
    rows: Vec<Vec<usize>>,
}

impl CosetTable {
    /// Returns the index of the subgroup.
    pub fn index(&self) -> usize {
        self.rows.len()
    }

    /// Returns the right-action table. Row `i` is coset `i`, with columns
    /// for the first generator and its inverse, then the second pair, and so on.
    pub fn rows(&self) -> &[Vec<usize>] {
        &self.rows
    }

    /// Acts on a coset by right multiplication (reading the word left to right).
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid coset index or signed generator index.
    pub fn act(&self, coset: usize, word: &[i32]) -> Result<usize, FpGroupError> {
        if coset >= self.index() {
            return Err(FpGroupError::CosetOutOfRange {
                coset,
                index: self.index(),
            });
        }
        validate_word(word, self.generator_count())?;
        Ok(word
            .iter()
            .fold(coset, |point, &letter| self.rows[point][column(letter)]))
    }

    /// Returns the permutation representation's images of the generators.
    ///
    /// The representation sends `g` to right multiplication by `g⁻¹`, so it
    /// is a homomorphism for [`Permutation::compose`]'s function composition.
    pub fn generator_permutations(&self) -> Vec<Permutation> {
        (0..self.generator_count())
            .map(|generator| {
                let inverse_column = 2 * generator + 1;
                self.permutation_from_action(|point| self.rows[point][inverse_column])
            })
            .collect()
    }

    /// Returns the permutation representation's image of a word.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid signed generator index.
    pub fn permutation(&self, word: &[i32]) -> Result<Permutation, FpGroupError> {
        validate_word(word, self.generator_count())?;
        Ok(self.permutation_from_action(|point| {
            word.iter()
                .rev()
                .fold(point, |point, &letter| self.rows[point][column(letter) ^ 1])
        }))
    }

    fn generator_count(&self) -> usize {
        self.rows[0].len() / 2
    }

    fn permutation_from_action(&self, image: impl FnMut(usize) -> usize) -> Permutation {
        let images = (0..self.index()).map(image).collect::<Vec<_>>();
        Permutation::new(images)
            .expect("right multiplication on a completed coset table is bijective")
    }
}

pub(super) fn enumerate(
    generator_count: usize,
    relators: &[Vec<i32>],
    subgroup_generators: &[Vec<i32>],
    limits: CosetEnumerationLimits,
) -> Result<CosetTable, FpGroupError> {
    let mut table = Enumeration {
        columns: 2 * generator_count,
        rows: Vec::new(),
        parent: Vec::new(),
        limits,
        remaining_steps: limits.max_steps,
    };
    table.allocate_coset()?;
    for word in subgroup_generators {
        table.impose_loop(0, word)?;
    }
    table.complete_rows(relators)?;
    Ok(table.finish())
}

struct Enumeration {
    columns: usize,
    rows: Vec<Vec<Option<usize>>>,
    parent: Vec<usize>,
    limits: CosetEnumerationLimits,
    remaining_steps: usize,
}

impl Enumeration {
    fn complete_rows(&mut self, relators: &[Vec<i32>]) -> Result<(), FpGroupError> {
        let mut row = 0;
        while row < self.rows.len() {
            if self.parent[row] == row {
                for relator in relators {
                    self.impose_loop(row, relator)?;
                }
                for letter in 0..self.columns {
                    self.follow_or_define(row, letter)?;
                }
            }
            row += 1;
        }
        Ok(())
    }

    fn impose_loop(&mut self, coset: usize, mut word: &[i32]) -> Result<(), FpGroupError> {
        self.spend(1)?;
        let start = self.root(coset);
        let (mut front, mut back) = (start, start);
        while let Some((&letter, tail)) = word.split_first() {
            self.spend(1)?;
            let Some(next) = self.follow(front, column(letter)) else {
                break;
            };
            front = next;
            word = tail;
        }
        while let Some((&letter, head)) = word.split_last() {
            self.spend(1)?;
            let Some(previous) = self.follow(back, column(letter) ^ 1) else {
                break;
            };
            back = previous;
            word = head;
        }
        if let Some((&last, prefix)) = word.split_last() {
            for &letter in prefix {
                front = self.follow_or_define(front, column(letter))?;
            }
            self.link(front, column(last), back)
        } else if front != back {
            self.reconcile(vec![(front, back)])
        } else {
            Ok(())
        }
    }

    fn follow_or_define(&mut self, source: usize, column: usize) -> Result<usize, FpGroupError> {
        self.spend(1)?;
        if let Some(target) = self.follow(source, column) {
            return Ok(target);
        }
        let target = self.allocate_coset()?;
        self.link(source, column, target)?;
        Ok(target)
    }

    fn allocate_coset(&mut self) -> Result<usize, FpGroupError> {
        let coset = self.rows.len();
        if coset == self.limits.max_cosets {
            return Err(FpGroupError::CosetLimit {
                limit: self.limits.max_cosets,
            });
        }
        self.spend(self.columns.max(1))?;
        self.rows.push(vec![None; self.columns]);
        self.parent.push(coset);
        Ok(coset)
    }

    fn spend(&mut self, steps: usize) -> Result<(), FpGroupError> {
        self.remaining_steps =
            self.remaining_steps
                .checked_sub(steps)
                .ok_or(FpGroupError::StepLimit {
                    limit: self.limits.max_steps,
                })?;
        Ok(())
    }

    fn follow(&mut self, source: usize, column: usize) -> Option<usize> {
        let source = self.root(source);
        self.rows[source][column].map(|target| self.root(target))
    }

    fn root(&mut self, mut coset: usize) -> usize {
        while self.parent[coset] != coset {
            let grandparent = self.parent[self.parent[coset]];
            self.parent[coset] = grandparent;
            coset = grandparent;
        }
        coset
    }

    fn link(&mut self, source: usize, column: usize, target: usize) -> Result<(), FpGroupError> {
        let (source, target) = (self.root(source), self.root(target));
        let mut pending = Vec::new();
        self.insert_edge(source, column, target, &mut pending);
        self.insert_edge(target, column ^ 1, source, &mut pending);
        self.reconcile(pending)
    }

    fn reconcile(&mut self, mut pending: Vec<(usize, usize)>) -> Result<(), FpGroupError> {
        while let Some((left, right)) = pending.pop() {
            let (left, right) = (self.root(left), self.root(right));
            if left == right {
                continue;
            }
            self.spend(self.columns.max(1))?;
            // Keeping the earlier name leaves the subgroup at provisional coset zero.
            let (keep, lose) = (left.min(right), left.max(right));
            self.parent[lose] = keep;
            // Targets resolve through the parent links; transferring the outgoing
            // edges also preserves their inverse assertions in the quotient table.
            for (column, target) in std::mem::take(&mut self.rows[lose]).into_iter().enumerate() {
                if let Some(target) = target {
                    self.insert_edge(keep, column, target, &mut pending);
                }
            }
        }
        Ok(())
    }

    fn insert_edge(
        &mut self,
        source: usize,
        column: usize,
        target: usize,
        pending: &mut Vec<(usize, usize)>,
    ) {
        let cell = &mut self.rows[source][column];
        match *cell {
            Some(existing) if existing != target => pending.push((existing, target)),
            Some(_) => {}
            None => *cell = Some(target),
        }
    }

    fn finish(mut self) -> CosetTable {
        let live = (0..self.rows.len())
            .filter(|&row| self.parent[row] == row)
            .collect::<Vec<_>>();
        let mut indices = vec![0; self.rows.len()];
        for (index, &row) in live.iter().enumerate() {
            indices[row] = index;
        }
        let rows = live
            .into_iter()
            .map(|row| {
                std::mem::take(&mut self.rows[row])
                    .into_iter()
                    .map(|target| {
                        indices[self.root(target.expect("every surviving row is complete"))]
                    })
                    .collect()
            })
            .collect();
        CosetTable { rows }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_coincidence_propagates_through_forward_and_inverse_edges() {
        let limits = CosetEnumerationLimits::default();
        let mut table = Enumeration {
            columns: 4,
            rows: Vec::new(),
            parent: Vec::new(),
            limits,
            remaining_steps: limits.max_steps,
        };
        for _ in 0..6 {
            table.allocate_coset().unwrap();
        }
        for (start, letter, end) in [(0, 0, 2), (1, 0, 3), (2, 2, 4), (3, 2, 5)] {
            table.link(start, letter, end).unwrap();
        }
        table.reconcile(vec![(0, 1)]).unwrap();
        assert_eq!(table.follow(1, 0), Some(2));
        assert_eq!(table.follow(3, 1), Some(0));
        assert_eq!(table.follow(3, 2), Some(4));
        assert_eq!(table.follow(5, 3), Some(2));
    }
}
