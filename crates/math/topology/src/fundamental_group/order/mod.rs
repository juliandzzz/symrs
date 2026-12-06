//! Bounded Todd–Coxeter enumeration of cosets of the trivial subgroup.

use std::collections::{BTreeMap, btree_map::Entry};

use super::{GroupLetter, GroupPresentation};

/// Bounds the total allocated cosets and work of a group order computation.
#[derive(Clone, Copy, Debug)]
pub struct GroupOrderLimits {
    max_cosets: usize,
    max_steps: usize,
}

impl Default for GroupOrderLimits {
    fn default() -> Self {
        Self {
            max_cosets: Self::DEFAULT_MAX_COSETS,
            max_steps: Self::DEFAULT_MAX_STEPS,
        }
    }
}

impl GroupOrderLimits {
    pub const DEFAULT_MAX_COSETS: usize = 4096;
    pub const DEFAULT_MAX_STEPS: usize = 1_000_000;

    #[must_use]
    pub const fn with_max_cosets(mut self, count: usize) -> Self {
        self.max_cosets = count;
        self
    }

    #[must_use]
    pub const fn with_max_steps(mut self, count: usize) -> Self {
        self.max_steps = count;
        self
    }
}

impl GroupPresentation {
    /// Returns the exact order when enumeration closes within the limits.
    /// `None` means the computation exhausted its budget, not that the group is infinite.
    #[must_use]
    pub fn order(&self, limits: GroupOrderLimits) -> Option<usize> {
        let mut table = CosetTable {
            rows: Vec::new(),
            live_cosets: 0,
            limits,
        };
        table.add_coset()?;
        let mut row = 0;
        while row < table.rows.len() {
            if table.root(row) == row {
                table.complete_row(row, self.generator_count(), self.relators())?;
            }
            row += 1;
        }
        Some(table.live_cosets)
    }
}

struct CosetTable {
    rows: Vec<Coset>,
    live_cosets: usize,
    limits: GroupOrderLimits,
}

impl CosetTable {
    fn complete_row(
        &mut self,
        row: usize,
        generator_count: usize,
        relators: &[Vec<GroupLetter>],
    ) -> Option<()> {
        for relator in relators {
            let (&last, prefix) = relator.split_last().expect("normalized nonempty relator");
            let mut end = row;
            for &letter in prefix {
                end = self.follow(end, letter)?;
            }
            self.link(end, last, row)?;
        }
        for generator in 0..generator_count {
            for inverse in [false, true] {
                self.follow(row, GroupLetter { generator, inverse })?;
            }
        }
        Some(())
    }

    fn follow(&mut self, from: usize, letter: GroupLetter) -> Option<usize> {
        self.spend(1)?;
        let from = self.root(from);
        if let Some(&to) = self.rows[from].edges.get(&letter) {
            return Some(self.root(to));
        }
        let to = self.add_coset()?;
        self.rows[from].edges.insert(letter, to);
        self.rows[to].edges.insert(letter.inverted(), from);
        Some(to)
    }

    fn link(&mut self, from: usize, letter: GroupLetter, to: usize) -> Option<()> {
        self.spend(1)?;
        let inverse = letter.inverted();
        let expected_from = self.rows[self.root(to)].edges.get(&inverse).copied();
        if let Some(&expected_to) = self.rows[self.root(from)].edges.get(&letter) {
            self.merge(to, expected_to)?;
        }
        if let Some(expected_from) = expected_from {
            self.merge(from, expected_from)?;
        }
        let (from, to) = (self.root(from), self.root(to));
        self.rows[from].edges.insert(letter, to);
        self.rows[to].edges.insert(inverse, from);
        Some(())
    }

    fn merge(&mut self, left: usize, right: usize) -> Option<()> {
        if self.root(left) == self.root(right) {
            return Some(());
        }
        let mut pending = vec![(left, right)];
        while let Some((a, b)) = pending.pop() {
            let (mut a, mut b) = (self.root(a), self.root(b));
            if a == b {
                continue;
            }
            if self.rows[a].size < self.rows[b].size {
                std::mem::swap(&mut a, &mut b);
            }
            self.spend(1 + self.rows[b].edges.len())?;
            self.rows[b].parent = a;
            self.rows[a].size += self.rows[b].size;
            self.live_cosets -= 1;
            for (letter, to) in std::mem::take(&mut self.rows[b].edges) {
                match self.rows[a].edges.entry(letter) {
                    Entry::Vacant(slot) => {
                        slot.insert(to);
                    }
                    Entry::Occupied(slot) => pending.push((*slot.get(), to)),
                }
            }
        }
        Some(())
    }

    fn root(&self, mut row: usize) -> usize {
        while self.rows[row].parent != row {
            row = self.rows[row].parent;
        }
        row
    }

    fn add_coset(&mut self) -> Option<usize> {
        let row = self.rows.len();
        if row == self.limits.max_cosets {
            return None;
        }
        self.rows.push(Coset {
            parent: row,
            size: 1,
            edges: BTreeMap::new(),
        });
        self.live_cosets += 1;
        Some(row)
    }

    fn spend(&mut self, steps: usize) -> Option<()> {
        self.limits.max_steps = self.limits.max_steps.checked_sub(steps)?;
        Some(())
    }
}

struct Coset {
    parent: usize,
    size: usize,
    edges: BTreeMap<GroupLetter, usize>,
}
