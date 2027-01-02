//! Cancellable Todd–Coxeter enumeration of cosets of the trivial subgroup.

use std::collections::{BTreeMap, btree_map::Entry};

use symrs_core::{BudgetExceeded, WorkGuard};

use super::{GroupLetter, GroupPresentation};
use crate::TopologyError;

/// Bounds the total allocated cosets and work of a group order computation.
#[derive(Clone, Copy, Debug)]
pub struct GroupOrderLimits {
    max_cosets: usize,
    max_steps: usize,
}

impl Default for GroupOrderLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl GroupOrderLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_cosets: usize::MAX,
            max_steps: usize::MAX,
        }
    }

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
    /// For an infinite group, unbounded enumeration may never terminate.
    ///
    /// # Errors
    /// Returns an error if interrupted or if the work counter overflows.
    pub fn order(&self, limits: GroupOrderLimits) -> crate::Result<Option<usize>> {
        let mut table = CosetTable {
            rows: Vec::new(),
            live_cosets: 0,
            max_cosets: limits.max_cosets,
            work: WorkGuard::with_limit(
                (limits.max_steps != usize::MAX).then_some(limits.max_steps),
            ),
        };
        match table.enumerate(self.generator_count(), self.relators()) {
            Ok(order) => Ok(Some(order)),
            Err(BudgetExceeded::Exhausted { .. }) => Ok(None),
            Err(BudgetExceeded::Cancelled(error)) => Err(error.into()),
            Err(BudgetExceeded::Overflow) => Err(TopologyError::SizeOverflow),
        }
    }
}

struct CosetTable {
    rows: Vec<Coset>,
    live_cosets: usize,
    max_cosets: usize,
    work: WorkGuard,
}

impl CosetTable {
    fn enumerate(
        &mut self,
        generator_count: usize,
        relators: &[Vec<GroupLetter>],
    ) -> Result<usize, BudgetExceeded> {
        symrs_core::check_cancelled()?;
        self.add_coset()?;
        let mut row = 0;
        while row < self.rows.len() {
            if self.root(row) == row {
                self.complete_row(row, generator_count, relators)?;
            }
            row += 1;
        }
        Ok(self.live_cosets)
    }

    fn complete_row(
        &mut self,
        row: usize,
        generator_count: usize,
        relators: &[Vec<GroupLetter>],
    ) -> Result<(), BudgetExceeded> {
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
        Ok(())
    }

    fn follow(&mut self, from: usize, letter: GroupLetter) -> Result<usize, BudgetExceeded> {
        self.work.tick()?;
        let from = self.root(from);
        if let Some(&to) = self.rows[from].edges.get(&letter) {
            return Ok(self.root(to));
        }
        let to = self.add_coset()?;
        self.rows[from].edges.insert(letter, to);
        self.rows[to].edges.insert(letter.inverted(), from);
        Ok(to)
    }

    fn link(&mut self, from: usize, letter: GroupLetter, to: usize) -> Result<(), BudgetExceeded> {
        self.work.tick()?;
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
        Ok(())
    }

    fn merge(&mut self, left: usize, right: usize) -> Result<(), BudgetExceeded> {
        if self.root(left) == self.root(right) {
            return Ok(());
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
            self.work.charge(1 + self.rows[b].edges.len())?;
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
        Ok(())
    }

    fn root(&self, mut row: usize) -> usize {
        while self.rows[row].parent != row {
            row = self.rows[row].parent;
        }
        row
    }

    fn add_coset(&mut self) -> Result<usize, BudgetExceeded> {
        let row = self.rows.len();
        if row == self.max_cosets {
            return Err(BudgetExceeded::Exhausted {
                limit: self.max_cosets,
            });
        }
        self.rows.push(Coset {
            parent: row,
            size: 1,
            edges: BTreeMap::new(),
        });
        self.live_cosets += 1;
        Ok(row)
    }
}

struct Coset {
    parent: usize,
    size: usize,
    edges: BTreeMap<GroupLetter, usize>,
}
