//! Sector schedules, traced Laporta learning and exact row-space certificates.

use std::collections::BTreeMap;
use std::ops::Range;

use symrs_algebra::{RationalFunction, SparseMatrixZp64, Zp64};
use symrs_core::Cancelled;

use super::ReductionError;

/// A row with strictly increasing columns and no stored zeros.
pub(super) type SparseRow<T> = Vec<(usize, T)>;

/// Optional ceiling for the sparse working rows of each forward-elimination sector.
///
/// Charged bytes are allocated `(column, coefficient)` and forward-provenance
/// slots, including unused capacity, fill and incoming constraints. The limit
/// is per sector, per solve; it is not an RSS bound. It excludes indexing,
/// coefficient internals, immutable inputs, other sectors, and back substitution.
#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
pub struct EliminationLimits {
    /// Per-sector sparse storage in bytes, or `None` for no ceiling.
    pub max_sector_bytes: Option<usize>,
}

impl EliminationLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_sector_bytes: None,
        }
    }

    /// Refuse a sector before growing its working buffers past `bytes`.
    #[must_use]
    pub const fn with_max_sector_bytes(mut self, bytes: usize) -> Self {
        self.max_sector_bytes = Some(bytes);
        self
    }
}

/// A failed allocation or an explicit sector budget, never a singular sample.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum EliminationError {
    #[error("IBP elimination allocation exceeds available capacity")]
    Allocation,
    #[error("IBP sector {sector:#x} exceeds its {limit}-byte working row budget")]
    SectorLimit { sector: u64, limit: usize },
}

/// Consecutive Laporta column ranges belonging to the same sector.
pub(super) struct SectorBlocks {
    ranges: Vec<(u64, Range<usize>)>,
    limits: EliminationLimits,
}

impl SectorBlocks {
    pub(super) fn new(sectors: impl IntoIterator<Item = u64>) -> Self {
        let mut ranges = Vec::<(u64, Range<usize>)>::new();
        for (column, sector) in sectors.into_iter().enumerate() {
            if let Some((previous, range)) = ranges.last_mut()
                && *previous == sector
            {
                range.end += 1;
            } else {
                ranges.push((sector, column..column + 1));
            }
        }
        Self {
            ranges,
            limits: EliminationLimits::unbounded(),
        }
    }

    pub(super) fn with_limits(mut self, limits: EliminationLimits) -> Self {
        self.limits = limits;
        self
    }

    pub(super) fn bounded(&self) -> bool {
        self.limits.max_sector_bytes.is_some()
    }

    pub(super) fn width(&self) -> usize {
        self.ranges.last().map_or(0, |(_, block)| block.end)
    }

    fn block(&self, column: usize) -> usize {
        self.ranges
            .partition_point(|(_, range)| range.end <= column)
    }

    // Each sector contributes one sparse row per original head. The algebra
    // kernel solves this triangular prefix bottom-up, then eliminates every
    // collision (including constraints spilled into lower sectors) in the Schur block.
    pub(super) fn schedule<T>(&self, rows: &[SparseRow<T>], sources: &[usize]) -> RowSchedule {
        let mut heads = vec![None::<usize>; self.width()];
        let mut spills = Vec::new();
        for &source in sources {
            let Some(&(head, _)) = rows[source].first() else {
                continue;
            };
            let slot = &mut heads[head];
            if let Some(previous) = *slot {
                if rows[previous].len() <= rows[source].len() {
                    spills.push(source);
                    continue;
                }
                spills.push(previous);
            }
            *slot = Some(source);
        }
        let mut order = Vec::with_capacity(sources.len());
        for (_, block) in &self.ranges {
            order.extend(heads[block.clone()].iter().flatten().copied());
        }
        let triangular = order.len();
        order.extend(spills);
        RowSchedule {
            order,
            triangular,
            width: self.width(),
        }
    }
}

pub(super) struct RowSchedule {
    pub(super) order: Vec<usize>,
    triangular: usize,
    width: usize,
}

impl RowSchedule {
    pub(super) fn reduce(
        &self,
        field: Zp64,
        rows: Vec<SparseRow<u64>>,
        parallel: bool,
    ) -> Result<Option<SparseMatrixZp64>, Cancelled> {
        // A specialization may erase a head. Only promise the kernel the
        // still strictly increasing prefix; all other rows remain constraints.
        let mut previous = None;
        let mut pivots = 0;
        for row in &rows[..self.triangular] {
            let Some(&(head, _)) = row.first() else { break };
            if previous.is_some_and(|last| head <= last) {
                break;
            }
            previous = Some(head);
            pivots += 1;
        }
        let count = rows.len();
        let entries = rows
            .into_iter()
            .enumerate()
            .flat_map(|(i, row)| row.into_iter().map(move |(j, value)| (i, j, value)));
        let Some(matrix) = SparseMatrixZp64::try_from_triplets(field, count, self.width, entries)?
        else {
            return Ok(None);
        };
        matrix.try_structured_rref(pivots, parallel)
    }
}

/// Sparse forward factors in Laporta pivot order, with optional row provenance.
pub(super) struct BlockEchelon<F: EliminationField> {
    field: F,
    pivots: Vec<WorkRow<F::Element>>,
    by_column: Vec<Option<usize>>,
}

impl<F: EliminationField> BlockEchelon<F> {
    pub(super) fn factor(
        blocks: &SectorBlocks,
        rows: impl IntoIterator<Item = SparseRow<F::Element>>,
        field: F,
        trace: bool,
    ) -> Result<Self, F::Error> {
        symrs_core::check_cancelled()?;
        let width = blocks.width();
        let mut queues: Vec<_> = blocks
            .ranges
            .iter()
            .map(|&(sector, _)| SectorQueue::new(sector, blocks.limits))
            .collect();
        for (source, entries) in rows.into_iter().enumerate() {
            symrs_core::check_cancelled()?;
            if let Some(&(head, _)) = entries.first() {
                queues[blocks.block(head)].enqueue(WorkRow {
                    entries,
                    source,
                    forward: Vec::new(),
                })?;
            }
        }
        let mut result = Self {
            field,
            pivots: Vec::new(),
            by_column: vec![None; width],
        };
        let mut scatter = Scatter::new(width);
        for (block, (_, columns)) in blocks.ranges.iter().enumerate() {
            symrs_core::check_cancelled()?;
            if queues[block].pending.is_empty() {
                continue;
            }
            // Allocate column buckets only for the current sector. A spilled
            // constraint carries its original source and forward dependencies.
            let mut buckets = scatter.activate(&mut queues[block], columns)?;
            for leading in columns.clone() {
                symrs_core::check_cancelled()?;
                let mut collisions = std::mem::take(&mut buckets[leading - columns.start]);
                let Some((index, _)) = collisions
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, row)| (row.entries.len(), row.source))
                else {
                    continue;
                };
                let pivot = collisions.swap_remove(index);
                if !collisions.is_empty() {
                    let divide = result.field.divider(&pivot.entries[0].1);
                    for mut row in collisions {
                        symrs_core::check_cancelled()?;
                        let Some(next) = scatter.reduce_collision(
                            &result.field,
                            &mut row,
                            &pivot.entries[1..],
                            &divide,
                            trace.then_some(leading),
                            columns.end,
                        )?
                        else {
                            continue;
                        };
                        if next < columns.end {
                            row.store(&mut buckets[next - columns.start])?;
                        } else {
                            queues[blocks.block(next)].enqueue(row)?;
                        }
                    }
                }
                result.by_column[leading] = Some(result.pivots.len());
                pivot.store(&mut result.pivots)?;
            }
        }
        Ok(result)
    }

    pub(super) fn pivot_columns(&self) -> impl Iterator<Item = usize> + '_ {
        self.pivots.iter().map(|pivot| pivot.entries[0].0)
    }

    pub(super) fn expansions(
        &self,
        targets: &[usize],
    ) -> Result<Vec<SparseRow<F::Element>>, F::Error> {
        let mut needed = self.target_dependencies(targets);
        let mut expressions: Vec<SparseRow<F::Element>> = vec![Vec::new(); self.pivots.len()];
        let mut scatter = Scatter::new(self.by_column.len());
        for (index, pivot) in self.pivots.iter().enumerate().rev() {
            symrs_core::check_cancelled()?;
            if needed[index] == 0 || pivot.entries.len() == 1 {
                continue;
            }
            let divide = self.field.divider(&pivot.entries[0].1);
            let mut expansion = Vec::with_capacity(pivot.entries.len() - 1);
            for (column, coefficient) in &pivot.entries[1..] {
                let factor = divide(coefficient)?;
                if let Some(next) = self.by_column[*column] {
                    for (master, value) in &expressions[next] {
                        let product = self.field.mul(&factor, value)?;
                        scatter.subtract(&self.field, &mut expansion, *master, &product)?;
                    }
                } else {
                    scatter.subtract(&self.field, &mut expansion, *column, &factor)?;
                }
            }
            expansion.sort_unstable_by_key(|&(column, _)| column);
            expressions[index] = expansion;
        }
        Ok(targets
            .iter()
            .map(|&column| {
                let Some(index) = self.pivot_index(column) else {
                    return vec![(column, self.field.one())];
                };
                needed[index] -= 1;
                if needed[index] == 0 {
                    std::mem::take(&mut expressions[index])
                } else {
                    expressions[index].clone()
                }
            })
            .collect())
    }

    pub(super) fn witness(&self, targets: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let mut needed = self.target_dependencies(targets);
        let mut sources = Vec::new();
        let mut columns = Vec::new();
        for (index, pivot) in self.pivots.iter().enumerate().rev() {
            if needed[index] != 0 {
                sources.push(pivot.source);
                columns.push(pivot.entries[0].0);
                // Forward elimination only uses pivots earlier than this row.
                for &column in &pivot.forward {
                    needed[self.by_column[column].expect("forward pivot")] = 1;
                }
            }
        }
        sources.sort_unstable();
        columns.reverse();
        (sources, columns)
    }

    pub(super) fn contains(&self, row: BTreeMap<usize, F::Element>) -> Result<bool, F::Error> {
        let Some((&last, _)) = row.last_key_value() else {
            return Ok(true);
        };
        if last >= self.by_column.len() {
            return Ok(false);
        }
        let mut work = row.into_iter().collect::<Vec<_>>();
        let mut scatter = Scatter::new(self.by_column.len());
        while let Some(&(leading, _)) = work.first() {
            symrs_core::check_cancelled()?;
            let Some(index) = self.by_column[leading] else {
                return Ok(false);
            };
            let pivot = &self.pivots[index].entries;
            let divide = self.field.divider(&pivot[0].1);
            scatter.eliminate(&self.field, &mut work, &pivot[1..], &divide)?;
        }
        Ok(true)
    }

    fn pivot_index(&self, column: usize) -> Option<usize> {
        self.by_column.get(column).copied().flatten()
    }

    // Count duplicate targets so back-substitution can move the final copy out.
    // A non-target dependency needs only a single mark in pivot order.
    fn target_dependencies(&self, targets: &[usize]) -> Vec<usize> {
        let mut needed = vec![0; self.pivots.len()];
        for &column in targets {
            if let Some(index) = self.pivot_index(column) {
                needed[index] += 1;
            }
        }
        for (index, pivot) in self.pivots.iter().enumerate() {
            if needed[index] != 0 {
                for &(column, _) in &pivot.entries[1..] {
                    if let Some(next) = self.by_column[column] {
                        needed[next] = needed[next].max(1);
                    }
                }
            }
        }
        needed
    }
}

// Only the leading entry must stay first during elimination; the tail is a
// compact sparse set. This lets cancellations swap-remove owned exact values.
struct WorkRow<T> {
    entries: Vec<(usize, T)>,
    source: usize,
    forward: Vec<usize>,
}

struct SectorQueue<T> {
    memory: SectorMemory,
    pending: Vec<WorkRow<T>>,
}

impl<T> SectorQueue<T> {
    fn new(sector: u64, limits: EliminationLimits) -> Self {
        Self {
            memory: SectorMemory {
                sector,
                limit: limits.max_sector_bytes,
                used: 0,
            },
            pending: Vec::new(),
        }
    }

    fn enqueue(&mut self, row: WorkRow<T>) -> Result<(), EliminationError> {
        if self.memory.limit.is_some() {
            self.memory.charge(row.storage())?;
        }
        row.store(&mut self.pending)
    }
}

impl<T> WorkRow<T> {
    fn store(self, rows: &mut Vec<Self>) -> Result<(), EliminationError> {
        rows.try_reserve(1)
            .map_err(|_| EliminationError::Allocation)?;
        rows.push(self);
        Ok(())
    }

    fn storage(&self) -> usize {
        // Each non-ZST Vec allocation is at most isize::MAX bytes.
        self.entries.capacity() * size_of::<(usize, T)>()
            + self.forward.capacity() * size_of::<usize>()
    }
}

#[derive(Default)]
struct SectorMemory {
    sector: u64,
    limit: Option<usize>,
    used: usize,
}

impl SectorMemory {
    fn charge(&mut self, bytes: usize) -> Result<(), EliminationError> {
        if let Some(limit) = self.limit {
            if bytes > limit - self.used {
                return Err(EliminationError::SectorLimit {
                    sector: self.sector,
                    limit,
                });
            }
            self.used += bytes;
        }
        Ok(())
    }

    fn release<T>(&mut self, row: &WorkRow<T>) {
        if self.limit.is_some() {
            self.used -= row.storage();
        }
    }

    fn push<T>(&mut self, buffer: &mut Vec<T>, entry: T) -> Result<(), EliminationError> {
        if buffer.len() == buffer.capacity() {
            if self.limit.is_some() {
                self.charge(size_of::<T>())?;
                buffer
                    .try_reserve_exact(1)
                    .map_err(|_| EliminationError::Allocation)?;
            } else {
                buffer
                    .try_reserve(1)
                    .map_err(|_| EliminationError::Allocation)?;
            }
        }
        buffer.push(entry);
        Ok(())
    }
}

/// Dense column-to-slot scatter. The row itself is the list of touched slots:
/// checking the key at a slot makes stale indices harmless without a reset.
struct Scatter {
    slots: Vec<usize>,
    memory: SectorMemory,
}

impl Scatter {
    fn new(width: usize) -> Self {
        Self {
            slots: vec![0; width],
            memory: SectorMemory::default(),
        }
    }

    fn activate<T>(
        &mut self,
        queue: &mut SectorQueue<T>,
        columns: &Range<usize>,
    ) -> Result<Vec<Vec<WorkRow<T>>>, EliminationError> {
        self.memory = std::mem::take(&mut queue.memory);
        let mut buckets: Vec<Vec<_>> = columns.clone().map(|_| Vec::new()).collect();
        for row in std::mem::take(&mut queue.pending) {
            let leading = row.entries[0].0;
            row.store(&mut buckets[leading - columns.start])?;
        }
        Ok(buckets)
    }

    fn reduce_collision<F: EliminationField>(
        &mut self,
        field: &F,
        row: &mut WorkRow<F::Element>,
        tail: &[(usize, F::Element)],
        divide: &impl Fn(&F::Element) -> Result<F::Element, F::Error>,
        dependency: Option<usize>,
        end: usize,
    ) -> Result<Option<usize>, F::Error> {
        self.eliminate(field, &mut row.entries, tail, divide)?;
        let next = row.entries.first().map(|&(column, _)| column);
        if let Some(leading) = dependency
            && next.is_some()
        {
            self.memory.push(&mut row.forward, leading)?;
        }
        if next.is_none_or(|column| column >= end) {
            self.memory.release(row);
        }
        Ok(next)
    }

    fn eliminate<F: EliminationField>(
        &mut self,
        field: &F,
        row: &mut Vec<(usize, F::Element)>,
        tail: &[(usize, F::Element)],
        divide: &impl Fn(&F::Element) -> Result<F::Element, F::Error>,
    ) -> Result<(), F::Error> {
        let (_, leading) = row.swap_remove(0);
        if !tail.is_empty() {
            let factor = divide(&leading)?;
            for (slot, &(column, _)) in row.iter().enumerate() {
                self.slots[column] = slot;
            }
            field.scaled_tail(tail, &factor, |column, product| {
                self.subtract(field, row, column, product)
            })?;
        }
        if let Some((next, _)) = row
            .iter()
            .enumerate()
            .min_by_key(|(_, (column, _))| *column)
        {
            row.swap(0, next);
        }
        Ok(())
    }

    fn subtract<F: EliminationField>(
        &mut self,
        field: &F,
        row: &mut Vec<(usize, F::Element)>,
        column: usize,
        value: &F::Element,
    ) -> Result<(), F::Error> {
        let slot = self.slots[column];
        if let Some((key, entry)) = row.get_mut(slot)
            && *key == column
        {
            *entry = field.sub(entry, value)?;
            if field.is_zero(entry) {
                row.swap_remove(slot);
                if let Some(&(moved, _)) = row.get(slot) {
                    self.slots[moved] = slot;
                }
            }
        } else {
            self.slots[column] = row.len();
            self.memory.push(row, (column, field.neg(value)))?;
        }
        Ok(())
    }
}

pub(super) struct Exact;

pub(super) trait EliminationField {
    type Element: Clone;
    type Error: From<Cancelled> + From<EliminationError>;

    fn one(&self) -> Self::Element;
    fn is_zero(&self, value: &Self::Element) -> bool;
    fn neg(&self, value: &Self::Element) -> Self::Element;
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Result<Self::Element, Self::Error>;
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Result<Self::Element, Self::Error>;
    fn divider(
        &self,
        pivot: &Self::Element,
    ) -> impl Fn(&Self::Element) -> Result<Self::Element, Self::Error>;

    fn scaled_tail(
        &self,
        tail: &[(usize, Self::Element)],
        factor: &Self::Element,
        mut visit: impl FnMut(usize, &Self::Element) -> Result<(), Self::Error>,
    ) -> Result<(), Self::Error> {
        for (column, value) in tail {
            visit(*column, &self.mul(factor, value)?)?;
        }
        Ok(())
    }
}

impl EliminationField for Exact {
    type Element = RationalFunction;
    type Error = ReductionError;

    fn one(&self) -> Self::Element {
        RationalFunction::one()
    }
    fn is_zero(&self, value: &Self::Element) -> bool {
        value.is_zero()
    }
    fn neg(&self, value: &Self::Element) -> Self::Element {
        value.neg()
    }
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Result<Self::Element, Self::Error> {
        Ok(if a.is_one() {
            b.clone()
        } else if b.is_one() {
            a.clone()
        } else if let Some(left) = a.as_rational()
            && let Some(right) = b.as_rational()
        {
            RationalFunction::from_rational(left * right)
        } else {
            a.mul(b)?
        })
    }
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Result<Self::Element, Self::Error> {
        Ok(if a == b {
            RationalFunction::zero()
        } else if let Some(left) = a.as_rational()
            && let Some(right) = b.as_rational()
        {
            RationalFunction::from_rational(left - right)
        } else {
            a.sub(b)?
        })
    }
    fn divider(
        &self,
        pivot: &Self::Element,
    ) -> impl Fn(&Self::Element) -> Result<Self::Element, Self::Error> {
        move |value| {
            Ok(if pivot.is_one() {
                value.clone()
            } else if value == pivot {
                RationalFunction::one()
            } else if let Some(left) = value.as_rational()
                && let Some(right) = pivot.as_rational()
            {
                RationalFunction::from_rational(left / right)
            } else {
                value.div(pivot)?
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_algebra::SparseMatrixZp64;

    #[test]
    fn sector_budget_follows_live_fill_spills_and_provenance() {
        use crate::ibp::modular::SampleError;
        let field = Zp64::new(101).unwrap();
        let slot = size_of::<(usize, u64)>();
        let work = |sectors: &[u64], bytes, rows, trace| {
            let limits = EliminationLimits::unbounded().with_max_sector_bytes(bytes);
            let blocks = SectorBlocks::new(sectors.iter().copied()).with_limits(limits);
            BlockEchelon::factor(&blocks, rows, field, trace)
        };
        let error = |result: Result<BlockEchelon<Zp64>, SampleError>, sector, limit| {
            assert_eq!(
                result.err(),
                Some(SampleError::Elimination(EliminationError::SectorLimit {
                    sector,
                    limit
                }))
            );
        };
        // Six input entries fit; eliminating the
        // shared head creates a seventh entry before the survivor spills.
        let fill = vec![vec![(0, 1), (1, 1), (2, 1)], vec![(0, 1), (3, 1), (4, 1)]];
        let sectors = [7, 7, 7, 3, 3];
        error(work(&sectors, 6 * slot, fill.clone(), false), 7, 6 * slot);
        error(work(&sectors, 7 * slot, fill.clone(), true), 7, 7 * slot);
        let peak = 7 * slot + size_of::<usize>();
        let factors = work(&sectors, peak, fill, true).unwrap();
        assert_eq!(factors.witness(&[1]).0, [0, 1]);
        let spill = vec![
            vec![(0, 1), (1, 1)],
            vec![(0, 1), (2, 1)],
            vec![(1, 1), (2, 1), (3, 1)],
        ];
        error(
            work(&[7, 3, 3, 3], 4 * slot, spill.clone(), false),
            3,
            4 * slot,
        );
        assert_eq!(
            work(&[7, 3, 3, 3], 5 * slot, spill, false)
                .unwrap()
                .pivot_columns()
                .count(),
            3
        );
        // The limit applies independently at each level, not to the matrix.
        for width in [64, 512, 4096] {
            let levels = (0..width as u64).rev().collect::<Vec<_>>();
            let chain = (0..width - 1)
                .map(|i| vec![(i, 1), (i + 1, 1)])
                .collect::<Vec<_>>();
            let solved = work(&levels, 2 * slot, chain, true).unwrap();
            assert_eq!(solved.expansions(&[0]).unwrap(), [vec![(width - 1, 100)]]);
        }
    }

    #[test]
    fn forward_elimination_propagates_pivot_and_scatter_overflow() {
        let blocks = SectorBlocks::new([1, 1]);
        let power = RationalFunction::variable(symrs_algebra::Symbol::new("x"))
            .pow(1 << 31)
            .unwrap();
        let inverse = power.reciprocal().unwrap();
        let one = RationalFunction::one();
        // The first pair overflows on division, the second on subtraction of the tails.
        for (pivot, other) in [(inverse.clone(), power.clone()), (one.clone(), one)] {
            let rows = [
                vec![(0, pivot), (1, power.clone())],
                vec![(0, other), (1, inverse.clone())],
            ];
            assert!(matches!(
                BlockEchelon::factor(&blocks, rows, Exact, false),
                Err(ReductionError::Rational(
                    symrs_algebra::RationalFunctionError::Polynomial(
                        symrs_algebra::PolynomialError::ExponentOverflow
                    )
                ))
            ));
        }
    }

    #[test]
    fn a_rank_deficient_block_spills_a_constraint_into_later_sectors() {
        let blocks = SectorBlocks::new([3, 2, 1, 0]);
        let rows = vec![
            vec![(0, 1), (1, 1)],
            vec![(0, 1), (2, 1)],
            vec![(2, 1), (3, 1)],
        ];
        let field = Zp64::new(101).unwrap();
        let factor = BlockEchelon::factor(&blocks, rows, field, true).unwrap();
        assert_eq!(factor.pivot_columns().collect::<Vec<_>>(), vec![0, 1, 2]);
        assert_eq!(
            factor.expansions(&[0, 1, 2, 3]).unwrap(),
            vec![vec![(3, 1)], vec![(3, 100)], vec![(3, 100)], vec![(3, 1)]]
        );
        assert_eq!(factor.witness(&[2]).0, vec![2]);
        assert_eq!(factor.witness(&[1]).0, vec![0, 1, 2]);
    }

    #[test]
    fn spilled_pivots_retain_the_minimal_source_tie_break_and_forward_trace() {
        use crate::ibp::family::integer;

        let blocks = SectorBlocks::new([3, 3, 2, 2, 1, 1, 0, 0]);
        let rows = vec![
            vec![],
            vec![(0, 2), (1, 4)],
            vec![(0, 4), (1, 8), (2, 6), (4, 18)],
            vec![(2, 9), (3, 3), (4, 27), (5, 6)],
            vec![(0, 1), (1, 2)],
            vec![(6, 1), (7, 1)],
        ];
        let exact_rows = rows.iter().map(|row| {
            row.iter()
                .map(|&(column, value)| (column, integer(value as i64)))
                .collect()
        });
        let exact = BlockEchelon::factor(&blocks, exact_rows, Exact, true).unwrap();
        let field = Zp64::new(101).unwrap();
        let modular = BlockEchelon::factor(&blocks, rows, field, true).unwrap();
        let targets = [3, 0, 2, 1, 3];
        assert!(exact.pivot_columns().eq([0, 2, 3, 6]));
        assert!(modular.pivot_columns().eq(exact.pivot_columns()));
        assert_eq!(exact.witness(&[3]).0, vec![1, 2, 3]);
        assert_eq!(modular.witness(&[3]).0, exact.witness(&[3]).0);
        assert!(exact.witness(&[1]).0.is_empty());
        let expected = [(5, -2), (1, -2), (4, -3), (1, 1), (5, -2)];
        for ((column, value), (symbolic, residue)) in expected.into_iter().zip(
            exact
                .expansions(&targets)
                .unwrap()
                .into_iter()
                .zip(modular.expansions(&targets).unwrap()),
        ) {
            assert_eq!(symbolic, vec![(column, integer(value))]);
            assert_eq!(residue, vec![(column, value.rem_euclid(101) as u64)]);
        }
        assert!(
            exact
                .contains(BTreeMap::from([(3, integer(1)), (5, integer(2))]))
                .unwrap()
        );
        assert!(
            !exact
                .contains(BTreeMap::from([(3, integer(1)), (5, integer(3))]))
                .unwrap()
        );
    }

    #[test]
    fn symbolic_back_substitution_drops_and_reintroduces_a_master() {
        use crate::ibp::family::integer;
        use symrs_algebra::Symbol;

        let d = RationalFunction::variable(Symbol::new("d"));
        let blocks = SectorBlocks::new([2, 2, 2, 1, 1]);
        let rows = vec![
            vec![
                (0, d.clone()),
                (1, d.clone()),
                (2, d.clone()),
                (3, d.clone()),
            ],
            vec![(1, integer(1)), (3, d.clone()), (4, integer(1))],
            vec![(2, integer(1)), (3, d.neg())],
        ];
        let factors = BlockEchelon::factor(&blocks, rows, Exact, true).unwrap();
        let expansion = vec![(3, integer(-1)), (4, integer(1))];
        assert_eq!(factors.expansions(&[0]).unwrap(), vec![expansion]);
        assert_eq!(factors.witness(&[0]).0, vec![0, 1, 2]);
        assert!(
            factors
                .contains(BTreeMap::from([
                    (0, integer(1)),
                    (3, integer(1)),
                    (4, integer(-1)),
                ]))
                .unwrap()
        );
    }

    #[test]
    fn sector_factors_match_monolithic_rref_after_fill_and_cancellation() {
        let field = Zp64::new(101).unwrap();
        let width = 17;
        let targets = (0..width).collect::<Vec<_>>();
        let blocks = SectorBlocks::new((0..width).rev().map(|column| (column / 3) as u64));
        let mut state = 17_u64;
        for count in 0..=width + 3 {
            let rows = (0..count)
                .map(|_| {
                    (0..width)
                        .filter_map(|column| {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1);
                            let bits = state >> 32;
                            bits.is_multiple_of(5)
                                .then_some((column, 1 + (bits / 5) % 100))
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let dense = SparseMatrixZp64::from_triplets(
                field,
                count,
                width,
                rows.iter().enumerate().flat_map(|(row, entries)| {
                    entries
                        .iter()
                        .map(move |&(column, value)| (row, column, value))
                }),
            )
            .unwrap()
            .try_rref()
            .unwrap();
            let sources = (0..count).collect::<Vec<_>>();
            let schedule = blocks.schedule(&rows, &sources);
            let ordered = schedule.order.iter().map(|&i| rows[i].clone()).collect();
            let structured = schedule.reduce(field, ordered, true).unwrap().unwrap();
            for i in 0..count {
                assert_eq!(structured.row(i).unwrap_or_default(), dense.row(i).unwrap());
            }
            let expected = (0..count)
                .filter_map(|row| {
                    let leading = (0..width).find(|&column| dense.get(row, column) != Some(0))?;
                    Some((
                        leading,
                        (leading + 1..width)
                            .filter_map(|column| {
                                let value = dense.get(row, column).unwrap();
                                (value != 0).then(|| (column, field.neg(value)))
                            })
                            .collect::<Vec<_>>(),
                    ))
                })
                .collect::<BTreeMap<_, _>>();
            let factors = BlockEchelon::factor(&blocks, rows.clone(), field, true).unwrap();
            assert!(factors.pivot_columns().eq(expected.keys().copied()));
            for (target, expansion) in factors.expansions(&targets).unwrap().iter().enumerate() {
                let expected = expected
                    .get(&target)
                    .cloned()
                    .unwrap_or_else(|| vec![(target, 1)]);
                assert_eq!(*expansion, expected);
                let witness_rows = factors
                    .witness(&[target])
                    .0
                    .into_iter()
                    .map(|source| rows[source].clone());
                let witness = BlockEchelon::factor(&blocks, witness_rows, field, false).unwrap();
                assert_eq!(witness.expansions(&[target]).unwrap(), vec![expected]);
            }
        }
    }
}
