//! Small exact linear-algebra helpers shared by the IBP modules.

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use symrs_algebra::{RationalFunction, Zp64};

/// A row with strictly increasing columns and no stored zeros.
pub(super) type SparseRow<T> = Vec<(usize, T)>;

/// Consecutive Laporta column ranges belonging to the same sector.
pub(super) struct SectorBlocks(Vec<usize>);

impl SectorBlocks {
    pub(super) fn new(sectors: impl IntoIterator<Item = u64>) -> Self {
        let mut previous = None;
        let mut block = 0;
        Self(
            sectors
                .into_iter()
                .map(|sector| {
                    if previous.is_some_and(|last| last != sector) {
                        block += 1;
                    }
                    previous = Some(sector);
                    block
                })
                .collect(),
        )
    }
}

/// Sparse forward factors in Laporta pivot order, with optional row provenance.
pub(super) struct BlockEchelon<F: EliminationField> {
    field: F,
    pivots: BTreeMap<usize, WorkRow<F::Element>>,
}

impl<F: EliminationField> BlockEchelon<F> {
    pub(super) fn factor(
        blocks: &SectorBlocks,
        rows: impl IntoIterator<Item = SparseRow<F::Element>>,
        field: F,
        trace: bool,
    ) -> Self {
        let mut pending = BTreeMap::<usize, ActiveBlock<F::Element>>::new();
        for (source, entries) in rows.into_iter().enumerate() {
            if let Some(&(leading, _)) = entries.first() {
                let row = WorkRow {
                    entries,
                    source,
                    forward: Vec::new(),
                };
                pending
                    .entry(blocks.0[leading])
                    .or_default()
                    .entry(leading)
                    .or_default()
                    .push(row);
            }
        }
        let mut pivots = BTreeMap::new();
        while let Some((block, mut active)) = pending.pop_first() {
            while let Some((leading, mut rows)) = active.pop_first() {
                let pivot_index = rows
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, row)| (row.entries.len(), row.source))
                    .expect("an active column has at least one row")
                    .0;
                let pivot = rows.swap_remove(pivot_index);
                for mut row in rows {
                    row.entries = eliminate(&field, &row.entries, &pivot.entries);
                    if let Some(&(next, _)) = row.entries.first() {
                        if trace {
                            row.forward.push(leading);
                        }
                        let next_block = blocks.0[next];
                        let destination = if next_block == block {
                            &mut active
                        } else {
                            pending.entry(next_block).or_default()
                        };
                        destination.entry(next).or_default().push(row);
                    }
                }
                pivots.insert(leading, pivot);
            }
        }
        Self { field, pivots }
    }

    pub(super) fn pivot_columns(&self) -> impl Iterator<Item = usize> + '_ {
        self.pivots.keys().copied()
    }

    pub(super) fn expansions(&self, targets: &[usize]) -> Vec<SparseRow<F::Element>> {
        let mut expressions = BTreeMap::<usize, SparseRow<F::Element>>::new();
        for leading in self.target_dependencies(targets).into_iter().rev() {
            let row = &self.pivots[&leading].entries;
            let mut expansion = BTreeMap::new();
            for (column, coefficient) in &row[1..] {
                let factor = self.field.div(coefficient, &row[0].1);
                if let Some(expression) = expressions.get(column) {
                    for (master, value) in expression {
                        subtract_entry(
                            &self.field,
                            &mut expansion,
                            *master,
                            &self.field.mul(&factor, value),
                        );
                    }
                } else {
                    subtract_entry(&self.field, &mut expansion, *column, &factor);
                }
            }
            expressions.insert(leading, expansion.into_iter().collect());
        }
        targets
            .iter()
            .map(|column| {
                expressions
                    .get(column)
                    .cloned()
                    .unwrap_or_else(|| vec![(*column, self.field.one())])
            })
            .collect()
    }

    pub(super) fn witness_sources(&self, targets: &[usize]) -> Vec<usize> {
        let mut columns = self.target_dependencies(targets);
        let mut sources = Vec::new();
        while let Some(column) = columns.pop_last() {
            let row = &self.pivots[&column];
            sources.push(row.source);
            // Forward elimination only uses pivots earlier than this row.
            columns.extend(row.forward.iter().copied());
        }
        sources.sort_unstable();
        sources
    }

    pub(super) fn contains(&self, row: BTreeMap<usize, F::Element>) -> bool {
        let mut work: SparseRow<_> = row.into_iter().collect();
        while let Some(&(leading, _)) = work.first() {
            let Some(pivot) = self.pivots.get(&leading) else {
                return false;
            };
            work = eliminate(&self.field, &work, &pivot.entries);
        }
        true
    }

    fn target_dependencies(&self, targets: &[usize]) -> BTreeSet<usize> {
        let mut reachable = BTreeSet::new();
        let mut queue = targets.to_vec();
        while let Some(column) = queue.pop() {
            if let Some(row) = self.pivots.get(&column)
                && reachable.insert(column)
            {
                queue.extend(row.entries[1..].iter().map(|(next, _)| next));
            }
        }
        reachable
    }
}

pub(super) struct Exact;

pub(super) trait EliminationField {
    type Element: Clone;
    fn zero(&self) -> Self::Element;
    fn one(&self) -> Self::Element;
    fn is_zero(&self, value: &Self::Element) -> bool;
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element;
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element;
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element;
}

impl EliminationField for Exact {
    type Element = RationalFunction;

    fn zero(&self) -> Self::Element {
        RationalFunction::zero()
    }
    fn one(&self) -> Self::Element {
        RationalFunction::one()
    }
    fn is_zero(&self, value: &Self::Element) -> bool {
        value.is_zero()
    }
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        mul(a, b)
    }
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        sub(a, b)
    }
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        div(a, b)
    }
}

impl EliminationField for Zp64 {
    type Element = u64;

    fn zero(&self) -> u64 {
        0
    }
    fn one(&self) -> u64 {
        1
    }
    fn is_zero(&self, value: &u64) -> bool {
        *value == 0
    }
    fn mul(&self, a: &u64, b: &u64) -> u64 {
        Zp64::mul(*self, *a, *b)
    }
    fn sub(&self, a: &u64, b: &u64) -> u64 {
        Zp64::sub(*self, *a, *b)
    }
    fn div(&self, a: &u64, b: &u64) -> u64 {
        Zp64::div(*self, *a, *b).expect("nonzero finite-field pivot")
    }
}

fn eliminate<F: EliminationField>(
    field: &F,
    row: &[(usize, F::Element)],
    pivot: &[(usize, F::Element)],
) -> SparseRow<F::Element> {
    let factor = field.div(&row[0].1, &pivot[0].1);
    let mut result = Vec::with_capacity(row.len().max(pivot.len()) - 1);
    let mut tail = row[1..].iter().peekable();
    for (column, value) in &pivot[1..] {
        while tail.peek().is_some_and(|(next, _)| next < column) {
            result.push(tail.next().expect("peeked row entry").clone());
        }
        let previous = tail.next_if(|(next, _)| next == column);
        let product = field.mul(&factor, value);
        let entry = if let Some((_, value)) = previous {
            field.sub(value, &product)
        } else {
            field.sub(&field.zero(), &product)
        };
        if !field.is_zero(&entry) {
            result.push((*column, entry));
        }
    }
    result.extend(tail.cloned());
    result
}

fn subtract_entry<F: EliminationField>(
    field: &F,
    row: &mut BTreeMap<usize, F::Element>,
    column: usize,
    value: &F::Element,
) {
    match row.entry(column) {
        Entry::Occupied(mut entry) => {
            let updated = field.sub(entry.get(), value);
            if field.is_zero(&updated) {
                entry.remove();
            } else {
                *entry.get_mut() = updated;
            }
        }
        Entry::Vacant(entry) => {
            entry.insert(field.sub(&field.zero(), value));
        }
    }
}

// A row that loses its leading term can spill into a later block, even when
// its tail couples incomparable sectors. Never discard such a constraint.
#[derive(Debug)]
struct WorkRow<T> {
    entries: SparseRow<T>,
    source: usize,
    forward: Vec<usize>,
}

type ActiveBlock<T> = BTreeMap<usize, Vec<WorkRow<T>>>;

/// Adds two rational functions, panicking only on a zero-denominator invariant.
pub(crate) fn add(left: &RationalFunction, right: &RationalFunction) -> RationalFunction {
    left.add(right)
        .expect("rational-function addition preserves a nonzero denominator")
}

/// Subtracts two rational functions.
pub(crate) fn sub(left: &RationalFunction, right: &RationalFunction) -> RationalFunction {
    left.sub(right)
        .expect("rational-function subtraction preserves a nonzero denominator")
}

/// Multiplies two rational functions.
pub(crate) fn mul(left: &RationalFunction, right: &RationalFunction) -> RationalFunction {
    left.mul(right)
        .expect("rational-function multiplication preserves a nonzero denominator")
}

/// Divides two rational functions.
pub(crate) fn div(left: &RationalFunction, right: &RationalFunction) -> RationalFunction {
    left.div(right)
        .expect("division by a nonzero rational function")
}

/// Returns the additive inverse.
pub(crate) fn neg(value: &RationalFunction) -> RationalFunction {
    value.neg()
}

/// Returns the coordinate rows that extend the given independent rows to a basis.
pub(crate) fn missing_basis_vectors(
    rows: &[Vec<RationalFunction>],
    width: usize,
) -> Option<Vec<usize>> {
    let mut work = rows.to_vec();
    let mut rank = 0;
    let mut missing = Vec::new();
    for column in 0..width {
        let Some(pivot) = (rank..work.len()).find(|&row| !work[row][column].is_zero()) else {
            missing.push(column);
            continue;
        };
        work.swap(rank, pivot);
        let (pivots, remaining) = work.split_at_mut(rank + 1);
        let basis = &pivots[rank][column..];
        for row in remaining {
            if row[column].is_zero() {
                continue;
            }
            let factor = div(&row[column], &basis[0]);
            for (entry, coefficient) in row[column..].iter_mut().zip(basis) {
                *entry = sub(entry, &mul(&factor, coefficient));
            }
        }
        rank += 1;
    }
    (rank == rows.len()).then_some(missing)
}

/// Builds a rational-function matrix by inverting a square matrix.
///
/// Pivoting is exact: any nonzero pivot is acceptable because the
/// coefficients live in a field.
pub(crate) fn invert(matrix: &[Vec<RationalFunction>]) -> Option<Vec<Vec<RationalFunction>>> {
    let size = matrix.len();
    if matrix.iter().any(|row| row.len() != size) {
        return None;
    }
    let mut work = matrix.to_vec();
    let mut inverse = vec![vec![RationalFunction::zero(); size]; size];
    for (index, row) in inverse.iter_mut().enumerate() {
        row[index] = RationalFunction::one();
    }
    for column in 0..size {
        let pivot = (column..size).find(|&row| !work[row][column].is_zero())?;
        work.swap(column, pivot);
        inverse.swap(column, pivot);
        let pivot_value = work[column][column].clone();
        for entry in &mut work[column] {
            *entry = div(entry, &pivot_value);
        }
        for entry in &mut inverse[column] {
            *entry = div(entry, &pivot_value);
        }
        for row in 0..size {
            if row == column || work[row][column].is_zero() {
                continue;
            }
            let factor = work[row][column].clone();
            for index in 0..size {
                let reduction = mul(&factor, &work[column][index]);
                work[row][index] = sub(&work[row][index], &reduction);
                let reduction = mul(&factor, &inverse[column][index]);
                inverse[row][index] = sub(&inverse[row][index], &reduction);
            }
        }
    }
    Some(inverse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_algebra::SparseMatrixZp64;

    #[test]
    fn a_rank_deficient_block_spills_a_constraint_into_later_sectors() {
        let blocks = SectorBlocks::new([3, 2, 1, 0]);
        let rows = vec![
            vec![(0, 1), (1, 1)],
            vec![(0, 1), (2, 1)],
            vec![(2, 1), (3, 1)],
        ];
        let field = Zp64::new(101).unwrap();
        let factor = BlockEchelon::factor(&blocks, rows, field, true);
        assert_eq!(factor.pivot_columns().collect::<Vec<_>>(), vec![0, 1, 2]);
        assert_eq!(
            factor.expansions(&[0, 1, 2, 3]),
            vec![vec![(3, 1)], vec![(3, 100)], vec![(3, 100)], vec![(3, 1)]]
        );
        assert_eq!(factor.witness_sources(&[2]), vec![2]);
        assert_eq!(factor.witness_sources(&[1]), vec![0, 1, 2]);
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
            .rref();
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
            let factors = BlockEchelon::factor(&blocks, rows.clone(), field, true);
            assert!(factors.pivot_columns().eq(expected.keys().copied()));
            for (target, expansion) in factors.expansions(&targets).iter().enumerate() {
                let expected = expected
                    .get(&target)
                    .cloned()
                    .unwrap_or_else(|| vec![(target, 1)]);
                assert_eq!(*expansion, expected);
                let witness_rows = factors
                    .witness_sources(&[target])
                    .into_iter()
                    .map(|source| rows[source].clone());
                let witness = BlockEchelon::factor(&blocks, witness_rows, field, false);
                assert_eq!(witness.expansions(&[target]), vec![expected]);
            }
        }
    }
}
