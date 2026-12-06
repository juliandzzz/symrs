//! Row-sparse elimination over 64-bit prime fields.

use std::collections::{BTreeMap, BTreeSet};

use crate::modular::Zp64;

type Entry = (usize, u64);
type Row = Vec<Entry>;

/// A matrix whose rows store only nonzero residues, ordered by column.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparseMatrixZp64 {
    field: Zp64,
    columns: usize,
    rows: Vec<Row>,
}

impl SparseMatrixZp64 {
    /// Constructs a matrix, summing duplicate entries in the field.
    /// Returns `None` if an entry lies outside the specified shape.
    pub fn from_triplets(
        field: Zp64,
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, u64)>,
    ) -> Option<Self> {
        let mut rows = vec![Row::new(); rows];
        for (row, column, value) in entries {
            if column >= columns {
                return None;
            }
            rows.get_mut(row)?.push((column, field.normalize(value)));
        }
        for row in &mut rows {
            row.sort_unstable_by_key(|&(column, _)| column);
            row.dedup_by(|later, first| {
                if later.0 != first.0 {
                    return false;
                }
                first.1 = field.add(first.1, later.1);
                true
            });
            row.retain(|&(_, value)| value != 0);
        }
        Some(Self {
            field,
            columns,
            rows,
        })
    }

    /// Returns the number of rows and columns, including empty ones.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows.len(), self.columns)
    }

    /// Reads an entry, returning `None` only for an out-of-bounds index.
    pub fn get(&self, row: usize, column: usize) -> Option<u64> {
        (column < self.columns).then_some(())?;
        Some(coefficient(self.rows.get(row)?, column))
    }

    /// Returns the canonical reduced row echelon form in original column order.
    pub fn rref(&self) -> Self {
        self.reduced().0
    }

    /// Returns the number of independent rows.
    pub fn rank(&self) -> usize {
        self.clone()
            .forward(self.columns, PivotOrder::Markowitz)
            .len()
    }

    /// Solves `A x = b`, taking all free coordinates to be zero.
    /// Returns `None` for a mismatched right-hand side or inconsistent system.
    pub fn solve(&self, rhs: &[u64]) -> Option<Vec<u64>> {
        self.solve_with_profile(rhs).map(|(values, _)| values)
    }

    /// Returns a basis of the right nullspace, one vector per free column.
    pub fn nullspace(&self) -> Vec<Vec<u64>> {
        let (reduced, pivots) = self.reduced();
        (0..self.columns)
            .filter(|column| pivots.binary_search(column).is_err())
            .map(|column| {
                let mut vector = vec![0; self.columns];
                vector[column] = 1;
                for (row, &pivot) in reduced.rows.iter().zip(&pivots) {
                    vector[pivot] = self.field.neg(coefficient(row, column));
                }
                vector
            })
            .collect()
    }

    pub(super) fn solve_with_profile(&self, rhs: &[u64]) -> Option<(Vec<u64>, Vec<usize>)> {
        if rhs.len() != self.rows.len() {
            return None;
        }
        let columns = self.columns;
        let mut work = self.clone();
        work.columns = columns.checked_add(1)?;
        for (row, &value) in work.rows.iter_mut().zip(rhs) {
            let value = self.field.normalize(value);
            if value != 0 {
                row.push((columns, value));
            }
        }
        let mut pivots = work.forward(columns, PivotOrder::Markowitz);
        if work.rows[pivots.len()..].iter().any(|row| !row.is_empty()) {
            return None;
        }
        if pivots.len() != columns {
            pivots = work.order_pivots(columns, pivots);
        }
        let mut solution = vec![0; columns];
        for (row, &pivot) in work.rows.iter().zip(&pivots).rev() {
            let mut value = 0;
            for &(column, factor) in row {
                if column == columns {
                    value = self.field.add(value, factor);
                } else if column != pivot && solution[column] != 0 {
                    value = self
                        .field
                        .sub(value, self.field.mul(factor, solution[column]));
                }
            }
            solution[pivot] = value;
        }
        pivots.sort_unstable();
        Some((solution, pivots))
    }

    fn reduced(&self) -> (Self, Vec<usize>) {
        let mut work = self.clone();
        let pivots = work.forward(self.columns, PivotOrder::Markowitz);
        let pivots = work.order_pivots(self.columns, pivots);
        let mut incidence = ColumnIncidence::new(&work.rows, self.columns);
        let mut buffer = Row::new();
        for (index, &column) in pivots.iter().enumerate().rev() {
            let (upper, pivot_and_lower) = work.rows.split_at_mut(index);
            let pivot = &pivot_and_lower[0];
            for &target in incidence.take_targets(column).range(..index) {
                let row = &mut upper[target];
                eliminate(row, pivot, column, self.field, &mut buffer);
                incidence.update(target, &buffer, row);
            }
        }
        (work, pivots)
    }

    fn order_pivots(&mut self, columns: usize, pivots: Vec<usize>) -> Vec<usize> {
        if self
            .rows
            .iter()
            .zip(&pivots)
            .any(|(row, &pivot)| row[0].0 != pivot)
        {
            // A fill-minimizing column can hide a leading entry in a free column.
            return self.forward(columns, PivotOrder::Leading);
        }
        self.rows[..pivots.len()].sort_unstable_by_key(|row| row[0].0);
        let mut pivots = pivots;
        pivots.sort_unstable();
        pivots
    }

    fn forward(&mut self, columns: usize, order: PivotOrder) -> Vec<usize> {
        let mut incidence = ColumnIncidence::new(&self.rows, columns);
        let mut candidates: BTreeSet<_> = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(i, row)| order.key(i, coefficient_entries(row, columns)))
            .collect();
        let mut pivots = Vec::new();
        let mut pivot_rows = Vec::with_capacity(self.rows.len());
        let mut buffer = Row::new();
        while let Some((_, _, index)) = candidates.pop_first() {
            let mut pivot = std::mem::take(&mut self.rows[index]);
            let entries = coefficient_entries(&pivot, columns);
            let column = match order {
                PivotOrder::Markowitz => incidence.least_degree(entries),
                PivotOrder::Leading => entries[0].0,
            };
            incidence.update(index, entries, &[]);
            let inverse = self
                .field
                .inv(coefficient(&pivot, column))
                .expect("nonzero pivot");
            for (_, value) in &mut pivot {
                *value = self.field.mul(*value, inverse);
            }
            for target in incidence.take_targets(column) {
                let row = &mut self.rows[target];
                candidates.remove(
                    &order
                        .key(target, coefficient_entries(row, columns))
                        .expect("active row"),
                );
                eliminate(row, &pivot, column, self.field, &mut buffer);
                incidence.update(target, &buffer, row);
                if let Some(key) = order.key(target, coefficient_entries(row, columns)) {
                    candidates.insert(key);
                }
            }
            pivot_rows.push(pivot);
            pivots.push(column);
        }
        pivot_rows.extend(
            self.rows
                .iter_mut()
                .filter(|row| !row.is_empty())
                .map(std::mem::take),
        );
        pivot_rows.resize_with(self.rows.len(), Row::new);
        self.rows = pivot_rows;
        pivots
    }
}

#[derive(Clone, Copy)]
enum PivotOrder {
    Markowitz,
    Leading,
}

impl PivotOrder {
    fn key(self, index: usize, entries: &[Entry]) -> Option<(usize, usize, usize)> {
        let lead = entries.first()?.0;
        Some(match self {
            Self::Markowitz => (entries.len(), lead, index),
            Self::Leading => (lead, entries.len(), index),
        })
    }
}

struct ColumnIncidence {
    columns: usize,
    by_column: BTreeMap<usize, BTreeSet<usize>>,
}

impl ColumnIncidence {
    fn new(rows: &[Row], columns: usize) -> Self {
        let mut incidence = Self {
            columns,
            by_column: BTreeMap::new(),
        };
        for (index, row) in rows.iter().enumerate() {
            incidence.update(index, &[], row);
        }
        incidence
    }

    fn least_degree(&self, entries: &[Entry]) -> usize {
        // In the minimum-degree row, this minimizes the Markowitz fill estimate.
        entries
            .iter()
            .map(|entry| entry.0)
            .min_by_key(|column| (self.by_column[column].len(), *column))
            .expect("nonempty row")
    }

    fn take_targets(&mut self, column: usize) -> BTreeSet<usize> {
        self.by_column.remove(&column).unwrap_or_default()
    }

    fn update(&mut self, index: usize, before: &[Entry], after: &[Entry]) {
        let mut after = coefficient_entries(after, self.columns).iter().peekable();
        for &(column, _) in coefficient_entries(before, self.columns) {
            while after.peek().is_some_and(|entry| entry.0 < column) {
                let inserted = after.next().expect("peeked entry").0;
                self.by_column.entry(inserted).or_default().insert(index);
            }
            if after.peek().is_some_and(|entry| entry.0 == column) {
                after.next();
            } else if let std::collections::btree_map::Entry::Occupied(mut active) =
                self.by_column.entry(column)
            {
                active.get_mut().remove(&index);
                if active.get().is_empty() {
                    active.remove();
                }
            }
        }
        for &(column, _) in after {
            self.by_column.entry(column).or_default().insert(index);
        }
    }
}

fn coefficient_entries(row: &[Entry], columns: usize) -> &[Entry] {
    if row.last().is_some_and(|entry| entry.0 == columns) {
        &row[..row.len() - 1]
    } else {
        row
    }
}

fn coefficient(row: &[Entry], column: usize) -> u64 {
    row.binary_search_by_key(&column, |entry| entry.0)
        .map_or(0, |i| row[i].1)
}

fn eliminate(row: &mut Row, pivot: &[Entry], column: usize, field: Zp64, buffer: &mut Row) {
    let factor = coefficient(row, column);
    if factor == 0 {
        return;
    }
    buffer.clear();
    let mut old = row.iter().copied().peekable();
    for &(column, pivot_value) in pivot {
        while old.peek().is_some_and(|entry| entry.0 < column) {
            buffer.extend(old.next());
        }
        let current = if old.peek().is_some_and(|entry| entry.0 == column) {
            old.next().expect("matched entry").1
        } else {
            0
        };
        let value = field.sub(current, field.mul(factor, pivot_value));
        if value != 0 {
            buffer.push((column, value));
        }
    }
    buffer.extend(old);
    std::mem::swap(row, buffer);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_deficient_markowitz_pivots_keep_original_column_order() {
        let f = Zp64::new(7).unwrap();
        let matrix = SparseMatrixZp64::from_triplets(
            f,
            3,
            4,
            [(0, 0, 1), (0, 2, 1), (1, 0, 1), (1, 1, 1), (1, 3, 1)],
        )
        .unwrap();
        let expected = SparseMatrixZp64::from_triplets(
            f,
            3,
            4,
            [(0, 0, 1), (0, 2, 1), (1, 1, 1), (1, 2, 6), (1, 3, 1)],
        )
        .unwrap();
        assert_eq!(matrix.rref(), expected);
        assert_eq!(matrix.rank(), 2);
        assert_eq!(matrix.solve(&[3, 5, 0]), Some(vec![3, 2, 0, 0]));
        assert_eq!(matrix.nullspace(), vec![vec![6, 1, 1, 0], vec![0, 6, 0, 1]]);
        assert_eq!(matrix.solve(&[3, 5, 1]), None);
        assert_eq!(matrix.solve(&[3, 5]), None);
    }

    #[test]
    fn rref_and_solve_agree_with_dense_binary_enumeration() {
        let f = Zp64::new(2).unwrap();
        for bits in 0..64_u64 {
            let original = [bits & 7, bits >> 3];
            let entries = (0..2).flat_map(|i| (0..3).map(move |j| (i, j, (original[i] >> j) & 1)));
            let matrix = SparseMatrixZp64::from_triplets(f, 2, 3, entries).unwrap();
            let mut dense = original;
            let mut rank = 0;
            for col in 0..3 {
                if let Some(row) = (rank..2).find(|&row| dense[row] & (1 << col) != 0) {
                    dense.swap(row, rank);
                    let other = 1 - rank;
                    if dense[other] & (1 << col) != 0 {
                        dense[other] ^= dense[rank];
                    }
                    rank += 1;
                }
            }
            let rref = matrix.rref();
            for (i, row) in dense.into_iter().enumerate() {
                for j in 0..3 {
                    assert_eq!(rref.get(i, j), Some((row >> j) & 1));
                }
            }
            assert_eq!(matrix.rank(), rank);
            let applies =
                |value: u64| original.map(|row| u64::from((row & value).count_ones() % 2));
            let encode = |values: &[u64]| (0..3).map(|j| values[j] << j).sum::<u64>();
            let basis = matrix.nullspace();
            assert_eq!(basis.len(), 3 - rank);
            assert!(basis.iter().all(|v| applies(encode(v)) == [0, 0]));
            for rhs in [[0, 0], [1, 0], [0, 1], [1, 1]] {
                let solved = matrix.solve(&rhs);
                assert_eq!(solved.is_some(), (0..8).any(|x| applies(x) == rhs));
                if let Some(solution) = solved {
                    assert_eq!(applies(encode(&solution)), rhs);
                }
            }
        }
    }

    #[test]
    fn empty_columns_do_not_expand_the_elimination_workspace() {
        let f = Zp64::new(7).unwrap();
        let a =
            SparseMatrixZp64::from_triplets(f, 2, usize::MAX, [(1, usize::MAX - 1, 5)]).unwrap();
        assert_eq!(a.rank(), 1);
        assert_eq!(a.rref().get(0, usize::MAX - 1), Some(1));
    }

    #[test]
    fn triplets_normalize_and_cancel_without_storing_zeroes() {
        let f = Zp64::new(2).unwrap();
        let a =
            SparseMatrixZp64::from_triplets(f, 2, 3, [(0, 1, 3), (0, 1, 1), (1, 2, 5)]).unwrap();
        assert_eq!(a.shape(), (2, 3));
        assert_eq!(a.get(0, 1), Some(0));
        assert_eq!(a.get(1, 2), Some(1));
        assert_eq!(a.get(1, 3), None);
        assert!(SparseMatrixZp64::from_triplets(f, 1, 2, [(1, 0, 1)]).is_none());
    }
}
