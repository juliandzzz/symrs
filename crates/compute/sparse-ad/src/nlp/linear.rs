//! Pivoted sparse Gaussian elimination of a Newton system.

use std::collections::{BTreeMap, BTreeSet};

use crate::ad::MAX_NONZEROS;

pub(super) struct SparseSystem {
    rows: Vec<BTreeMap<usize, f64>>,
    rhs: Vec<f64>,
}

#[derive(Debug)]
pub(super) enum LinearFailure {
    Inconsistent,
    Singular,
    Nonfinite,
    FillLimit,
}

impl SparseSystem {
    pub(super) fn new(rhs: Vec<f64>) -> Self {
        Self {
            rows: vec![BTreeMap::new(); rhs.len()],
            rhs,
        }
    }

    pub(super) fn set(&mut self, row: usize, column: usize, value: f64) {
        if value != 0.0 {
            self.rows[row].insert(column, value);
        }
    }

    pub(super) fn solve(mut self) -> Result<Vec<f64>, LinearFailure> {
        let n = self.rhs.len();
        if self
            .rhs
            .iter()
            .chain(self.rows.iter().flat_map(BTreeMap::values))
            .any(|x| !x.is_finite())
        {
            return Err(LinearFailure::Nonfinite);
        }
        let mut incidence = Incidence::new(&self.rows);
        let mut stored = self.rows.iter().map(BTreeMap::len).sum::<usize>();
        if stored > MAX_NONZEROS {
            return Err(LinearFailure::FillLimit);
        }
        let mut pivots = Vec::with_capacity(n);
        let mut pivoted_rows = vec![false; n];
        while let Some(&(degree, column)) = incidence.order.first() {
            if degree == 0 {
                // A column without remaining incidence is free. A dependent
                // equality row removes one equation but leaves its multiplier
                // free; fix that variable to zero and keep eliminating.
                incidence.order.remove(&(degree, column));
                continue;
            }
            let row = pivot_row(&self.rows, &incidence.columns[column], column)
                .ok_or(LinearFailure::Singular)?;
            pivoted_rows[row] = true;
            let mut pivot = std::mem::take(&mut self.rows[row]);
            for &j in pivot.keys() {
                incidence.remove(row, j);
            }
            let diagonal = pivot.remove(&column).expect("selected nonzero pivot");
            let uneliminated = std::mem::take(&mut incidence.columns[column]);
            incidence.order.remove(&(uneliminated.len(), column));
            stored -= uneliminated.len();
            let rhs = self.rhs[row];
            for i in uneliminated {
                let entry = self.rows[i].remove(&column).expect("column incidence");
                let multiplier = entry / diagonal;
                self.rhs[i] = (-multiplier).mul_add(rhs, self.rhs[i]);
                for (&j, &coefficient) in &pivot {
                    let old = self.rows[i].get(&j).copied();
                    let value = (-multiplier).mul_add(coefficient, old.unwrap_or(0.0));
                    if !value.is_finite() {
                        return Err(LinearFailure::Nonfinite);
                    }
                    match (old, value == 0.0) {
                        (Some(_), true) => {
                            self.rows[i].remove(&j);
                            incidence.remove(i, j);
                            stored -= 1;
                        }
                        (None, false) => {
                            self.rows[i].insert(j, value);
                            incidence.insert(i, j);
                            stored += 1;
                            if stored > MAX_NONZEROS {
                                return Err(LinearFailure::FillLimit);
                            }
                        }
                        (Some(_), false) => {
                            self.rows[i].insert(j, value);
                        }
                        (None, true) => {}
                    }
                }
            }
            pivots.push((column, diagonal, pivot, rhs));
        }
        let mut inconsistent = false;
        for (row, entries) in self.rows.iter().enumerate() {
            if pivoted_rows[row] {
                continue;
            }
            if !entries.is_empty() {
                return Err(LinearFailure::Singular);
            }
            inconsistent |= self.rhs[row] != 0.0;
        }
        if inconsistent {
            return Err(LinearFailure::Inconsistent);
        }
        let mut solution = vec![0.0; n];
        for (column, diagonal, row, rhs) in pivots.into_iter().rev() {
            let value = row
                .into_iter()
                .fold(rhs, |acc, (j, a)| (-a).mul_add(solution[j], acc))
                / diagonal;
            if !value.is_finite() {
                return Err(LinearFailure::Nonfinite);
            }
            solution[column] = value;
        }
        Ok(solution)
    }
}

fn pivot_row(
    rows: &[BTreeMap<usize, f64>],
    candidates: &BTreeSet<usize>,
    column: usize,
) -> Option<usize> {
    // Use a sparsity-preserving row only if its pivot controls multiplier growth.
    const PIVOT_THRESHOLD: f64 = 0.1;
    let maximum = candidates
        .iter()
        .map(|&i| rows[i][&column].abs())
        .reduce(f64::max)?;
    candidates
        .iter()
        .copied()
        .filter(|&i| rows[i][&column].abs() >= PIVOT_THRESHOLD * maximum)
        .min_by(|&i, &j| {
            rows[i]
                .len()
                .cmp(&rows[j].len())
                .then_with(|| rows[j][&column].abs().total_cmp(&rows[i][&column].abs()))
        })
}

// Dynamic column degree ordering avoids a dense structural prepass and, in
// particular, avoids eliminating path-wide constraints into a dense primal block.
struct Incidence {
    columns: Vec<BTreeSet<usize>>,
    order: BTreeSet<(usize, usize)>,
}

impl Incidence {
    fn new(rows: &[BTreeMap<usize, f64>]) -> Self {
        let mut columns = vec![BTreeSet::new(); rows.len()];
        for (i, row) in rows.iter().enumerate() {
            for &j in row.keys() {
                columns[j].insert(i);
            }
        }
        let order = columns
            .iter()
            .enumerate()
            .map(|(j, rows)| (rows.len(), j))
            .collect();
        Self { columns, order }
    }

    fn insert(&mut self, row: usize, column: usize) {
        let rows = &mut self.columns[column];
        self.order.remove(&(rows.len(), column));
        rows.insert(row);
        self.order.insert((rows.len(), column));
    }

    fn remove(&mut self, row: usize, column: usize) {
        let rows = &mut self.columns[column];
        self.order.remove(&(rows.len(), column));
        rows.remove(&row);
        self.order.insert((rows.len(), column));
    }
}

#[cfg(test)]
mod tests {
    use super::{LinearFailure, SparseSystem};

    #[test]
    fn pivots_indefinite_saddle_point_and_restores_column_order() {
        let mut system = SparseSystem::new(vec![5.0, 7.0, 4.0]);
        for (i, j, a) in [
            (0, 1, 1.0),
            (0, 2, 2.0),
            (1, 0, 1.0),
            (1, 1, 2.0),
            (2, 0, 2.0),
        ] {
            system.set(i, j, a);
        }
        let x = system.solve().unwrap();
        for (actual, expected) in x.into_iter().zip([2.0, 2.5, 1.25]) {
            assert!((actual - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn drops_consistent_dependent_rows_and_rejects_inconsistent_ones() {
        let mut consistent = SparseSystem::new(vec![1.0, 2.0]);
        for (i, j, a) in [(0, 0, 1.0), (0, 1, 1.0), (1, 0, 2.0), (1, 1, 2.0)] {
            consistent.set(i, j, a);
        }
        assert_eq!(consistent.solve().unwrap(), vec![1.0, 0.0]);

        let mut inconsistent = SparseSystem::new(vec![1.0, 3.0]);
        for (i, j, a) in [(0, 0, 1.0), (0, 1, 1.0), (1, 0, 2.0), (1, 1, 2.0)] {
            inconsistent.set(i, j, a);
        }
        assert!(matches!(
            inconsistent.solve(),
            Err(LinearFailure::Inconsistent)
        ));
    }
}
