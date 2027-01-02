//! Markowitz unit cancellation and connected support decomposition.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_traits::{One, Zero};
use symrs_core::check_cancelled;

use super::{IntegerRow, NormalFormError, Work};

pub(super) type Row = BTreeMap<usize, BigInt>;

// Index both axes, but keep coefficients only in rows. Column labels are
// sparse as well: neither scratch nor allocation depends on an empty tail.
pub(super) struct Front {
    rows: Vec<Row>,
    columns: BTreeMap<usize, BTreeSet<usize>>,
    eligible: BTreeSet<(usize, usize)>,
    entries: usize,
}

impl Front {
    pub(super) fn new(input: &[IntegerRow]) -> Result<Self, NormalFormError> {
        let mut front = Self {
            rows: vec![Row::new(); input.len()],
            columns: BTreeMap::new(),
            eligible: BTreeSet::new(),
            entries: 0,
        };
        for (i, row) in input.iter().enumerate() {
            check_cancelled()?;
            front.put(i, row.iter().cloned().collect());
        }
        Ok(front)
    }

    pub(super) fn peel(&mut self, work: &mut Work) -> Result<usize, NormalFormError> {
        let mut units = 0;
        while let Some(&(weight, i)) = self.eligible.first() {
            work.charge()?;
            // Row-first Markowitz: among unit pivots on the lightest eligible
            // row minimize the fill bound (row_degree-1)(column_degree-1).
            let column = self.rows[i]
                .iter()
                .filter(|(_, x)| x.magnitude().is_one())
                .map(|(&j, _)| j)
                .min_by_key(|j| (weight - 1) as u128 * (self.columns[j].len() - 1) as u128)
                .expect("eligible row has a unit");
            let mut pivot = self.take(i);
            let unit = pivot.remove(&column).expect("pivot column");
            for j in self.columns.remove(&column).expect("active pivot column") {
                // Update only changed incidences. Reindexing the entire target
                // after peeling each leaf is quadratic on a star graph.
                let row = &mut self.rows[j];
                self.eligible.remove(&(row.len(), j));
                self.entries -= row.len();
                let scale = row.remove(&column).expect("incidence") * &unit;
                subtract(row, &pivot, &scale, work, |col, present| {
                    let adjacent = self.columns.get_mut(&col).expect("pivot incidence");
                    if present {
                        adjacent.insert(j);
                    } else {
                        adjacent.remove(&j);
                    }
                })?;
                self.entries += row.len();
                work.entries(self.entries)?;
                if row.values().any(|v| v.magnitude().is_one()) {
                    self.eligible.insert((row.len(), j));
                }
            }
            units += 1;
        }
        Ok(units)
    }

    // Every connected support component is a direct summand, independently
    // of the coefficient ring. Visit it once and release it before the next
    // one; repeated torsion blocks need not share one large Krylov system.
    pub(super) fn components(
        mut self,
        mut visit: impl FnMut(&[IntegerRow]) -> Result<(), NormalFormError>,
    ) -> Result<(), NormalFormError> {
        let mut pending = Vec::new();
        let mut block = Vec::new();
        for start in 0..self.rows.len() {
            if self.rows[start].is_empty() {
                continue;
            }
            pending.push(start);
            while let Some(i) = pending.pop() {
                check_cancelled()?;
                let row = std::mem::take(&mut self.rows[i]);
                if row.is_empty() {
                    continue;
                }
                for column in row.keys() {
                    if let Some(adjacent) = self.columns.remove(column) {
                        pending.extend(adjacent);
                    }
                }
                block.push(row.into_iter().collect());
            }
            visit(&block)?;
            block.clear();
        }
        Ok(())
    }

    fn put(&mut self, i: usize, row: Row) {
        self.entries += row.len();
        if row.values().any(|value| value.magnitude().is_one()) {
            self.eligible.insert((row.len(), i));
        }
        for &j in row.keys() {
            self.columns.entry(j).or_default().insert(i);
        }
        self.rows[i] = row;
    }

    fn take(&mut self, i: usize) -> Row {
        let row = std::mem::take(&mut self.rows[i]);
        self.entries -= row.len();
        self.eligible.remove(&(row.len(), i));
        for column in row.keys() {
            self.columns
                .get_mut(column)
                .expect("active column")
                .remove(&i);
        }
        row
    }
}

pub(super) fn subtract(
    row: &mut Row,
    pivot: &Row,
    scale: &BigInt,
    work: &mut Work,
    mut change: impl FnMut(usize, bool),
) -> Result<(), NormalFormError> {
    work.charge()?;
    for (&column, value) in pivot {
        let entry = row.entry(column).or_default();
        let absent = entry.is_zero();
        *entry -= scale * value;
        if entry.is_zero() {
            row.remove(&column);
            change(column, false);
        } else {
            work.coefficient(entry)?;
            if absent {
                change(column, true);
            }
        }
    }
    Ok(())
}
