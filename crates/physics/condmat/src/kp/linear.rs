//! Sparse, exact echelon reduction of homogeneous rational equations.

use std::collections::{BTreeMap, btree_map::Entry};

use num_rational::BigRational;
use num_traits::{One, Zero};

pub(super) type Row = BTreeMap<usize, BigRational>;

#[derive(Default)]
pub(super) struct Echelon {
    pivots: BTreeMap<usize, Row>,
}

impl Echelon {
    pub(super) fn insert(&mut self, mut row: Row) {
        while let Some((&pivot, lead)) = row.first_key_value() {
            let lead = lead.clone();
            if let Some(reduction) = self.pivots.get(&pivot) {
                row.remove(&pivot);
                for (&column, coefficient) in reduction.range((pivot + 1)..) {
                    add_to_row(&mut row, column, -(&lead * coefficient));
                }
            } else {
                for value in row.values_mut() {
                    *value /= &lead;
                }
                self.pivots.insert(pivot, row);
                return;
            }
        }
    }

    pub(super) fn rank(&self) -> usize {
        self.pivots.len()
    }

    pub(super) fn nullspace(&self, variables: usize) -> impl Iterator<Item = Row> + '_ {
        (0..variables)
            .filter(|free| !self.pivots.contains_key(free))
            .map(|free| self.back_substitute(free))
    }

    fn back_substitute(&self, free: usize) -> Row {
        let mut vector = Row::from([(free, BigRational::one())]);
        for (&pivot, row) in self.pivots.range(..free).rev() {
            let value: BigRational = row
                .range((pivot + 1)..=free)
                .filter_map(|(column, coefficient)| vector.get(column).map(|v| coefficient * v))
                .sum();
            if !value.is_zero() {
                vector.insert(pivot, -value);
            }
        }
        vector
    }
}

pub(super) fn add_to_row(row: &mut Row, column: usize, value: BigRational) {
    if value.is_zero() {
        return;
    }
    match row.entry(column) {
        Entry::Vacant(entry) => {
            entry.insert(value);
        }
        Entry::Occupied(mut entry) => {
            *entry.get_mut() += value;
            if entry.get().is_zero() {
                entry.remove();
            }
        }
    }
}
