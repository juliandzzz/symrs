//! Split off contractible unit pairs before handing the residual complex to Smith reduction.

use std::collections::BTreeMap;

use num_bigint::{BigInt, Sign};
use num_traits::Zero;
use symrs_algebra::linear::normal_forms::NormalFormLimits;
use symrs_core::check_cancelled;

use crate::Result;
use crate::complex::CellularChains;
use crate::homology::{AbelianGroup, integer_homology_with_limits};
use crate::matrix::matrix;

use super::ChainGroup;

type Column = BTreeMap<usize, BigInt>;

pub(super) fn homology(
    groups: &[ChainGroup],
    matrix_limit: usize,
) -> Result<Vec<(usize, AbelianGroup)>> {
    let limits = NormalFormLimits::unbounded().with_max_matrix_entries(matrix_limit);
    let chains = contract(groups, limits)?;
    let mut result = Vec::new();
    for (degree, &count) in chains.cell_counts().iter().enumerate() {
        if count == 0 {
            continue;
        }
        let group = integer_homology_with_limits(&chains, degree, limits)?;
        if group.betti() != 0 || !group.torsion().is_empty() {
            result.push((degree, group));
        }
    }
    Ok(result)
}

// None means a generator has been paired with a neighbor. Changing basis at a
// unit pivot deletes its row and column in the neighboring maps: d² = 0 makes
// the missing coordinates dependent on the retained ones.
fn contract(groups: &[ChainGroup], limits: NormalFormLimits) -> Result<CellularChains> {
    let mut reduced: Vec<Vec<Option<Column>>> = Vec::with_capacity(groups.len());
    for group in groups {
        let mut columns = Vec::with_capacity(group.columns.len());
        for generator in &group.columns {
            check_cancelled()?;
            let column = generator
                .image
                .iter()
                .filter_map(|&(row, sign)| {
                    reduced.last()?[row]
                        .as_ref()
                        .map(|_| (row, BigInt::from(sign)))
                })
                .collect();
            columns.push(Some(column));
        }
        if let Some(target) = reduced.last_mut() {
            cancel_units(target, &mut columns)?;
        }
        reduced.push(columns);
    }

    let mut counts = Vec::new();
    let mut boundaries = Vec::new();
    let mut rows = Vec::new();
    for columns in reduced {
        check_cancelled()?;
        let count = columns.iter().flatten().count();
        if let Some(&height) = counts.last() {
            limits.check_shape(height, count)?;
            let mut differential = matrix(height, count, |_, _| BigInt::ZERO)?;
            for (col, entries) in columns.iter().flatten().enumerate() {
                for (&row, value) in entries {
                    differential[(rows[row], col)] = value.clone();
                }
            }
            boundaries.push(differential);
        }
        counts.push(count);
        let mut next = 0;
        rows = columns
            .iter()
            .map(|slot| {
                let row = next;
                next += usize::from(slot.is_some());
                row
            })
            .collect();
    }
    CellularChains::new(counts, boundaries)
}

fn cancel_units(target: &mut [Option<Column>], columns: &mut [Option<Column>]) -> Result<()> {
    let mut order = vec![None; target.len()];
    let mut pivots = Vec::new();
    loop {
        let before = pivots.len();
        for slot in &mut *columns {
            let Some(column) = slot else { continue };
            check_cancelled()?;
            reduce(column, &order, &pivots)?;
            let Some((&row, _)) = column
                .iter()
                .find(|(_, value)| value.magnitude().bits() == 1)
            else {
                continue;
            };
            let mut tail = slot.take().expect("active column");
            if tail.remove(&row).expect("unit pivot").sign() == Sign::Minus {
                for value in tail.values_mut() {
                    *value = -std::mem::take(value);
                }
            }
            target[row] = None;
            order[row] = Some(pivots.len());
            pivots.push((row, tail));
        }
        // Later pivots can expose units in a previously nonunit column.
        if before == pivots.len() {
            return Ok(());
        }
    }
}

fn reduce(column: &mut Column, order: &[Option<usize>], pivots: &[(usize, Column)]) -> Result<()> {
    // Each pivot tail contains only later or unpaired rows.
    while let Some(index) = column.keys().filter_map(|&row| order[row]).min() {
        check_cancelled()?;
        let (row, tail) = &pivots[index];
        let factor = column.remove(row).expect("pivot in support");
        for (&key, value) in tail {
            let entry = column.entry(key).or_default();
            *entry -= &factor * value;
            if entry.is_zero() {
                column.remove(&key);
            }
        }
    }
    Ok(())
}
