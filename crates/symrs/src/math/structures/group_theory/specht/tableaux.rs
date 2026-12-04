//! Standard Young tableaux of a partition and their enumeration.

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive};

use super::{SpechtError, SpechtLimits};

/// A standard Young tableau with one-based labels increasing along rows and columns.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct StandardTableau {
    rows: Vec<Vec<usize>>,
}

impl StandardTableau {
    /// Returns the partition shape, that is, the row lengths top to bottom.
    pub fn shape(&self) -> Vec<usize> {
        self.rows.iter().map(Vec::len).collect()
    }

    /// Returns the rows top to bottom.
    pub fn rows(&self) -> &[Vec<usize>] {
        &self.rows
    }

    /// Returns the number of cells, equivalently the largest label.
    pub fn size(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    pub(super) fn key(&self) -> Vec<usize> {
        self.rows.iter().flatten().copied().collect()
    }
}

/// Enumerates all standard tableaux of a partition with default bounds.
pub fn standard_tableaux(partition: &[usize]) -> Result<Vec<StandardTableau>, SpechtError> {
    standard_tableaux_with_limits(partition, SpechtLimits::default())
}

/// Enumerates all standard tableaux subject to explicit caller-selected bounds.
pub fn standard_tableaux_with_limits(
    partition: &[usize],
    limits: SpechtLimits,
) -> Result<Vec<StandardTableau>, SpechtError> {
    let degree = validate_partition(partition, limits)?;
    let dimension = hook_length_dimension(partition);
    if dimension > BigUint::from(limits.max_dimension) {
        return Err(SpechtError::DimensionLimit {
            dimension,
            limit: limits.max_dimension,
        });
    }
    let capacity = dimension
        .to_usize()
        .expect("dimension is bounded by the configured usize limit");
    let mut remaining = partition.to_vec();
    let mut rows = partition
        .iter()
        .map(|&length| vec![0; length])
        .collect::<Vec<_>>();
    let mut tableaux = Vec::with_capacity(capacity);
    enumerate_tableaux(&mut remaining, &mut rows, degree, &mut tableaux);
    tableaux.sort_unstable();
    Ok(tableaux)
}

fn validate_partition(partition: &[usize], limits: SpechtLimits) -> Result<usize, SpechtError> {
    let mut degree = 0usize;
    let mut previous = None;
    for (row, &part) in partition.iter().enumerate() {
        if part == 0 {
            return Err(SpechtError::ZeroPart { row });
        }
        if let Some(previous) = previous
            && part > previous
        {
            return Err(SpechtError::NotNonincreasing {
                row,
                previous,
                part,
            });
        }
        previous = Some(part);
        degree = degree
            .checked_add(part)
            .ok_or(SpechtError::DegreeOverflow)?;
    }
    if degree > limits.max_degree {
        return Err(SpechtError::DegreeLimit {
            degree,
            limit: limits.max_degree,
        });
    }
    Ok(degree)
}

fn hook_length_dimension(partition: &[usize]) -> BigUint {
    let degree = partition.iter().sum::<usize>();
    let mut hook_product = BigUint::one();
    for (row, &length) in partition.iter().enumerate() {
        for column in 0..length {
            let below = partition.iter().filter(|&&other| other > column).count();
            let hook = (length - column) + (below - row - 1);
            hook_product *= BigUint::from(hook);
        }
    }
    factorial(degree) / hook_product
}

fn factorial(degree: usize) -> BigUint {
    let mut result = BigUint::one();
    for value in 1..=degree {
        result *= BigUint::from(value);
    }
    result
}

fn enumerate_tableaux(
    remaining: &mut [usize],
    rows: &mut [Vec<usize>],
    degree: usize,
    tableaux: &mut Vec<StandardTableau>,
) {
    if degree == 0 {
        tableaux.push(StandardTableau {
            rows: rows.to_vec(),
        });
        return;
    }
    let mut candidate_lists = vec![removable_rows(remaining)];
    let mut next_candidate = vec![0usize];
    let mut level = 0usize;
    loop {
        if level == degree {
            tableaux.push(StandardTableau {
                rows: rows.to_vec(),
            });
            level -= 1;
            undo_placement(
                remaining,
                rows,
                &candidate_lists,
                &next_candidate,
                level,
                degree,
            );
            continue;
        }
        if next_candidate[level] < candidate_lists[level].len() {
            let row = candidate_lists[level][next_candidate[level]];
            next_candidate[level] += 1;
            let label = degree - level;
            remaining[row] -= 1;
            let column = remaining[row];
            rows[row][column] = label;
            level += 1;
            if level < degree {
                candidate_lists.push(removable_rows(remaining));
                next_candidate.push(0);
            }
        } else {
            candidate_lists.pop();
            next_candidate.pop();
            if level == 0 {
                break;
            }
            level -= 1;
            undo_placement(
                remaining,
                rows,
                &candidate_lists,
                &next_candidate,
                level,
                degree,
            );
        }
    }
}

fn removable_rows(remaining: &[usize]) -> Vec<usize> {
    remaining
        .iter()
        .enumerate()
        .filter_map(|(row, &length)| {
            let is_corner =
                length > 0 && (row + 1 == remaining.len() || length > remaining[row + 1]);
            is_corner.then_some(row)
        })
        .collect()
}

fn undo_placement(
    remaining: &mut [usize],
    rows: &mut [Vec<usize>],
    candidate_lists: &[Vec<usize>],
    next_candidate: &[usize],
    level: usize,
    degree: usize,
) {
    let row = candidate_lists[level][next_candidate[level] - 1];
    let label = degree - level;
    let column = remaining[row];
    debug_assert_eq!(rows[row][column], label);
    remaining[row] += 1;
    rows[row][column] = 0;
}

pub(super) fn adjacent_data(
    tableau: &StandardTableau,
    adjacent: usize,
) -> (i128, Option<StandardTableau>) {
    let mut first = None;
    let mut second = None;
    for (row, cells) in tableau.rows.iter().enumerate() {
        for (column, &label) in cells.iter().enumerate() {
            if label == adjacent {
                first = Some((row, column));
            } else if label == adjacent + 1 {
                second = Some((row, column));
            }
        }
    }
    let (first_row, first_column) = first.expect("standard tableau contains every label");
    let (second_row, second_column) = second.expect("standard tableau contains every label");
    let distance =
        (second_column as i128 - second_row as i128) - (first_column as i128 - first_row as i128);
    if first_row == second_row || first_column == second_column {
        (distance, None)
    } else {
        let mut rows = tableau.rows.clone();
        rows[first_row][first_column] = adjacent + 1;
        rows[second_row][second_column] = adjacent;
        (distance, Some(StandardTableau { rows }))
    }
}
