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
    crate::check_cancelled()?;
    let shape = YoungShape::new(partition)?;
    let degree = shape.degree();
    if degree > limits.max_degree {
        return Err(SpechtError::DegreeLimit {
            degree,
            limit: limits.max_degree,
        });
    }
    std::alloc::Layout::array::<usize>(degree).map_err(|_| SpechtError::TableauCapacity)?;
    let dimension = shape.dimension();
    if dimension > BigUint::from(limits.max_dimension) {
        return Err(SpechtError::DimensionLimit {
            dimension,
            limit: limits.max_dimension,
        });
    }
    let capacity = dimension
        .to_usize()
        .expect("dimension is bounded by the configured usize limit");
    let mut tableaux = Vec::new();
    tableaux
        .try_reserve_exact(capacity)
        .map_err(|_| SpechtError::TableauCapacity)?;
    shape.visit_standard::<SpechtError>(
        || Ok(()),
        |rows| {
            let rows = rows
                .iter()
                .map(|row| row.iter().map(|label| label + 1).collect())
                .collect();
            tableaux.push(StandardTableau { rows });
        },
    )?;
    tableaux.sort_unstable();
    Ok(tableaux)
}

/// A checked partition, with the size of its Young diagram.
#[derive(Clone, Copy, Debug)]
pub struct YoungShape<'a> {
    parts: &'a [usize],
    degree: usize,
}

impl<'a> YoungShape<'a> {
    /// Checks the row lengths and their sum. The empty partition is valid.
    pub fn new(parts: &'a [usize]) -> Result<Self, SpechtError> {
        let mut degree = 0usize;
        let mut previous = None;
        for (row, &part) in parts.iter().enumerate() {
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
        Ok(Self { parts, degree })
    }

    pub const fn degree(self) -> usize {
        self.degree
    }

    /// Product of hook lengths, including the cell itself in each hook.
    pub fn hook_product(self) -> BigUint {
        let mut hooks = BigUint::one();
        for (row, &width) in self.parts.iter().enumerate() {
            let below = &self.parts[row + 1..];
            for column in 0..width {
                let leg = below.partition_point(|&length| length > column);
                hooks *= width - column + leg;
            }
        }
        hooks
    }

    /// Number of standard tableaux, without constructing the Specht basis.
    pub fn dimension(self) -> BigUint {
        (2..=self.degree).map(BigUint::from).product::<BigUint>() / self.hook_product()
    }

    /// Visits zero-based standard fillings in lexicographic row-choice order.
    /// Charge once per placement and once before emitting each complete tableau.
    pub fn visit_standard<E: From<crate::Cancelled>>(
        self,
        mut charge: impl FnMut() -> Result<(), E>,
        mut emit: impl FnMut(&[Vec<usize>]),
    ) -> Result<(), E> {
        let shape = self.parts;
        let mut rows = vec![Vec::new(); shape.len()];
        let mut chosen_rows = Vec::new();
        let mut cursors = vec![0];
        while let Some(cursor) = cursors.last_mut() {
            crate::check_cancelled()?;
            let entry = chosen_rows.len();
            if entry == self.degree {
                charge()?;
                emit(&rows);
            } else if let Some(row) = (*cursor..shape.len()).find(|&r| {
                rows[r].len() < shape[r] && (r == 0 || rows[r].len() < rows[r - 1].len())
            }) {
                charge()?;
                *cursor = row + 1;
                rows[row].push(entry);
                chosen_rows.push(row);
                cursors.push(0);
                continue;
            }
            cursors.pop();
            if let Some(row) = chosen_rows.pop() {
                rows[row].pop();
            }
        }
        Ok(())
    }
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
