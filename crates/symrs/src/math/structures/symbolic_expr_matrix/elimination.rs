use std::collections::BTreeSet;

use rayon::prelude::*;

use super::field::{FieldRow, FieldWork, nonzero_condition};
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    extend_conditions, resource_limit,
};
use crate::{DomainCondition, RationalFunction};

impl SymbolicExprMatrix {
    /// Returns the generic rank over the exact rational-function field.
    pub fn rank(&self) -> Result<usize, SymbolicMatrixError> {
        self.rank_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes the generic rank under caller-selected elimination limits.
    pub fn rank_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<usize, SymbolicMatrixError> {
        Ok(self.reduce(None, PivotDomain::Ignore, limits)?.pivots.len())
    }

    /// Returns a basis of the generic nullspace as column matrices.
    pub fn nullspace(&self) -> Result<Vec<Self>, SymbolicMatrixError> {
        self.nullspace_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes the nullspace in increasing free-column order, preferring constant pivots
    /// to avoid removable specialization restrictions.
    pub fn nullspace_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<Self>, SymbolicMatrixError> {
        let reduced = self.reduce(None, PivotDomain::Nullspace, limits)?;
        let pivot_columns: BTreeSet<_> = reduced.pivots.iter().copied().collect();
        let free = (0..self.columns)
            .filter(|column| !pivot_columns.contains(column))
            .collect::<Vec<_>>();
        let vector = |&column: &usize| {
            let entries = reduced
                .pivots
                .iter()
                .enumerate()
                .filter_map(|(row, &pivot)| {
                    Some((pivot, 0, reduced.rows[row].get(&column)?.neg()))
                });
            Self::from_field_entries(
                self.columns,
                1,
                std::iter::once((column, 0, RationalFunction::one())).chain(entries),
                &reduced.conditions,
                limits,
            )
        };
        if free.len() >= 2 && free.len().saturating_mul(reduced.pivots.len()) >= 4_096 {
            free.par_iter()
                .map(vector)
                .collect::<Vec<_>>()
                .into_iter()
                .collect()
        } else {
            free.iter().map(vector).collect()
        }
    }

    /// Solves A X = B for a unique exact solution over the rational-function field.
    pub fn solve(&self, rhs: &Self) -> Result<Self, SymbolicMatrixError> {
        self.solve_with_limits(rhs, SymbolicMatrixLimits::default())
    }

    /// Solves for all RHS columns together, under caller-selected elimination limits.
    pub fn solve_with_limits(
        &self,
        rhs: &Self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let domain = if self.rows == self.columns {
            PivotDomain::DeterminantGuard
        } else {
            PivotDomain::Generic
        };
        let reduced = self.reduce(Some(rhs), domain, limits)?;
        let rank = reduced.pivots.len();
        if reduced.rows[rank..]
            .iter()
            .any(|row| row.range(self.columns..).next().is_some())
        {
            return Err(SymbolicMatrixError::Inconsistent);
        }
        if rank != self.columns {
            return Err(SymbolicMatrixError::Underdetermined);
        }
        Self::from_field_entries(
            self.columns,
            rhs.columns,
            reduced
                .rows
                .into_iter()
                .take(rank)
                .enumerate()
                .flat_map(|(row, mut entries)| {
                    entries
                        .split_off(&self.columns)
                        .into_iter()
                        .map(move |(column, value)| (row, column - self.columns, value))
                }),
            &reduced.conditions,
            limits,
        )
    }

    pub(super) fn reduce(
        &self,
        rhs: Option<&Self>,
        domain: PivotDomain,
        limits: SymbolicMatrixLimits,
    ) -> Result<Reduction, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        if let Some(rhs) = rhs {
            if rhs.rows != self.rows {
                return Err(SymbolicMatrixError::RightHandSideRowMismatch {
                    expected: self.rows,
                    actual: rhs.rows,
                });
            }
            rhs.ensure_limits(limits)?;
            self.columns.checked_add(rhs.columns).ok_or(
                SymbolicMatrixError::DimensionOverflow {
                    rows: self.rows,
                    columns: self.columns,
                },
            )?;
        }
        let mut conditions = self.domain_conditions.iter().cloned().collect();
        if let Some(rhs) = rhs {
            extend_conditions(&mut conditions, &rhs.domain_conditions, limits)?;
        }
        let mut work = FieldWork::new(limits);
        let mut rows = Vec::with_capacity(self.rows);
        let mut entry_count = [0; 2];
        for (index, entries) in self.entries.iter().enumerate() {
            let mut row = work.read_row(entries, 0)?;
            entry_count[0] += row.len();
            if let Some(rhs) = rhs {
                let augmented = work.read_row(&rhs.entries[index], self.columns)?;
                entry_count[1] += augmented.len();
                row.extend(augmented);
            }
            rows.push(row);
        }
        let mut reduction = Reduction {
            rows,
            pivots: Vec::new(),
            conditions,
            entry_count,
        };
        let determinant = reduction.eliminate(self.columns, domain, &mut work, limits)?;
        if matches!(domain, PivotDomain::DeterminantGuard) && reduction.pivots.len() == self.columns
        {
            reduction.record_nonzero(&determinant, limits)?;
        }
        Ok(reduction)
    }
}

#[derive(Clone, Copy)]
pub(super) enum PivotDomain {
    Ignore,
    Generic,
    Nullspace,
    DeterminantGuard,
    Determinant,
}

pub(super) struct Reduction {
    pub(super) rows: Vec<FieldRow>,
    pub(super) pivots: Vec<usize>,
    pub(super) conditions: BTreeSet<DomainCondition>,
    entry_count: [usize; 2],
}

impl Reduction {
    pub(super) fn determinant(
        rows: Vec<FieldRow>,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        let order = rows.len();
        let entry_count = [rows.iter().map(FieldRow::len).sum(), 0];
        if entry_count[0] > limits.max_nonzero_entries {
            return Err(resource_limit(
                SymbolicMatrixResource::MatrixEntries,
                limits.max_nonzero_entries,
            ));
        }
        let mut reduction = Self {
            rows,
            pivots: Vec::new(),
            conditions: BTreeSet::new(),
            entry_count,
        };
        let determinant = reduction.eliminate(order, PivotDomain::Determinant, work, limits)?;
        if reduction.pivots.len() == order {
            Ok(determinant)
        } else {
            Ok(RationalFunction::zero())
        }
    }

    fn eliminate(
        &mut self,
        columns: usize,
        domain: PivotDomain,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        let mut determinant = RationalFunction::one();
        let mut ordered_columns = 0..columns;
        let mut prefer_constants = matches!(domain, PivotDomain::Nullspace);
        while self.pivots.len() < self.rows.len() {
            let target = self.pivots.len();
            let constant = if prefer_constants {
                self.rows[target..]
                    .iter()
                    .enumerate()
                    .filter_map(|(row, entries)| {
                        entries.range(..columns).find_map(|(&column, value)| {
                            value.as_rational().map(|_| (column, target + row))
                        })
                    })
                    .min_by_key(|&(column, _)| column)
            } else {
                None
            };
            let (column, pivot) = if let Some(constant) = constant {
                constant
            } else {
                prefer_constants = false;
                let Some(candidate) = ordered_columns.find_map(|column| {
                    let mut candidates = self.rows[target..]
                        .iter()
                        .enumerate()
                        .filter_map(|(row, entries)| Some((target + row, entries.get(&column)?)));
                    let (first, value) = candidates.next()?;
                    let pivot = if value.as_rational().is_some() {
                        first
                    } else {
                        candidates
                            .find_map(|(row, value)| value.as_rational().map(|_| row))
                            .unwrap_or(first)
                    };
                    Some((column, pivot))
                }) else {
                    break;
                };
                candidate
            };
            self.rows.swap(pivot, target);
            let mut normalized = std::mem::take(&mut self.rows[target]);
            let value = normalized
                .remove(&column)
                .expect("selected pivot is stored");
            match domain {
                PivotDomain::Generic | PivotDomain::Nullspace => {
                    self.record_nonzero(&value, limits)?
                }
                PivotDomain::Determinant | PivotDomain::DeterminantGuard => {
                    if pivot != target {
                        determinant = determinant.neg();
                    }
                    if !value.is_one() {
                        determinant = work.mul(&determinant, &value)?;
                    }
                }
                _ => {}
            }
            if !value.is_one() && !normalized.is_empty() {
                let inverse = value.reciprocal()?;
                for entry in normalized.values_mut() {
                    *entry = work.mul(entry, &inverse)?;
                }
            }
            let start = if matches!(domain, PivotDomain::Determinant) {
                target + 1
            } else {
                0
            };
            for row in &mut self.rows[start..] {
                let Some(factor) = row.remove(&column) else {
                    continue;
                };
                self.entry_count[0] -= 1;
                let factor = factor.neg();
                for (&index, pivot_entry) in &normalized {
                    let count = &mut self.entry_count[usize::from(index >= columns)];
                    let product = work.mul(&factor, pivot_entry)?;
                    if let Some(entry) = row.get_mut(&index) {
                        let result = work.add(entry, &product)?;
                        if result.is_zero() {
                            row.remove(&index);
                            *count -= 1;
                        } else {
                            *entry = result;
                        }
                    } else {
                        if *count == limits.max_nonzero_entries {
                            return Err(resource_limit(
                                SymbolicMatrixResource::MatrixEntries,
                                limits.max_nonzero_entries,
                            ));
                        }
                        *count += 1;
                        row.insert(index, product);
                    }
                }
            }
            normalized.insert(column, RationalFunction::one());
            self.rows[target] = normalized;
            self.pivots.push(column);
        }
        Ok(determinant)
    }

    fn record_nonzero(
        &mut self,
        value: &RationalFunction,
        limits: SymbolicMatrixLimits,
    ) -> Result<(), SymbolicMatrixError> {
        if let Some(condition) = nonzero_condition(value.numerator(), limits)? {
            extend_conditions(&mut self.conditions, &[condition], limits)?;
        }
        Ok(())
    }
}
