//! Homology of the tensor of a graded resolution with the residue field.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;

use crate::Polynomial;

use super::super::error::CommutativeAlgebraError;
use super::budget::Work;

/// Minimal graded Betti numbers βᵢⱼ of a polynomial-ring quotient.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GradedBettiTable {
    entries: Vec<BTreeMap<u64, usize>>,
}

impl GradedBettiTable {
    /// βᵢⱼ; degrees absent from the table have Betti number zero.
    pub fn get(&self, homological_degree: usize, internal_degree: u64) -> usize {
        self.column(homological_degree)
            .and_then(|column| column.get(&internal_degree).copied())
            .unwrap_or(0)
    }

    /// Nonzero entries grouped by internal degree at a fixed homological degree.
    pub fn column(&self, homological_degree: usize) -> Option<&BTreeMap<u64, usize>> {
        self.entries.get(homological_degree)
    }

    /// Largest homological degree with a nonzero entry; `None` for the zero quotient.
    pub fn projective_dimension(&self) -> Option<usize> {
        self.entries.len().checked_sub(1)
    }

    pub(super) fn build<'a>(
        shifts: &[Vec<u64>],
        matrices: impl Iterator<Item = &'a [Vec<Polynomial>]>,
        work: &mut Work,
    ) -> Result<Self, CommutativeAlgebraError> {
        let blocks: Vec<_> = shifts.iter().map(|row| group_by_degree(row)).collect();
        let mut entries: Vec<BTreeMap<_, _>> = blocks
            .iter()
            .map(|by_degree| {
                by_degree
                    .iter()
                    .map(|(&degree, indices)| (degree, indices.len()))
                    .collect()
            })
            .collect();
        // Over the residue field, βᵢⱼ = dim (Fᵢ ⊗ k)ⱼ - rank (dᵢ ⊗ k)ⱼ - rank (dᵢ₊₁ ⊗ k)ⱼ.
        for (i, (matrix, adjacent)) in matrices.zip(blocks.windows(2)).enumerate() {
            for (&degree, columns) in &adjacent[1] {
                if let Some(rows) = adjacent[0].get(&degree) {
                    let rank = constant_rank(matrix, rows, columns, work)?;
                    subtract_rank(&mut entries[i], degree, rank)?;
                    subtract_rank(&mut entries[i + 1], degree, rank)?;
                }
            }
        }
        for column in &mut entries {
            column.retain(|_, rank| *rank != 0);
        }
        entries.truncate(
            entries
                .iter()
                .rposition(|column| !column.is_empty())
                .map_or(0, |i| i + 1),
        );
        Ok(Self { entries })
    }
}

fn group_by_degree(shifts: &[u64]) -> BTreeMap<u64, Vec<usize>> {
    let mut blocks: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (index, &degree) in shifts.iter().enumerate() {
        blocks.entry(degree).or_default().push(index);
    }
    blocks
}

fn subtract_rank(
    column: &mut BTreeMap<u64, usize>,
    degree: u64,
    rank: usize,
) -> Result<(), CommutativeAlgebraError> {
    let value = column
        .get_mut(&degree)
        .expect("adjacent degree blocks are present");
    *value = value
        .checked_sub(rank)
        .ok_or(CommutativeAlgebraError::Invariant(
            "constant differential ranks exceed free rank",
        ))?;
    Ok(())
}

fn constant_rank(
    matrix: &[Vec<Polynomial>],
    rows: &[usize],
    columns: &[usize],
    work: &mut Work,
) -> Result<usize, CommutativeAlgebraError> {
    work.charge(rows.len().saturating_mul(columns.len()))?;
    let mut block: Vec<Vec<BigRational>> = rows
        .iter()
        .map(|&row| {
            columns
                .iter()
                .map(|&column| {
                    // Within one homogeneous degree block, nonzero entries are constants.
                    matrix[column][row]
                        .terms()
                        .next()
                        .map_or_else(BigRational::zero, |(_, c)| c.clone())
                })
                .collect()
        })
        .collect();
    let mut rank = 0;
    for j in 0..columns.len() {
        work.charge(block.len() - rank)?;
        let Some(pivot) = (rank..block.len()).find(|&i| !block[i][j].is_zero()) else {
            continue;
        };
        block.swap(rank, pivot);
        let (pivots, tail) = block.split_at_mut(rank + 1);
        let pivot = &pivots[rank][j..];
        for row in tail.iter_mut().filter(|row| !row[j].is_zero()) {
            work.charge(pivot.len())?;
            let factor = &row[j] / &pivot[0];
            for (entry, coefficient) in row[j..].iter_mut().zip(pivot) {
                *entry -= &factor * coefficient;
            }
        }
        rank += 1;
    }
    Ok(rank)
}
