//! Deterministic distance-two bipartite and symmetric star colorings.

use std::collections::BTreeMap;

use thiserror::Error;

mod pattern;

pub use pattern::{MAX_DIMENSION, MAX_NONZEROS, SparsityError, SparsityPattern};

/// Maximum charged combinatorial and expression work per public sparse operation.
pub const MAX_WORK: usize = 8_000_000;

/// A deterministic zero-based assignment with no unused colors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Coloring {
    colors: Vec<usize>,
    count: usize,
}

impl Coloring {
    /// Color of each vertex, in input order.
    pub fn colors(&self) -> &[usize] {
        &self.colors
    }

    /// Number of colors used.
    pub fn color_count(&self) -> usize {
        self.count
    }
}

/// A sparse operation exceeded its work budget.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[error("sparse operation exceeded {MAX_WORK} work units")]
pub struct WorkLimit;

/// A symmetric coloring could not be constructed.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum StarColoringError {
    #[error("star coloring requires a symmetric sparsity pattern")]
    NotSymmetric,
    #[error(transparent)]
    Budget(#[from] WorkLimit),
}

impl SparsityPattern {
    /// Colors columns so that every row has at most one entry per color.
    ///
    /// # Errors
    /// Returns a work-limit error if the conflict search exceeds the budget.
    pub fn color_columns(&self) -> Result<Coloring, WorkLimit> {
        self.color_columns_with_budget(&mut WorkBudget::new())
    }

    /// Colors the off-diagonal graph properly with no bichromatic four-vertex path.
    ///
    /// # Errors
    /// Returns an error for asymmetric patterns or exhausted work.
    pub fn star_color(&self) -> Result<Coloring, StarColoringError> {
        if self.rows() != self.cols() || *self != self.transpose() {
            return Err(StarColoringError::NotSymmetric);
        }
        Ok(self.star_color_symmetric(&mut WorkBudget::new())?)
    }

    pub(super) fn color_columns_with_budget(
        &self,
        work: &mut WorkBudget,
    ) -> Result<Coloring, WorkLimit> {
        work.charge(self.rows() + self.cols() + self.column_indices().len())?;
        let transpose = self.transpose();
        greedy(self.cols(), work, |vertex, colors, forbidden, work| {
            for &row in transpose.row(vertex) {
                let columns = self.row(row);
                work.charge(columns.len())?;
                for &column in columns {
                    if colors[column] != UNCOLORED {
                        forbidden[colors[column]] = vertex;
                    }
                }
            }
            Ok(())
        })
    }

    // The AD Hessian pattern is symmetric by construction.
    pub(super) fn star_color_symmetric(
        &self,
        work: &mut WorkBudget,
    ) -> Result<Coloring, WorkLimit> {
        greedy(self.rows(), work, |vertex, colors, forbidden, work| {
            let mut counts = BTreeMap::<usize, usize>::new();
            work.charge(self.row(vertex).len())?;
            for &a in self.row(vertex) {
                let color_a = colors[a];
                if color_a != UNCOLORED {
                    forbidden[color_a] = vertex;
                    *counts.entry(color_a).or_default() += 1;
                }
            }
            for &a in self.row(vertex) {
                let color_a = colors[a];
                if color_a == UNCOLORED {
                    continue;
                }
                work.charge(self.row(a).len())?;
                for &b in self.row(a) {
                    let color_b = colors[b];
                    if b == a || color_b == UNCOLORED {
                        continue;
                    }
                    // New vertex is interior (c–a–v–a') or an endpoint (v–a–b–c).
                    if counts[&color_a] > 1 {
                        forbidden[color_b] = vertex;
                    } else if forbidden[color_b] != vertex {
                        for &c in self.row(b) {
                            work.charge(1)?;
                            if c != a && colors[c] == color_a {
                                forbidden[color_b] = vertex;
                                break;
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    }
}

/// Colors columns so that every row has at most one entry per color.
///
/// # Errors
/// Returns a work-limit error if the conflict search exceeds the budget.
pub fn color_columns(pattern: &SparsityPattern) -> Result<Coloring, WorkLimit> {
    pattern.color_columns()
}

/// Colors rows so that every column has at most one entry per color.
///
/// # Errors
/// Returns a work-limit error if the conflict search exceeds the budget.
pub fn color_rows(pattern: &SparsityPattern) -> Result<Coloring, WorkLimit> {
    pattern.transpose().color_columns()
}

/// Colors the off-diagonal graph properly with no bichromatic four-vertex path.
/// Diagonals do not create adjacency edges.
///
/// # Errors
/// Returns an error for asymmetric patterns or exhausted work.
pub fn star_color_hessian(pattern: &SparsityPattern) -> Result<Coloring, StarColoringError> {
    pattern.star_color()
}

const UNCOLORED: usize = usize::MAX;

fn greedy(
    vertices: usize,
    work: &mut WorkBudget,
    mut forbid: impl FnMut(usize, &[usize], &mut [usize], &mut WorkBudget) -> Result<(), WorkLimit>,
) -> Result<Coloring, WorkLimit> {
    work.charge(vertices)?;
    let mut colors = vec![UNCOLORED; vertices];
    let mut forbidden = vec![UNCOLORED; vertices];
    let mut count = 0;
    for vertex in 0..vertices {
        forbid(vertex, &colors, &mut forbidden, work)?;
        let mut color = 0;
        while forbidden[color] == vertex {
            work.charge(1)?;
            color += 1;
        }
        colors[vertex] = color;
        count = count.max(color + 1);
    }
    Ok(Coloring { colors, count })
}

pub(super) struct WorkBudget {
    remaining: usize,
}

impl WorkBudget {
    pub(super) fn new() -> Self {
        Self {
            remaining: MAX_WORK,
        }
    }

    pub(super) fn charge(&mut self, units: usize) -> Result<(), WorkLimit> {
        self.remaining = self.remaining.checked_sub(units).ok_or(WorkLimit)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
