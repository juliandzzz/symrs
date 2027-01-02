//! Forman acyclic matchings and their signed integral Morse complexes.

mod hasse;

use std::convert::Infallible;
use std::ops::Range;

use num_bigint::BigInt;
use num_traits::Zero;
use symrs_algebra::linear::{DenseMatrix, RingContext};
use symrs_core::check_cancelled;

use crate::complex::{CellularChains, SimplicialComplex};
use crate::matrix::{checked_entry_count, matrix};
use crate::{Result, TopologyError};

use self::hasse::HasseGraph;

/// A simplex by dimension and index in [`SimplicialComplex::simplices`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cell {
    /// The dimension of this simplex.
    pub degree: usize,
    /// The zero-based position in its degree.
    pub index: usize,
}

/// A verified matching on the codimension-one incidences of a simplicial complex.
#[derive(Clone, Debug)]
pub struct MorseMatching {
    pairs: Vec<(Cell, Cell)>,
    critical: Vec<Vec<Cell>>,
    gradient: HasseGraph,
    order: Vec<usize>,
}

impl MorseMatching {
    /// Check lower–upper pairs in the orientation with matched incidences reversed.
    ///
    /// # Errors
    /// Returns an error for an out-of-range cell, a repeated cell, a pair that is
    /// not a codimension-one incidence, or a directed cycle in the resulting graph.
    pub fn new(
        complex: &SimplicialComplex,
        pairs: impl IntoIterator<Item = (Cell, Cell)>,
    ) -> Result<Self> {
        Self::orient(
            HasseGraph::from_complex(complex)?,
            pairs.into_iter().collect(),
        )
    }

    /// Greedily match unused incidences in cell order, skipping any reversal that forms a cycle.
    ///
    /// # Errors
    /// Returns an error if the cell count exceeds the supported index range.
    pub fn greedy(complex: &SimplicialComplex) -> Result<Self> {
        let mut graph = HasseGraph::from_complex(complex)?;
        let (pairs, matched) = graph.greedy();
        Self::finish(graph, pairs, &matched)
    }

    /// Pair an active cell with its unique active facet, removing a cell with no
    /// active facets as critical only when no such pair remains.
    ///
    /// # Errors
    /// Returns an error if the cell count exceeds the supported index range.
    pub fn coreduction(complex: &SimplicialComplex) -> Result<Self> {
        let graph = HasseGraph::from_complex(complex)?;
        let pairs = graph.coreduction()?;
        Self::orient(graph, pairs)
    }

    /// Matched cells, with the lower cell first in every pair.
    #[must_use]
    pub fn pairs(&self) -> &[(Cell, Cell)] {
        &self.pairs
    }

    /// Unmatched cells in the original simplex order; an absent degree is empty.
    #[must_use]
    pub fn critical_cells(&self, degree: usize) -> &[Cell] {
        self.critical.get(degree).map_or(&[], Vec::as_slice)
    }

    /// Build the exact chain complex on the critical cells.
    ///
    /// A boundary entry sums products of incidence weights along paths in the
    /// two adjacent degrees. A reversed incidence has weight minus the inverse
    /// of its original weight (a unit in `ℤ`).
    /// A topological order makes each matched block triangular with unit pivots.
    /// Canceling those pivots splits off contractible two-term summands. The
    /// resulting Schur complements are the path sums above, so the Morse
    /// complex is chain-homotopy equivalent to the original.
    ///
    /// # Errors
    /// Returns an error if the output matrix sizes are not representable.
    pub fn morse_complex(&self) -> Result<CellularChains> {
        let counts = self.critical.iter().map(Vec::len).collect();
        let boundaries = (1..self.critical.len())
            .map(|degree| self.differential(degree))
            .collect::<Result<_>>()?;
        CellularChains::new(counts, boundaries)
    }

    /// Pull back along the chain projection: paths from a simplex to a critical
    /// cell of the same degree can only alternate with the degree above.
    pub(crate) fn lift_cochains<S: Clone>(
        &self,
        degree: usize,
        basis: &DenseMatrix<S>,
        ring: &impl RingContext<S, Error = Infallible>,
    ) -> Result<DenseMatrix<S>> {
        let cells = self.gradient.degree_range(degree);
        let top = (degree + 1).min(self.gradient.degrees() - 1);
        let window = cells.start..self.gradient.degree_range(top).end;
        let mut lifted = matrix(cells.len(), basis.cols(), |_, _| ring.zero())?;
        for col in 0..basis.cols() {
            let seeds = self
                .critical_cells(degree)
                .iter()
                .enumerate()
                .map(|(row, cell)| (cells.start + cell.index, basis[(row, col)].clone()));
            let weights = self.pullback(ring, window.clone(), seeds)?;
            for (row, value) in weights.into_iter().take(cells.len()).enumerate() {
                lifted[(row, col)] = value;
            }
        }
        Ok(lifted)
    }

    /// Pull back along the chain inclusion: paths starting at a critical cell
    /// and ending in its degree alternate with the degree below.
    pub(crate) fn restrict_cochain<S: Clone>(
        &self,
        degree: usize,
        cochain: impl Iterator<Item = S>,
        ring: &impl RingContext<S, Error = Infallible>,
    ) -> Result<Vec<S>> {
        let cells = self.gradient.degree_range(degree);
        let start = self.gradient.degree_range(degree.saturating_sub(1)).start;
        let mut weights = self.pullback(ring, start..cells.end, cells.clone().zip(cochain))?;
        Ok(self
            .critical_cells(degree)
            .iter()
            .map(|cell| {
                std::mem::replace(&mut weights[cells.start - start + cell.index], ring.zero())
            })
            .collect())
    }

    fn orient(mut graph: HasseGraph, pairs: Vec<(Cell, Cell)>) -> Result<Self> {
        let mut matched = vec![false; graph.len()];
        for &(lower, upper) in &pairs {
            check_cancelled()?;
            let low = graph.id(lower)?;
            let high = graph.id(upper)?;
            if matched[low] || matched[high] || !graph.reverse(high, low) {
                return Err(TopologyError::InvalidMorsePair);
            }
            matched[low] = true;
            matched[high] = true;
        }
        Self::finish(graph, pairs, &matched)
    }

    fn finish(graph: HasseGraph, pairs: Vec<(Cell, Cell)>, matched: &[bool]) -> Result<Self> {
        let order = graph.topological_order()?;
        let critical = (0..graph.degrees())
            .map(|degree| {
                graph
                    .degree_range(degree)
                    .enumerate()
                    .filter(|&(_, id)| !matched[id])
                    .map(|(index, _)| Cell { degree, index })
                    .collect()
            })
            .collect();
        Ok(Self {
            pairs,
            critical,
            gradient: graph,
            order,
        })
    }

    fn differential(&self, degree: usize) -> Result<DenseMatrix<BigInt>> {
        let source = self.critical_cells(degree);
        let target = self.critical_cells(degree - 1);
        let mut boundary = matrix(target.len(), source.len(), |_, _| BigInt::zero())?;
        if source.is_empty() || target.is_empty() {
            return Ok(boundary);
        }

        let lower = self.gradient.degree_range(degree - 1);
        let upper = self.gradient.degree_range(degree);
        let window = lower.start..upper.end;
        let mut target_rows = vec![None; lower.len()];
        for (row, cell) in target.iter().enumerate() {
            target_rows[cell.index] = Some(row);
        }
        let order: Vec<_> = self
            .order
            .iter()
            .copied()
            .filter(|id| window.contains(id))
            .collect();
        let mut weights = vec![BigInt::zero(); checked_entry_count::<BigInt>(window.len(), 1)?];
        for (col, cell) in source.iter().enumerate() {
            weights[lower.len() + cell.index] = 1.into();
            for &id in &order {
                check_cancelled()?;
                let weight = std::mem::take(&mut weights[id - window.start]);
                if weight.is_zero() {
                    continue;
                }
                if lower.contains(&id)
                    && let Some(row) = target_rows[id - lower.start]
                {
                    boundary[(row, col)] = weight;
                    continue;
                }
                for arrow in self
                    .gradient
                    .arrows(id)
                    .iter()
                    .filter(|arrow| window.contains(&arrow.target))
                {
                    let next = &mut weights[arrow.target - window.start];
                    if arrow.negative {
                        *next -= &weight;
                    } else {
                        *next += &weight;
                    }
                }
            }
        }
        Ok(boundary)
    }

    // In reverse topological order each successor already holds its full signed
    // path sum. Seeding the endpoints also counts paths of length zero.
    fn pullback<S: Clone>(
        &self,
        ring: &impl RingContext<S, Error = Infallible>,
        window: Range<usize>,
        seeds: impl IntoIterator<Item = (usize, S)>,
    ) -> Result<Vec<S>> {
        let mut weights = vec![ring.zero(); checked_entry_count::<S>(window.len(), 1)?];
        for (id, value) in seeds {
            check_cancelled()?;
            weights[id - window.start] = value;
        }
        for &id in self.order.iter().rev().filter(|id| window.contains(id)) {
            check_cancelled()?;
            let index = id - window.start;
            for arrow in self.gradient.arrows(id) {
                if !window.contains(&arrow.target) {
                    continue;
                }
                let value = &weights[arrow.target - window.start];
                let Ok(is_zero) = ring.try_is_zero(value);
                if is_zero {
                    continue;
                }
                let Ok(sum) = if arrow.negative {
                    ring.sub(&weights[index], value)
                } else {
                    ring.add(&weights[index], value)
                };
                weights[index] = sum;
            }
        }
        Ok(weights)
    }
}

#[cfg(test)]
mod tests;
