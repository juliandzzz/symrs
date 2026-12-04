//! Exact algebraic, electrical, and spectral invariants of undirected multigraphs.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{RationalFunction, RationalFunctionMatrix};

use crate::{TcsError, TcsLimits};

mod electrical;
mod graph_polynomials;
mod ihara;
mod ramanujan;

pub use electrical::ResistanceCertificate;
pub use graph_polynomials::*;
pub use ramanujan::RamanujanCertificate;

/// An edge list on vertices `0..order` with exact rational weights.
/// Parallel edges, loops, and zero-weight edges retain their identities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightedGraph {
    order: usize,
    edges: Vec<(usize, usize, BigRational)>,
}

impl WeightedGraph {
    /// Constructs a graph, retaining the supplied order and orientation of the edges.
    /// Edges are interpreted as undirected, and weights may be signed.
    ///
    /// # Errors
    /// Returns [`TcsError::InvalidInput`] for an out-of-range endpoint or a zero
    /// denominator in a raw rational weight.
    pub fn new(
        order: usize,
        mut edges: Vec<(usize, usize, BigRational)>,
    ) -> Result<Self, TcsError> {
        for (u, v, weight) in &mut edges {
            if *u >= order || *v >= order {
                return Err(TcsError::InvalidInput("edge endpoint out of range"));
            }
            if weight.denom().is_zero() {
                return Err(TcsError::InvalidInput("edge weight has a zero denominator"));
            }
            let (numerator, denominator) = std::mem::take(weight).into_raw();
            *weight = BigRational::new(numerator, denominator);
        }
        Ok(Self { order, edges })
    }

    /// Number of vertices, including isolated vertices.
    pub fn order(&self) -> usize {
        self.order
    }

    /// The individual undirected edges in input order.
    pub fn edges(&self) -> &[(usize, usize, BigRational)] {
        &self.edges
    }

    /// Weighted adjacency matrix. A loop of weight `w` contributes `2w` on the diagonal.
    ///
    /// # Errors
    /// Returns [`TcsError::LimitExceeded`] if the matrix or its construction exceeds the limits.
    pub fn adjacency(&self, limits: TcsLimits) -> Result<Vec<Vec<BigRational>>, TcsError> {
        self.require_square_matrix(self.order, limits)?;
        require_graph_work(
            limits,
            &[self.order.checked_pow(2), self.edges.len().checked_mul(2)],
        )?;
        Ok(self.build_adjacency())
    }

    /// Weighted degrees (the adjacency row sums), counting each loop twice.
    ///
    /// # Errors
    /// Returns [`TcsError::LimitExceeded`] if the vector or its construction exceeds the limits.
    pub fn degrees(&self, limits: TcsLimits) -> Result<Vec<BigRational>, TcsError> {
        limits.require_states(self.order)?;
        require_graph_work(limits, &[Some(self.order), self.edges.len().checked_mul(2)])?;
        Ok(self.build_degrees())
    }

    /// Diagonal matrix of the weighted degrees, counting each loop twice.
    ///
    /// # Errors
    /// Returns [`TcsError::LimitExceeded`] if the matrix or its construction exceeds the limits.
    pub fn degree_matrix(&self, limits: TcsLimits) -> Result<Vec<Vec<BigRational>>, TcsError> {
        self.require_square_matrix(self.order, limits)?;
        require_graph_work(
            limits,
            &[
                self.order.checked_pow(2),
                Some(self.order),
                self.edges.len().checked_mul(2),
            ],
        )?;
        let mut matrix = zero_square(self.order);
        for (i, degree) in self.build_degrees().into_iter().enumerate() {
            matrix[i][i] = degree;
        }
        Ok(matrix)
    }

    /// Combinatorial Laplacian `D − A`. The contributions of loops cancel.
    ///
    /// # Errors
    /// Returns [`TcsError::LimitExceeded`] if the matrix or its construction exceeds the limits.
    pub fn laplacian(&self, limits: TcsLimits) -> Result<Vec<Vec<BigRational>>, TcsError> {
        self.require_square_matrix(self.order, limits)?;
        require_graph_work(
            limits,
            &[self.order.checked_pow(2), self.edges.len().checked_mul(4)],
        )?;
        Ok(self.laplacian_minor(self.order, Some))
    }

    /// Sum over spanning trees of the product of their edge weights, via a
    /// Laplacian cofactor and fraction-free Bareiss elimination.
    ///
    /// The empty graph has zero spanning trees. The one-vertex graph has one,
    /// given by the empty product; loops never enter a spanning tree.
    ///
    /// # Errors
    /// Returns an error if the cofactor exceeds the limits or exact elimination fails.
    pub fn spanning_tree_weight(&self, limits: TcsLimits) -> Result<BigRational, TcsError> {
        if self.order <= 1 {
            return Ok(BigRational::from_integer(self.order.into()));
        }
        let size = self.order - 1;
        self.require_square_matrix(size, limits)?;
        require_graph_work(
            limits,
            &[
                size.checked_pow(2),
                size.checked_pow(3),
                self.edges.len().checked_mul(4),
            ],
        )?;
        rational_matrix(self.laplacian_minor(size, |v| (v < size).then_some(v)))?
            .determinant()
            .map_err(|_| EXACT_MATRIX_FAILURE)?
            .as_rational()
            .ok_or(EXACT_MATRIX_FAILURE)
    }

    fn build_adjacency(&self) -> Vec<Vec<BigRational>> {
        let mut matrix = zero_square(self.order);
        for (u, v, w) in &self.edges {
            matrix[*u][*v] += w;
            matrix[*v][*u] += w;
        }
        matrix
    }

    fn build_degrees(&self) -> Vec<BigRational> {
        let mut degrees = vec![BigRational::zero(); self.order];
        for (u, v, w) in &self.edges {
            degrees[*u] += w;
            degrees[*v] += w;
        }
        degrees
    }

    fn laplacian_minor(
        &self,
        size: usize,
        local: impl Fn(usize) -> Option<usize>,
    ) -> Vec<Vec<BigRational>> {
        let mut matrix = zero_square(size);
        for (u, v, w) in &self.edges {
            if u == v {
                continue;
            }
            let (i, j) = (local(*u), local(*v));
            if let Some(i) = i {
                matrix[i][i] += w;
            }
            if let Some(j) = j {
                matrix[j][j] += w;
            }
            if let (Some(i), Some(j)) = (i, j) {
                matrix[i][j] -= w;
                matrix[j][i] -= w;
            }
        }
        matrix
    }

    fn require_square_matrix(&self, size: usize, limits: TcsLimits) -> Result<(), TcsError> {
        limits.require_states(self.order)?;
        limits.require_matrix(size, size)
    }

    fn require_unit_weights(&self) -> Result<(), TcsError> {
        if self.edges.iter().any(|(_, _, w)| !w.is_one()) {
            return Err(TcsError::Unsupported(
                "spectral invariant requires unit edge weights",
            ));
        }
        Ok(())
    }

    fn component_work(&self, limits: TcsLimits) -> Result<usize, TcsError> {
        let arcs = checked_size(self.edges.len().checked_mul(2))?;
        limits.require_states(self.order.max(arcs))?;
        let work = checked_size(
            self.order
                .checked_mul(4)
                .and_then(|n| n.checked_add(arcs.checked_mul(3)?)),
        )?;
        limits.require_work(work)?;
        Ok(work)
    }

    fn color_positive_component(&self, start: usize) -> ColoredComponent {
        let mut neighbors = vec![Vec::new(); self.order];
        for (u, v, w) in &self.edges {
            if !w.is_zero() {
                neighbors[*u].push(*v);
                neighbors[*v].push(*u);
            }
        }
        let mut colors = vec![None; self.order];
        colors[start] = Some(false);
        let mut stack = vec![(start, false)];
        let mut bipartite = true;
        while let Some((u, color)) = stack.pop() {
            for &v in &neighbors[u] {
                match colors[v] {
                    Some(neighbor) => bipartite &= color != neighbor,
                    None => {
                        colors[v] = Some(!color);
                        stack.push((v, !color));
                    }
                }
            }
        }
        ColoredComponent { colors, bipartite }
    }
}

struct ColoredComponent {
    colors: Vec<Option<bool>>,
    bipartite: bool,
}

const EXACT_MATRIX_FAILURE: TcsError =
    TcsError::Unsupported("exact graph matrix computation failed");

fn rational_matrix(matrix: Vec<Vec<BigRational>>) -> Result<RationalFunctionMatrix, TcsError> {
    RationalFunctionMatrix::from_rows(
        matrix
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(RationalFunction::from_rational)
                    .collect()
            })
            .collect(),
    )
    .map_err(|_| EXACT_MATRIX_FAILURE)
}

fn zero_square(size: usize) -> Vec<Vec<BigRational>> {
    vec![vec![BigRational::zero(); size]; size]
}

fn require_graph_work(limits: TcsLimits, terms: &[Option<usize>]) -> Result<(), TcsError> {
    let work = terms
        .iter()
        .try_fold(0usize, |total, &term| total.checked_add(term?));
    limits.require_work(checked_size(work)?)
}

fn checked_size(size: Option<usize>) -> Result<usize, TcsError> {
    size.ok_or(TcsError::LimitExceeded("graph size or work overflow"))
}

#[cfg(test)]
mod tests;
