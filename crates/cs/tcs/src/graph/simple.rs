//! Validated finite simple undirected graphs on a numbered vertex set.

use std::alloc::Layout;

use crate::{Result, TcsError, TcsLimits};

/// A simple undirected graph on `0..order`, including any isolated vertices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UndirectedGraph {
    adjacency: Vec<Vec<usize>>,
    edges: Vec<(usize, usize)>,
}

impl UndirectedGraph {
    /// Constructs a graph, rejecting out-of-range endpoints, loops and repeated edges.
    pub fn new(order: usize, edges: &[(usize, usize)], limits: TcsLimits) -> Result<Self> {
        limits.require_states(order)?;
        limits.require_states(edges.len())?;
        Layout::array::<Vec<usize>>(order)
            .map_err(|_| TcsError::LimitExceeded("simple graph adjacency allocation"))?;
        let work = edges
            .len()
            .checked_mul(edges.len().max(1).ilog2() as usize + 3)
            .and_then(|edge_work| order.checked_add(edge_work))
            .ok_or(TcsError::LimitExceeded("simple graph construction work"))?;
        limits.require_work(work)?;
        let mut canonical = Vec::with_capacity(edges.len());
        for &(u, v) in edges {
            if u >= order || v >= order || u == v {
                return Err(TcsError::InvalidInput(
                    "simple graph edge has invalid endpoints",
                ));
            }
            canonical.push((u.min(v), u.max(v)));
        }
        canonical.sort_unstable();
        if canonical.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(TcsError::InvalidInput("simple graph edges must be unique"));
        }
        let mut adjacency = vec![Vec::new(); order];
        for &(u, v) in &canonical {
            adjacency[u].push(v);
            adjacency[v].push(u);
        }
        Ok(Self {
            adjacency,
            edges: canonical,
        })
    }

    /// Number of vertices.
    pub fn order(&self) -> usize {
        self.adjacency.len()
    }

    /// Edges in lexicographic order, each stored with its smaller endpoint first.
    pub fn edges(&self) -> &[(usize, usize)] {
        &self.edges
    }

    /// Neighbors in ascending order, or `None` for an out-of-range vertex.
    pub fn neighbors(&self, vertex: usize) -> Option<&[usize]> {
        self.adjacency.get(vertex).map(Vec::as_slice)
    }

    /// Whether the two vertices are adjacent.
    pub fn has_edge(&self, u: usize, v: usize) -> bool {
        self.neighbors(u)
            .is_some_and(|neighbors| neighbors.binary_search(&v).is_ok())
    }
}

pub(super) fn inverse_permutation(order: usize, permutation: &[usize]) -> Option<Vec<usize>> {
    if permutation.len() != order {
        return None;
    }
    let mut inverse = vec![usize::MAX; order];
    for (index, &vertex) in permutation.iter().enumerate() {
        let position = inverse.get_mut(vertex)?;
        if *position != usize::MAX {
            return None;
        }
        *position = index;
    }
    Some(inverse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_graph_normalizes_edges_and_rejects_malformed_input() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(5, &[(3, 1), (2, 1), (3, 0), (3, 2)], limits).unwrap();
        assert_eq!(graph.edges(), &[(0, 3), (1, 2), (1, 3), (2, 3)]);
        assert_eq!(graph.neighbors(3), Some([0, 1, 2].as_slice()));
        assert_eq!(graph.neighbors(4), Some([].as_slice()));
        assert_eq!(graph.neighbors(5), None);
        assert_eq!(UndirectedGraph::new(0, &[], limits).unwrap().order(), 0);
        for edges in [&[(0, 2)][..], &[(0, 0)], &[(0, 1), (1, 0)]] {
            assert!(matches!(
                UndirectedGraph::new(2, edges, limits),
                Err(TcsError::InvalidInput(_))
            ));
        }
        assert!(matches!(
            UndirectedGraph::new(2, &[], limits.with_max_states(1)),
            Err(TcsError::LimitExceeded(_))
        ));
        let limits = limits.with_max_states(usize::MAX);
        assert!(matches!(
            UndirectedGraph::new(usize::MAX, &[], limits),
            Err(TcsError::LimitExceeded("simple graph adjacency allocation"))
        ));
    }
}
