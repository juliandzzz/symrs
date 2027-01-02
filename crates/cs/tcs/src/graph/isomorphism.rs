//! Exact canonical labeling by equitable refinement and individualization.

use super::UndirectedGraph;
use super::simple::inverse_permutation;
use crate::{Result, TcsError, TcsLimits};
use symrs::math::combinatorics::canonical::ColorPartition;
use symrs_core::WorkGuard;

/// An isomorphism-invariant sorted edge list and a labeling that realizes it.
/// Automorphisms can give several vertex orders with the same canonical code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalLabeling {
    vertex_order: Vec<usize>,
    canonical_edges: Vec<(usize, usize)>,
}

impl CanonicalLabeling {
    /// Original vertices indexed by their canonical labels.
    #[must_use]
    pub fn vertex_order(&self) -> &[usize] {
        &self.vertex_order
    }

    /// Edges whose endpoints are canonical labels, sorted lexicographically.
    /// The graph order (including isolated vertices) is `vertex_order().len()`.
    #[must_use]
    pub fn canonical_edges(&self) -> &[(usize, usize)] {
        &self.canonical_edges
    }

    /// Verify that the vertex order realizes the encoded graph, without redoing the search.
    pub fn verify(&self, graph: &UndirectedGraph, limits: TcsLimits) -> Result<()> {
        let n = graph.order();
        limits.require_states(n)?;
        let mut work = limits.work_guard();
        work.charge(n)?;
        let labels = inverse_permutation(n, &self.vertex_order).ok_or(
            TcsError::InvalidCertificate("labeling must be a vertex permutation"),
        )?;
        if relabeled_edges(graph, &labels, &mut work)? != self.canonical_edges {
            return Err(TcsError::InvalidCertificate(
                "labeling does not realize the encoded graph",
            ));
        }
        Ok(())
    }
}

/// Return the least edge code among the leaves of an invariant refinement search.
/// The search may be exponential; exceeding a limit never returns a partial code.
pub fn canonical_labeling(graph: &UndirectedGraph, limits: TcsLimits) -> Result<CanonicalLabeling> {
    let mut work = limits.work_guard();
    let mut states = symrs_core::WorkGuard::with_limit(Some(limits.max_states));
    canonical_search(graph, limits, &mut work, &mut states)
}

/// Return a bijection from left vertices to right vertices, or `None` if nonisomorphic.
/// Both searches share a single work budget and a single search-node budget.
pub fn graph_isomorphism(
    left: &UndirectedGraph,
    right: &UndirectedGraph,
    limits: TcsLimits,
) -> Result<Option<Vec<usize>>> {
    let n = left.order();
    if n != right.order() || left.edges().len() != right.edges().len() {
        return Ok(None);
    }
    let mut work = limits.work_guard();
    let mut states = symrs_core::WorkGuard::with_limit(Some(limits.max_states));
    let a = canonical_search(left, limits, &mut work, &mut states)?;
    let b = canonical_search(right, limits, &mut work, &mut states)?;
    if a.canonical_edges != b.canonical_edges {
        return Ok(None);
    }
    work.charge(n)?;
    let mut image = vec![0; n];
    for (u, v) in a.vertex_order.into_iter().zip(b.vertex_order) {
        image[u] = v;
    }
    Ok(Some(image))
}

/// Verify a supplied left-to-right vertex bijection and its preservation of adjacency.
pub fn verify_isomorphism(
    left: &UndirectedGraph,
    right: &UndirectedGraph,
    image: &[usize],
    limits: TcsLimits,
) -> Result<()> {
    let n = left.order();
    if n != right.order() || left.edges().len() != right.edges().len() {
        return Err(TcsError::InvalidCertificate(
            "graphs have unequal orders or edge counts",
        ));
    }
    limits.require_states(n)?;
    let mut work = limits.work_guard();
    work.charge(n)?;
    inverse_permutation(n, image).ok_or(TcsError::InvalidCertificate(
        "isomorphism must be a vertex bijection",
    ))?;
    let lookup = bit_length(n);
    for &(u, v) in left.edges() {
        work.charge(lookup)?;
        if !right.has_edge(image[u], image[v]) {
            return Err(TcsError::InvalidCertificate(
                "isomorphism maps an edge to a nonedge",
            ));
        }
    }
    Ok(())
}

fn canonical_search(
    graph: &UndirectedGraph,
    limits: TcsLimits,
    work: &mut WorkGuard,
    states: &mut WorkGuard,
) -> Result<CanonicalLabeling> {
    let n = graph.order();
    limits.require_states(n)?;
    limits.require_matrix(n, n)?;
    let (canonical_edges, vertex_order, _) = ColorPartition::new(std::iter::repeat_n((), n))
        .canonical(
            work,
            |work| {
                work.charge(n)?;
                states
                    .tick()
                    .map_err(|error| TcsError::budget(error, "states"))
            },
            |work, colors, cells| profiles(graph, colors, cells, work),
            |work, u, v| twins(graph, u, v, work),
            |work, _, labels| {
                work.charge(n)?;
                relabeled_edges(graph, labels, work)
            },
        )?;
    Ok(CanonicalLabeling {
        vertex_order,
        canonical_edges,
    })
}

fn profiles(
    graph: &UndirectedGraph,
    colors: &[usize],
    cells: &[Vec<usize>],
    work: &mut WorkGuard,
) -> Result<Vec<Vec<usize>>> {
    let n = graph.order();
    let width = cells.len();
    let entries = n
        .checked_mul(width)
        .ok_or(TcsError::LimitExceeded("refinement matrix allocation"))?;
    std::alloc::Layout::array::<usize>(entries)
        .map_err(|_| TcsError::LimitExceeded("refinement matrix allocation"))?;
    work.charge(entries)?;
    work.charge(graph.edges().len())?;
    let mut counts = vec![vec![0usize; width]; n];
    for &(u, v) in graph.edges() {
        counts[u][colors[v]] += 1;
        counts[v][colors[u]] += 1;
    }
    for cell in cells.iter().filter(|cell| cell.len() > 1) {
        let sort_work = (cell.len() * width)
            .checked_mul(bit_length(cell.len()) + 1)
            .ok_or(TcsError::LimitExceeded("operations"))?;
        work.charge(sort_work)?;
    }
    Ok(counts)
}

fn twins(graph: &UndirectedGraph, u: usize, v: usize, work: &mut WorkGuard) -> Result<bool> {
    let left = graph
        .neighbors(u)
        .expect("partition contains only vertices");
    let right = graph
        .neighbors(v)
        .expect("partition contains only vertices");
    work.charge(1)?;
    if left.len() != right.len() {
        return Ok(false);
    }
    work.charge(left.len())?;
    Ok(left
        .iter()
        .filter(|&&w| w != v)
        .eq(right.iter().filter(|&&w| w != u)))
}

fn relabeled_edges(
    graph: &UndirectedGraph,
    labels: &[usize],
    work: &mut WorkGuard,
) -> Result<Vec<(usize, usize)>> {
    let m = graph.edges().len();
    let sort_work = m
        .checked_mul(bit_length(m) + 1)
        .ok_or(TcsError::LimitExceeded("operations"))?;
    work.charge(sort_work)?;
    let mut edges: Vec<_> = graph
        .edges()
        .iter()
        .map(|&(u, v)| (labels[u].min(labels[v]), labels[u].max(labels[v])))
        .collect();
    edges.sort_unstable();
    Ok(edges)
}

fn bit_length(value: usize) -> usize {
    (usize::BITS - value.leading_zeros()) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_graph_relabeling_has_the_same_exact_code_and_a_witness() {
        let limits = TcsLimits::default();
        let edges: Vec<_> = (0usize..8)
            .flat_map(|u| (0..3).map(move |d| (u, u ^ (1 << d))))
            .filter(|&(u, v)| u < v)
            .collect();
        let perm = [4, 1, 7, 3, 0, 6, 2, 5];
        let relabeled: Vec<_> = edges.iter().map(|&(u, v)| (perm[u], perm[v])).collect();
        let a = UndirectedGraph::new(8, &edges, limits).unwrap();
        let b = UndirectedGraph::new(8, &relabeled, limits).unwrap();
        let ca = canonical_labeling(&a, limits).unwrap();
        let cb = canonical_labeling(&b, limits).unwrap();
        assert_eq!(ca.canonical_edges(), cb.canonical_edges());
        ca.verify(&a, limits).unwrap();
        cb.verify(&b, limits).unwrap();
        let image = graph_isomorphism(&a, &b, limits).unwrap().unwrap();
        verify_isomorphism(&a, &b, &image, limits).unwrap();
    }

    #[test]
    fn distinguishes_cubic_graphs_with_the_same_order_and_degree_sequence() {
        let limits = TcsLimits::default();
        let prism = UndirectedGraph::new(
            6,
            &[
                (0, 1),
                (1, 2),
                (2, 0),
                (3, 4),
                (4, 5),
                (5, 3),
                (0, 3),
                (1, 4),
                (2, 5),
            ],
            limits,
        )
        .unwrap();
        let bipartite = UndirectedGraph::new(
            6,
            &[
                (0, 3),
                (0, 4),
                (0, 5),
                (1, 3),
                (1, 4),
                (1, 5),
                (2, 3),
                (2, 4),
                (2, 5),
            ],
            limits,
        )
        .unwrap();
        assert_eq!(graph_isomorphism(&prism, &bipartite, limits).unwrap(), None);
        let invalid = [[0, 1, 2, 3, 4, 6], [0, 1, 2, 3, 4, 4], [0, 1, 2, 3, 4, 5]];
        for image in invalid {
            assert!(matches!(
                verify_isomorphism(&prism, &bipartite, &image, limits),
                Err(TcsError::InvalidCertificate(_))
            ));
        }
        for limits in [
            limits.with_max_states(6),
            limits.with_max_work(1),
            limits.with_max_matrix_entries(35),
        ] {
            assert!(matches!(
                graph_isomorphism(&prism, &bipartite, limits),
                Err(TcsError::LimitExceeded(_))
            ));
        }
    }

    #[test]
    fn empty_graph_and_isolated_vertices_keep_their_orders() {
        let limits = TcsLimits::default();
        let empty = UndirectedGraph::new(0, &[], limits).unwrap();
        let isolates = UndirectedGraph::new(10, &[], limits).unwrap();
        assert_eq!(
            graph_isomorphism(&empty, &empty, limits).unwrap(),
            Some(vec![])
        );
        assert_eq!(graph_isomorphism(&empty, &isolates, limits).unwrap(), None);
        let code = canonical_labeling(&isolates, limits).unwrap();
        assert_eq!(code.vertex_order().len(), 10);
        assert!(code.canonical_edges().is_empty());
        code.verify(&isolates, limits).unwrap();
    }
}
