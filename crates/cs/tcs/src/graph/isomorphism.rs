//! Exact canonical labeling by equitable refinement and individualization.

use super::simple::inverse_permutation;
use super::{UndirectedGraph, spend_work};
use crate::{Result, TcsError, TcsLimits};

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
    pub fn verify(&self, graph: &UndirectedGraph, mut limits: TcsLimits) -> Result<()> {
        let n = graph.order();
        limits.require_states(n)?;
        spend_work(&mut limits, n)?;
        let labels = inverse_permutation(n, &self.vertex_order).ok_or(
            TcsError::InvalidCertificate("labeling must be a vertex permutation"),
        )?;
        if relabeled_edges(graph, &labels, &mut limits)? != self.canonical_edges {
            return Err(TcsError::InvalidCertificate(
                "labeling does not realize the encoded graph",
            ));
        }
        Ok(())
    }
}

/// Return the least edge code among the leaves of an invariant refinement search.
/// The search may be exponential; exceeding a limit never returns a partial code.
pub fn canonical_labeling(
    graph: &UndirectedGraph,
    mut limits: TcsLimits,
) -> Result<CanonicalLabeling> {
    let mut states_left = limits.max_states;
    canonical_search(graph, &mut limits, &mut states_left)
}

/// Return a bijection from left vertices to right vertices, or `None` if nonisomorphic.
/// Both searches share a single work budget and a single search-node budget.
pub fn graph_isomorphism(
    left: &UndirectedGraph,
    right: &UndirectedGraph,
    mut limits: TcsLimits,
) -> Result<Option<Vec<usize>>> {
    let n = left.order();
    if n != right.order() || left.edges().len() != right.edges().len() {
        return Ok(None);
    }
    let mut states_left = limits.max_states;
    let a = canonical_search(left, &mut limits, &mut states_left)?;
    let b = canonical_search(right, &mut limits, &mut states_left)?;
    if a.canonical_edges != b.canonical_edges {
        return Ok(None);
    }
    spend_work(&mut limits, n)?;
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
    mut limits: TcsLimits,
) -> Result<()> {
    let n = left.order();
    if n != right.order() || left.edges().len() != right.edges().len() {
        return Err(TcsError::InvalidCertificate(
            "graphs have unequal orders or edge counts",
        ));
    }
    limits.require_states(n)?;
    spend_work(&mut limits, n)?;
    inverse_permutation(n, image).ok_or(TcsError::InvalidCertificate(
        "isomorphism must be a vertex bijection",
    ))?;
    let lookup = bit_length(n);
    for &(u, v) in left.edges() {
        spend_work(&mut limits, lookup)?;
        if !right.has_edge(image[u], image[v]) {
            return Err(TcsError::InvalidCertificate(
                "isomorphism maps an edge to a nonedge",
            ));
        }
    }
    Ok(())
}

type Partition = Vec<Vec<usize>>;

struct SearchFrame {
    partition: Partition,
    target: usize,
    candidates: std::vec::IntoIter<usize>,
}

fn canonical_search(
    graph: &UndirectedGraph,
    limits: &mut TcsLimits,
    states_left: &mut usize,
) -> Result<CanonicalLabeling> {
    let n = graph.order();
    limits.require_states(n)?;
    limits.require_matrix(n, n)?;
    spend_work(limits, n)?;
    let mut pending = Some(if n == 0 {
        Vec::new()
    } else {
        vec![(0..n).collect()]
    });
    let mut stack: Vec<SearchFrame> = Vec::new();
    let mut best: Option<CanonicalLabeling> = None;
    while let Some(partition) = pending.take() {
        *states_left = states_left
            .checked_sub(1)
            .ok_or(TcsError::LimitExceeded("states"))?;
        let partition = refine(graph, partition, limits)?;
        if let Some(target) = target_cell(&partition) {
            let candidates = branch_vertices(graph, &partition[target], limits)?.into_iter();
            stack.push(SearchFrame {
                partition,
                target,
                candidates,
            });
        } else {
            let candidate = encode_leaf(graph, partition, limits)?;
            if best
                .as_ref()
                .is_none_or(|b| candidate.canonical_edges < b.canonical_edges)
            {
                best = Some(candidate);
            }
        }
        while let Some(frame) = stack.last_mut() {
            if let Some(vertex) = frame.candidates.next() {
                spend_work(limits, n)?;
                let mut split = frame.partition.clone();
                split[frame.target].retain(|&v| v != vertex);
                split.insert(frame.target, vec![vertex]);
                pending = Some(split);
                break;
            }
            stack.pop();
        }
    }
    Ok(best.expect("every finite refinement search has a discrete leaf"))
}

fn refine(
    graph: &UndirectedGraph,
    mut partition: Partition,
    limits: &mut TcsLimits,
) -> Result<Partition> {
    let n = graph.order();
    while partition.len() < n {
        let width = partition.len();
        let entries = n * width;
        std::alloc::Layout::array::<usize>(entries)
            .map_err(|_| TcsError::LimitExceeded("refinement matrix allocation"))?;
        spend_work(limits, entries)?;
        spend_work(limits, graph.edges().len())?;
        let mut cell_of = vec![0; n];
        for (i, cell) in partition.iter().enumerate() {
            for &v in cell {
                cell_of[v] = i;
            }
        }
        let mut counts = vec![0usize; entries];
        for &(u, v) in graph.edges() {
            counts[u * width + cell_of[v]] += 1;
            counts[v * width + cell_of[u]] += 1;
        }
        let signature = |v: usize| &counts[v * width..(v + 1) * width];
        let mut split = Vec::with_capacity(width);
        for mut cell in partition {
            if cell.len() == 1 {
                split.push(cell);
                continue;
            }
            let sort_work = (cell.len() * width)
                .checked_mul(bit_length(cell.len()) + 1)
                .ok_or(TcsError::LimitExceeded("operations"))?;
            spend_work(limits, sort_work)?;
            cell.sort_unstable_by(|&u, &v| signature(u).cmp(signature(v)));
            split.extend(
                cell.chunk_by(|&u, &v| signature(u) == signature(v))
                    .map(<[usize]>::to_vec),
            );
        }
        if split.len() == width {
            return Ok(split);
        }
        partition = split;
    }
    Ok(partition)
}

fn target_cell(partition: &Partition) -> Option<usize> {
    partition
        .iter()
        .enumerate()
        .filter(|(_, c)| c.len() > 1)
        .min_by_key(|(i, c)| (c.len(), *i))
        .map(|(i, _)| i)
}

fn branch_vertices(
    graph: &UndirectedGraph,
    cell: &[usize],
    limits: &mut TcsLimits,
) -> Result<Vec<usize>> {
    let mut candidates = Vec::new();
    'vertex: for &v in cell {
        let neighbors = graph
            .neighbors(v)
            .expect("partition contains only vertices");
        for &u in &candidates {
            let other = graph.neighbors(u).expect("candidate is a vertex");
            spend_work(limits, 1)?;
            if neighbors.len() == other.len() {
                spend_work(limits, neighbors.len())?;
                // Transposing twins preserves the graph and every cell of this partition.
                if neighbors
                    .iter()
                    .filter(|&&w| w != u)
                    .eq(other.iter().filter(|&&w| w != v))
                {
                    continue 'vertex;
                }
            }
        }
        candidates.push(v);
    }
    Ok(candidates)
}

fn encode_leaf(
    graph: &UndirectedGraph,
    partition: Partition,
    limits: &mut TcsLimits,
) -> Result<CanonicalLabeling> {
    spend_work(limits, graph.order())?;
    let vertex_order: Vec<_> = partition.into_iter().map(|cell| cell[0]).collect();
    let mut labels = vec![0; vertex_order.len()];
    for (label, &vertex) in vertex_order.iter().enumerate() {
        labels[vertex] = label;
    }
    Ok(CanonicalLabeling {
        vertex_order,
        canonical_edges: relabeled_edges(graph, &labels, limits)?,
    })
}

fn relabeled_edges(
    graph: &UndirectedGraph,
    labels: &[usize],
    limits: &mut TcsLimits,
) -> Result<Vec<(usize, usize)>> {
    let m = graph.edges().len();
    let sort_work = m
        .checked_mul(bit_length(m) + 1)
        .ok_or(TcsError::LimitExceeded("operations"))?;
    spend_work(limits, sort_work)?;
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
