//! Maximum matchings of general simple graphs, certified by a Tutte–Berge barrier.

use std::collections::VecDeque;

use super::UndirectedGraph;
use crate::{Result, TcsError, TcsLimits};
use symrs_core::WorkGuard;

/// A matching and a vertex set witnessing equality in the Tutte–Berge bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchingCertificate {
    /// Pairwise vertex-disjoint edges of the graph.
    pub edges: Vec<(usize, usize)>,
    /// Vertices to remove before counting odd components.
    pub barrier: Vec<usize>,
}

impl MatchingCertificate {
    /// Check the matching and the Tutte–Berge equality independently of the solver.
    ///
    /// If `q` components of `G - barrier` have odd order, any matching leaves at
    /// least `q - barrier.len()` vertices unmatched. The witness attains this bound.
    ///
    /// # Errors
    /// Returns an error if the certificate is invalid or verification exceeds `limits`.
    pub fn verify(&self, graph: &UndirectedGraph, limits: TcsLimits) -> Result<()> {
        let mut work = matching_work(graph, limits)?;
        let order = graph.order();
        if self.edges.len() > order / 2 || self.barrier.len() > order {
            return Err(TcsError::InvalidCertificate("matching or barrier size"));
        }
        let mut used = vec![false; order];
        let lookup_work = (usize::BITS - order.leading_zeros()) as usize;
        for &(u, v) in &self.edges {
            work.charge(lookup_work)?;
            if u >= order || v >= order || used[u] || used[v] || !graph.has_edge(u, v) {
                return Err(TcsError::InvalidCertificate("matching edge"));
            }
            used[u] = true;
            used[v] = true;
        }
        let mut removed = vec![false; order];
        for &v in &self.barrier {
            if v >= order || removed[v] {
                return Err(TcsError::InvalidCertificate("barrier vertex"));
            }
            removed[v] = true;
        }
        let odd = odd_components(graph, removed);
        if odd.checked_sub(self.barrier.len()) != Some(order - 2 * self.edges.len()) {
            return Err(TcsError::InvalidCertificate("Tutte–Berge equality"));
        }
        Ok(())
    }
}

/// Compute a maximum-cardinality matching by Edmonds’ blossom algorithm.
///
/// A Gallai–Edmonds barrier is computed with at most one additional blossom
/// search per vertex, using the original maximum matching as a starting point.
/// The solver produces the edges and barrier in ascending order.
///
/// # Errors
/// Returns an error if the graph or computation exceeds `limits`.
pub fn maximum_matching(graph: &UndirectedGraph, limits: TcsLimits) -> Result<MatchingCertificate> {
    let mut work = matching_work(graph, limits)?;
    let mut mates = vec![None; graph.order()];
    let mut forest = AlternatingForest::new(graph.order());
    for root in 0..graph.order() {
        if mates[root].is_none()
            && !neighbors(graph, root).is_empty()
            && let Some(endpoint) = forest.search(graph, &mates, root, None, &mut work)?
        {
            forest.augment(&mut mates, endpoint);
        }
    }
    let barrier = gallai_edmonds_barrier(graph, &mut mates, &mut forest, &mut work)?;
    let edges = mates
        .into_iter()
        .enumerate()
        .filter_map(|(u, v)| v.filter(|&v| u < v).map(|v| (u, v)))
        .collect();
    Ok(MatchingCertificate { edges, barrier })
}

fn gallai_edmonds_barrier(
    graph: &UndirectedGraph,
    mates: &mut [Option<usize>],
    forest: &mut AlternatingForest,
    work: &mut WorkGuard,
) -> Result<Vec<usize>> {
    if mates.iter().all(Option::is_some) {
        return Ok(Vec::new());
    }
    let mut exposable = vec![false; graph.order()];
    for (v, can_expose) in exposable.iter_mut().enumerate() {
        let Some(mate) = mates[v] else {
            *can_expose = true;
            continue;
        };
        // Deleting v frees its old mate. Any augmentation must start there,
        // since a path avoiding it could also augment the original matching.
        mates[v] = None;
        mates[mate] = None;
        *can_expose = forest.search(graph, mates, mate, Some(v), work)?.is_some();
        mates[v] = Some(mate);
        mates[mate] = Some(v);
    }
    let mut barrier = vec![false; graph.order()];
    for &(u, v) in graph.edges() {
        if exposable[u] != exposable[v] {
            barrier[if exposable[u] { v } else { u }] = true;
        }
    }
    Ok(barrier
        .into_iter()
        .enumerate()
        .filter_map(|(v, in_barrier)| in_barrier.then_some(v))
        .collect())
}

struct AlternatingForest {
    parent: Vec<Option<usize>>,
    base: Vec<usize>,
    outer: Vec<bool>,
    marks: Vec<bool>,
    queue: VecDeque<usize>,
}

impl AlternatingForest {
    fn new(order: usize) -> Self {
        Self {
            parent: vec![None; order],
            base: (0..order).collect(),
            outer: vec![false; order],
            marks: vec![false; order],
            queue: VecDeque::new(),
        }
    }

    fn search(
        &mut self,
        graph: &UndirectedGraph,
        mates: &[Option<usize>],
        root: usize,
        excluded: Option<usize>,
        work: &mut WorkGuard,
    ) -> Result<Option<usize>> {
        work.charge(graph.order())?;
        self.parent.fill(None);
        self.outer.fill(false);
        for (v, base) in self.base.iter_mut().enumerate() {
            *base = v;
        }
        self.queue.clear();
        self.outer[root] = true;
        self.queue.push_back(root);
        while let Some(u) = self.queue.pop_front() {
            let adjacent = neighbors(graph, u);
            work.charge(adjacent.len())?;
            for &v in adjacent {
                if Some(v) == excluded || self.base[u] == self.base[v] || mates[u] == Some(v) {
                    continue;
                }
                if self.outer[v] {
                    work.charge(graph.order())?;
                    self.contract(mates, u, v);
                } else if self.parent[v].is_none() {
                    self.parent[v] = Some(u);
                    let Some(mate) = mates[v] else {
                        return Ok(Some(v));
                    };
                    self.outer[mate] = true;
                    self.queue.push_back(mate);
                }
            }
        }
        Ok(None)
    }

    fn augment(&self, mates: &mut [Option<usize>], endpoint: usize) {
        let mut endpoint = endpoint;
        loop {
            let parent = self.parent[endpoint].expect("augmenting path vertex has a parent");
            let next = mates[parent];
            mates[endpoint] = Some(parent);
            mates[parent] = Some(endpoint);
            let Some(v) = next else { break };
            endpoint = v;
        }
    }

    fn contract(&mut self, mates: &[Option<usize>], u: usize, v: usize) {
        let common = self.common_base(mates, u, v);
        self.marks.fill(false);
        self.mark_branch(mates, u, v, common);
        self.mark_branch(mates, v, u, common);
        for (vertex, base) in self.base.iter_mut().enumerate() {
            if self.marks[*base] {
                *base = common;
                if !self.outer[vertex] {
                    self.outer[vertex] = true;
                    self.queue.push_back(vertex);
                }
            }
        }
    }

    fn common_base(&mut self, mates: &[Option<usize>], u: usize, v: usize) -> usize {
        self.marks.fill(false);
        let mut base = self.base[u];
        loop {
            self.marks[base] = true;
            let Some(mate) = mates[base] else { break };
            base = self.base[self.parent[mate].expect("matched outer base has a tree parent")];
        }
        base = self.base[v];
        while !self.marks[base] {
            let mate = mates[base].expect("the common root is marked");
            base = self.base[self.parent[mate].expect("matched outer base has a tree parent")];
        }
        base
    }

    fn mark_branch(&mut self, mates: &[Option<usize>], mut u: usize, mut v: usize, common: usize) {
        while self.base[u] != common {
            let mate = mates[u].expect("outer vertex below blossom base is matched");
            self.marks[self.base[u]] = true;
            self.marks[self.base[mate]] = true;
            // Parent links through the contracted blossom retain the lifted path.
            self.parent[u] = Some(v);
            v = mate;
            u = self.parent[mate].expect("matched branch has a tree parent");
        }
    }
}

fn odd_components(graph: &UndirectedGraph, mut visited: Vec<bool>) -> usize {
    let mut odd = 0;
    let mut stack = Vec::new();
    for root in 0..graph.order() {
        if !visited[root] {
            let mut parity = false;
            visited[root] = true;
            stack.push(root);
            while let Some(u) = stack.pop() {
                parity = !parity;
                for &v in neighbors(graph, u) {
                    if !visited[v] {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
            odd += usize::from(parity);
        }
    }
    odd
}

fn neighbors(graph: &UndirectedGraph, vertex: usize) -> &[usize] {
    graph.neighbors(vertex).expect("vertex is in the graph")
}

fn matching_work(graph: &UndirectedGraph, limits: TcsLimits) -> Result<WorkGuard> {
    let size = graph
        .order()
        .checked_add(graph.edges().len())
        .ok_or(TcsError::LimitExceeded("matching graph size"))?;
    limits.require_states(size)?;
    let mut work = limits.work_guard();
    work.charge(size)?;
    Ok(work)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn augments_through_an_odd_cycle() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(4, &[(0, 1), (0, 2), (1, 2), (1, 3)], limits).unwrap();
        let certificate = maximum_matching(&graph, limits).unwrap();
        assert_eq!(certificate.edges, [(0, 2), (1, 3)]);
        assert!(certificate.barrier.is_empty());
        certificate.verify(&graph, limits).unwrap();
    }

    #[test]
    fn nonempty_barrier_with_an_odd_component_and_isolates() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(
            8,
            &[(0, 1), (0, 2), (0, 3), (0, 4), (4, 5), (5, 6), (4, 6)],
            limits,
        )
        .unwrap();
        let result = maximum_matching(&graph, limits).unwrap();
        assert_eq!(result.edges.len(), 2);
        assert_eq!(result.barrier, [0]);
        result.verify(&graph, limits).unwrap();
    }

    #[test]
    fn rejects_forged_and_suboptimal_certificates() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(5, &[(0, 1), (0, 2), (0, 3)], limits).unwrap();
        let forged = [
            MatchingCertificate {
                edges: vec![(0, 1), (0, 2)],
                barrier: vec![0],
            },
            MatchingCertificate {
                edges: vec![(1, 2)],
                barrier: vec![0],
            },
            MatchingCertificate {
                edges: vec![(0, 1)],
                barrier: vec![0, 0],
            },
            MatchingCertificate {
                edges: vec![(0, 1)],
                barrier: vec![5],
            },
            MatchingCertificate {
                edges: vec![(0, 1)],
                barrier: Vec::new(),
            },
            MatchingCertificate {
                edges: Vec::new(),
                barrier: vec![0],
            },
        ];
        for certificate in forged {
            assert!(matches!(
                certificate.verify(&graph, limits),
                Err(TcsError::InvalidCertificate(_))
            ));
        }
    }

    #[test]
    fn enforces_state_and_search_budgets() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(3, &[(0, 1), (1, 2)], limits).unwrap();
        let result = maximum_matching(&graph, limits).unwrap();
        for low in [limits.with_max_states(4), limits.with_max_work(4)] {
            assert!(matches!(
                maximum_matching(&graph, low),
                Err(TcsError::LimitExceeded(_))
            ));
            assert!(matches!(
                result.verify(&graph, low),
                Err(TcsError::LimitExceeded(_))
            ));
        }
        assert!(matches!(
            maximum_matching(&graph, limits.with_max_work(7)),
            Err(TcsError::LimitExceeded(_)),
        ));
    }

    #[test]
    fn all_simple_graphs_through_six_vertices_match_enumeration() {
        let limits = TcsLimits::default();
        for order in 0..=6 {
            let possible: Vec<_> = (0..order)
                .flat_map(|u| (u + 1..order).map(move |v| (u, v)))
                .collect();
            for mask in 0..(1 << possible.len()) {
                let edges: Vec<_> = possible
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &e)| (mask & (1 << i) != 0).then_some(e))
                    .collect();
                let graph = UndirectedGraph::new(order, &edges, limits).unwrap();
                let certificate = maximum_matching(&graph, limits).unwrap();
                assert_eq!(
                    certificate.edges.len(),
                    brute_force(&edges, (1 << order) - 1),
                    "order {order}, edge mask {mask:#x}",
                );
                certificate.verify(&graph, limits).unwrap();
            }
        }
    }

    fn brute_force(edges: &[(usize, usize)], free: usize) -> usize {
        if free == 0 {
            return 0;
        }
        let u = free.trailing_zeros() as usize;
        let rest = free & !(1 << u);
        let mut best = brute_force(edges, rest);
        for &(a, b) in edges {
            if a == u && rest & (1 << b) != 0 {
                best = best.max(1 + brute_force(edges, rest & !(1 << b)));
            }
        }
        best
    }
}
