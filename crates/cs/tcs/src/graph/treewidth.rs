//! Exact bounded elimination search and independently verifiable tree decompositions.

use super::UndirectedGraph;
use super::simple::inverse_permutation;
use crate::{Result, TcsError, TcsLimits};
use symrs_core::WorkGuard;

/// Bags of vertices indexed by the edges of a decomposition tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeDecomposition {
    bags: Vec<Vec<usize>>,
    tree_edges: Vec<(usize, usize)>,
}

impl TreeDecomposition {
    /// Validate a certificate from sorted, duplicate-free bags and undirected tree edges.
    pub fn new(
        graph: &UndirectedGraph,
        bags: Vec<Vec<usize>>,
        tree_edges: Vec<(usize, usize)>,
        limits: TcsLimits,
    ) -> Result<Self> {
        let decomposition = Self { bags, tree_edges };
        decomposition.verify(graph, limits)?;
        Ok(decomposition)
    }

    #[must_use]
    pub fn bags(&self) -> &[Vec<usize>] {
        &self.bags
    }

    #[must_use]
    pub fn tree_edges(&self) -> &[(usize, usize)] {
        &self.tree_edges
    }

    /// Largest bag size minus one, with width zero for the empty graph.
    #[must_use]
    pub fn width(&self) -> usize {
        self.bags
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(0)
            .saturating_sub(1)
    }

    /// Check the bag tree, vertex and edge coverage, and running intersection.
    /// This certifies a treewidth upper bound, not its optimality.
    pub fn verify(&self, graph: &UndirectedGraph, limits: TcsLimits) -> Result<()> {
        self.verify_with_budget(graph, limits, &mut limits.work_guard())
    }

    pub(super) fn verify_with_budget(
        &self,
        graph: &UndirectedGraph,
        limits: TcsLimits,
        work: &mut WorkGuard,
    ) -> Result<()> {
        let n = graph.order();
        let count = self.bags.len();
        limits.require_states(n.max(count))?;
        if self.tree_edges.len() != count.saturating_sub(1) {
            return Err(TcsError::InvalidCertificate(
                "decomposition edges must form a tree",
            ));
        }
        work.charge(n)?;
        work.charge(count)?;
        let top = self.bag_roots(n, work)?;
        let lookup = (usize::BITS - n.leading_zeros()) as usize;
        for &(u, v) in graph.edges() {
            work.charge(2 * lookup)?;
            // Intersecting connected subtrees contain the root of one of them.
            if self.bags[top[u]].binary_search(&v).is_err()
                && self.bags[top[v]].binary_search(&u).is_err()
            {
                return Err(TcsError::InvalidCertificate(
                    "graph edge is missing from every bag",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn from_bag_forest(bags: Vec<Vec<usize>>, parents: Vec<Option<usize>>) -> Self {
        let mut tree_edges = Vec::with_capacity(bags.len().saturating_sub(1));
        let mut previous_root = None;
        for (i, parent) in parents.into_iter().enumerate() {
            if let Some(p) = parent {
                tree_edges.push((i, p));
            } else if let Some(root) = previous_root.replace(i) {
                tree_edges.push((root, i));
            }
        }
        Self { bags, tree_edges }
    }

    fn bag_roots(&self, n: usize, work: &mut WorkGuard) -> Result<Vec<usize>> {
        if self.bags.is_empty() {
            return if n == 0 {
                Ok(Vec::new())
            } else {
                Err(TcsError::InvalidCertificate(
                    "graph vertex is missing from every bag",
                ))
            };
        }
        let count = self.bags.len();
        let mut adjacency = vec![Vec::new(); count];
        for &(u, v) in &self.tree_edges {
            work.charge(2)?;
            if u >= count || v >= count || u == v {
                return Err(TcsError::InvalidCertificate(
                    "invalid decomposition tree edge",
                ));
            }
            adjacency[u].push(v);
            adjacency[v].push(u);
        }
        let mut top = vec![usize::MAX; n];
        let mut visited = vec![false; count];
        visited[0] = true;
        let mut stack = vec![(0, None::<usize>)];
        let mut reached = 0;
        let lookup = (usize::BITS - n.leading_zeros()) as usize;
        while let Some((i, parent)) = stack.pop() {
            reached += 1;
            let bag = &self.bags[i];
            work.charge(bag.len())?;
            if bag.last().is_some_and(|&v| v >= n) || bag.windows(2).any(|p| p[0] >= p[1]) {
                return Err(TcsError::InvalidCertificate(
                    "bag must be a sorted vertex set",
                ));
            }
            for &v in bag {
                work.charge(lookup)?;
                if parent.is_some_and(|p| self.bags[p].binary_search(&v).is_ok()) {
                    continue;
                }
                if top[v] != usize::MAX {
                    return Err(TcsError::InvalidCertificate(
                        "bags containing a vertex are disconnected",
                    ));
                }
                top[v] = i;
            }
            for &j in &adjacency[i] {
                if !visited[j] {
                    visited[j] = true;
                    stack.push((j, Some(i)));
                }
            }
        }
        if reached != count {
            return Err(TcsError::InvalidCertificate(
                "decomposition edges must form a tree",
            ));
        }
        if top.contains(&usize::MAX) {
            return Err(TcsError::InvalidCertificate(
                "graph vertex is missing from every bag",
            ));
        }
        Ok(top)
    }
}

/// Construct the decomposition of a specified elimination order (first to last).
pub fn tree_decomposition_from_order(
    graph: &UndirectedGraph,
    order: &[usize],
    limits: TcsLimits,
) -> Result<TreeDecomposition> {
    let n = graph.order();
    limits.require_states(n)?;
    let mut work = limits.work_guard();
    work.charge(n)?;
    let position = inverse_permutation(n, order).ok_or(TcsError::InvalidInput(
        "elimination order must be a vertex permutation",
    ))?;
    let mut state = EliminationGraph::new(graph, limits, &mut work)?;
    state.decomposition(order, &position, &mut work)
}

/// Return an optimal-width decomposition via exhaustive branch-and-bound elimination.
/// The search charges one state for the root and every explored order prefix;
/// exhausting a budget is an error, not a heuristic answer.
pub fn exact_treewidth(graph: &UndirectedGraph, limits: TcsLimits) -> Result<TreeDecomposition> {
    let n = graph.order();
    limits.require_states(n)?;
    let mut work = limits.work_guard();
    let mut state = EliminationGraph::new(graph, limits, &mut work)?;
    let (mut width, mut order) = state.greedy_order(&mut work)?;
    let mut position = vec![0; n];
    if width > 0 {
        state.improve_order(&mut width, &mut order, &mut work, limits.max_states)?;
    }
    for (i, &v) in order.iter().enumerate() {
        position[v] = i;
    }
    state.decomposition(&order, &position, &mut work)
}

struct EliminationGraph {
    edge: Vec<Vec<bool>>,
    degree: Vec<Option<usize>>,
    fill: Vec<(usize, usize)>,
}

struct EliminationStep {
    vertex: usize,
    neighbors: Vec<usize>,
    fill_start: usize,
}

struct SearchFrame {
    step: Option<EliminationStep>,
    next: usize,
    width: usize,
}

impl EliminationGraph {
    fn new(graph: &UndirectedGraph, limits: TcsLimits, work: &mut WorkGuard) -> Result<Self> {
        let n = graph.order();
        limits.require_matrix(n, n)?;
        work.charge(n * n)?;
        let mut edge = vec![vec![false; n]; n];
        let degree = (0..n)
            .map(|v| Some(graph.neighbors(v).expect("vertex is in range").len()))
            .collect();
        for &(u, v) in graph.edges() {
            edge[u][v] = true;
            edge[v][u] = true;
        }
        Ok(Self {
            edge,
            degree,
            fill: Vec::new(),
        })
    }

    fn greedy_order(&mut self, work: &mut WorkGuard) -> Result<(usize, Vec<usize>)> {
        let n = self.degree.len();
        let mut steps = Vec::with_capacity(n);
        let mut order = Vec::with_capacity(n);
        let mut width = 0;
        for _ in 0..n {
            work.charge(n)?;
            let (d, v) = self
                .degree
                .iter()
                .enumerate()
                .filter_map(|(v, &degree)| degree.map(|d| (d, v)))
                .min()
                .expect("one active vertex per remaining step");
            width = width.max(d);
            order.push(v);
            steps.push(self.eliminate(v, d, work)?);
        }
        while let Some(step) = steps.pop() {
            self.undo(step);
        }
        Ok((width, order))
    }

    fn improve_order(
        &mut self,
        best_width: &mut usize,
        best_order: &mut Vec<usize>,
        work: &mut WorkGuard,
        max_states: usize,
    ) -> Result<()> {
        let n = self.degree.len();
        let mut states = symrs_core::WorkGuard::with_limit(Some(max_states));
        states
            .tick()
            .map_err(|error| TcsError::budget(error, "states"))?;
        let mut stack = vec![SearchFrame {
            step: None,
            next: 0,
            width: 0,
        }];
        while let Some(frame) = stack.last_mut() {
            if frame.next == n || frame.width >= *best_width {
                if let Some(step) = stack.pop().expect("stack has a current frame").step {
                    self.undo(step);
                }
                continue;
            }
            work.charge(1)?;
            let v = frame.next;
            frame.next += 1;
            let Some(d) = self.degree[v].filter(|&d| d < *best_width) else {
                continue;
            };
            states
                .tick()
                .map_err(|error| TcsError::budget(error, "states"))?;
            let width = frame.width.max(d);
            if stack.len() == n {
                work.charge(n)?;
                *best_width = width;
                best_order.clear();
                best_order.extend(
                    stack[1..]
                        .iter()
                        .map(|f| f.step.as_ref().expect("non-root frame").vertex),
                );
                best_order.push(v);
            } else {
                let step = self.eliminate(v, d, work)?;
                stack.push(SearchFrame {
                    step: Some(step),
                    next: 0,
                    width,
                });
            }
        }
        Ok(())
    }

    fn decomposition(
        &mut self,
        order: &[usize],
        position: &[usize],
        work: &mut WorkGuard,
    ) -> Result<TreeDecomposition> {
        let n = order.len();
        let mut bags = Vec::with_capacity(n);
        let mut parents = Vec::with_capacity(n);
        for &v in order {
            let d = self.degree[v].expect("elimination order lists each vertex once");
            let mut bag = self.eliminate(v, d, work)?.neighbors;
            parents.push(bag.iter().map(|&u| position[u]).min());
            bag.insert(bag.partition_point(|&u| u < v), v);
            bags.push(bag);
        }
        Ok(TreeDecomposition::from_bag_forest(bags, parents))
    }

    fn eliminate(
        &mut self,
        vertex: usize,
        d: usize,
        work: &mut WorkGuard,
    ) -> Result<EliminationStep> {
        work.charge(self.degree.len())?;
        work.charge(d * d)?;
        let neighbors: Vec<_> = self.edge[vertex]
            .iter()
            .zip(&self.degree)
            .enumerate()
            .filter_map(|(u, (&edge, degree))| (edge && degree.is_some()).then_some(u))
            .collect();
        let fill_start = self.fill.len();
        self.degree[vertex] = None;
        for (i, &u) in neighbors.iter().enumerate() {
            *self.active_degree(u) -= 1;
            for &w in &neighbors[i + 1..] {
                if !self.edge[u][w] {
                    self.edge[u][w] = true;
                    self.edge[w][u] = true;
                    *self.active_degree(u) += 1;
                    *self.active_degree(w) += 1;
                    self.fill.push((u, w));
                }
            }
        }
        Ok(EliminationStep {
            vertex,
            neighbors,
            fill_start,
        })
    }

    fn undo(&mut self, step: EliminationStep) {
        for (u, w) in self.fill.drain(step.fill_start..) {
            self.edge[u][w] = false;
            self.edge[w][u] = false;
            *self.degree[u].as_mut().expect("fill endpoint is active") -= 1;
            *self.degree[w].as_mut().expect("fill endpoint is active") -= 1;
        }
        self.degree[step.vertex] = Some(step.neighbors.len());
        for u in step.neighbors {
            *self.active_degree(u) += 1;
        }
    }

    fn active_degree(&mut self, vertex: usize) -> &mut usize {
        self.degree[vertex]
            .as_mut()
            .expect("degree updates affect active vertices")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elimination_handles_cycles_cliques_isolates_and_the_empty_graph() {
        let limits = TcsLimits::default();
        for (n, edges, width) in [
            (6, &[(0, 1), (1, 2), (2, 3), (3, 0)][..], 2),
            (4, &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)][..], 3),
            (5, &[(0, 1), (1, 2), (1, 3)][..], 1),
            (0, &[][..], 0),
        ] {
            let graph = UndirectedGraph::new(n, edges, limits).unwrap();
            let decomposition = exact_treewidth(&graph, limits).unwrap();
            assert_eq!(decomposition.width(), width);
            decomposition.verify(&graph, limits).unwrap();
        }
    }

    #[test]
    fn verifies_provided_order_and_rejects_bad_certificates() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(4, &[(0, 1), (0, 2), (0, 3)], limits).unwrap();
        let decomposition = tree_decomposition_from_order(&graph, &[0, 1, 2, 3], limits).unwrap();
        assert_eq!(decomposition.width(), 3);
        decomposition.verify(&graph, limits).unwrap();
        for bad in [&[0, 1, 1, 3][..], &[0, 1, 2, 4], &[0, 1, 2]] {
            assert!(matches!(
                tree_decomposition_from_order(&graph, bad, limits),
                Err(TcsError::InvalidInput(_))
            ));
        }
        for (bags, edges) in [
            (
                vec![vec![0, 1], vec![1, 2], vec![0, 3]],
                vec![(0, 1), (1, 2)],
            ),
            (vec![vec![0, 1], vec![2], vec![0, 3]], vec![(0, 1), (0, 2)]),
            (vec![vec![0, 1, 2, 3], vec![], vec![]], vec![(0, 1), (0, 1)]),
            (vec![vec![0, 0, 1, 2, 3]], vec![]),
        ] {
            assert!(matches!(
                TreeDecomposition::new(&graph, bags, edges, limits),
                Err(TcsError::InvalidCertificate(_))
            ));
        }
    }

    #[test]
    fn exact_search_improves_a_suboptimal_greedy_order() {
        let limits = TcsLimits::default();
        let edges = [
            (0, 1),
            (0, 2),
            (0, 5),
            (1, 3),
            (1, 4),
            (2, 3),
            (2, 4),
            (3, 4),
            (3, 5),
            (4, 5),
        ];
        let graph = UndirectedGraph::new(6, &edges, limits).unwrap();
        // Minimum degree is three, but the greedy first choice (vertex zero) fills a K5.
        let greedy = tree_decomposition_from_order(&graph, &[0, 1, 2, 3, 4, 5], limits).unwrap();
        assert_eq!(greedy.width(), 4);
        let exact = exact_treewidth(&graph, limits).unwrap();
        assert_eq!(exact.width(), 3);
        exact.verify(&graph, limits).unwrap();
    }

    #[test]
    fn exhausted_search_cannot_return_the_greedy_bound() {
        let limits = TcsLimits::default();
        let graph = UndirectedGraph::new(6, &[(0, 1), (1, 2), (2, 0)], limits).unwrap();
        for limits in [
            limits.with_max_states(6),
            limits.with_max_work(1),
            limits.with_max_matrix_entries(35),
        ] {
            assert!(matches!(
                exact_treewidth(&graph, limits),
                Err(TcsError::LimitExceeded(_))
            ));
        }
    }
}
