//! Independent verification of rotation systems and Kuratowski subdivisions.

use std::collections::BTreeMap;

use crate::graph::UndirectedGraph;
use crate::{Result, TcsError, TcsLimits};

/// A planar combinatorial embedding of a simple undirected graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlanarEmbedding {
    /// The cyclic clockwise order of neighbors at each vertex, including empty rows for isolates.
    pub rotations: Vec<Vec<usize>>,
}

impl PlanarEmbedding {
    /// Checks that every component's rotation is spherical, without running a planarity test.
    ///
    /// # Errors
    /// Returns an error if verification exceeds the resource limits.
    pub fn verify(&self, graph: &UndirectedGraph, limits: TcsLimits) -> Result<bool> {
        let order = graph.order();
        let edges = graph.edges();
        if self.rotations.len() != order {
            return Ok(false);
        }
        let darts = 2 * edges.len();
        limits.require_states(order + darts)?;
        require_verification_work(limits, order, darts, edges.len())?;

        let mut next = vec![None; darts];
        for (u, row) in self.rotations.iter().enumerate() {
            let neighbors = graph.neighbors(u).expect("row index is a graph vertex");
            if row.len() != neighbors.len() {
                return Ok(false);
            }
            let Some((&first, rest)) = row.split_first() else {
                continue;
            };
            let dart = |v| {
                edges
                    .binary_search(&(u.min(v), u.max(v)))
                    .ok()
                    .map(|edge| 2 * edge + usize::from(u > v))
            };
            let Some(first) = dart(first) else {
                return Ok(false);
            };
            let mut previous = first;
            for &v in rest {
                let Some(d) = dart(v) else {
                    return Ok(false);
                };
                if next[previous].replace(d).is_some() {
                    return Ok(false);
                }
                previous = d;
            }
            if next[previous].replace(first).is_some() {
                return Ok(false);
            }
        }

        // Each face is an orbit of vertex rotation followed by dart reversal.
        let mut faces = 0;
        for start in 0..darts {
            if next[start].is_some() {
                faces += 1;
                let mut d = start;
                while let Some(successor) = next[d].take() {
                    d = successor ^ 1;
                }
            }
        }
        let (components, isolated) = component_counts(graph);
        // Every connected orientable surface has Euler characteristic at most two.
        // Equality of the sum therefore forces genus zero in every component.
        Ok(order - isolated + faces == edges.len() + 2 * components)
    }
}

/// The branch vertices of a subdivision of one of Kuratowski's two forbidden graphs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KuratowskiKind {
    /// The five branch vertices of a complete graph.
    K5([usize; 5]),
    /// The two parts of a complete bipartite graph.
    K33 {
        /// The first part, also the origins of the paths.
        left: [usize; 3],
        /// The second part, also the destinations of the paths.
        right: [usize; 3],
    },
}

/// A nonplanarity witness with internally vertex-disjoint paths between branch vertices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KuratowskiSubdivision {
    /// The forbidden graph and its branch vertices in the input graph.
    pub kind: KuratowskiKind,
    /// Each path includes both endpoints. For `K5`, paths correspond to branch
    /// positions `(i, j)` with `i < j`, in lexicographic order. For `K33`, paths
    /// correspond to positions in `left × right`, with the right position varying fastest.
    pub paths: Vec<Vec<usize>>,
}

impl KuratowskiSubdivision {
    /// Checks all branch vertices and path edges, and that no interior vertex is shared.
    ///
    /// # Errors
    /// Returns an error if verification exceeds the resource limits.
    pub fn verify(&self, graph: &UndirectedGraph, limits: TcsLimits) -> Result<bool> {
        let order = graph.order();
        let pairs = self.kind.pairs();
        let branches = self.kind.branches();
        let Some(interior_capacity) = order.checked_sub(branches.clone().count()) else {
            return Ok(false);
        };
        if self.paths.len() != pairs.len() {
            return Ok(false);
        }
        let mut remaining = interior_capacity;
        for path in &self.paths {
            let Some(interiors) = path.len().checked_sub(2) else {
                return Ok(false);
            };
            let Some(after) = remaining.checked_sub(interiors) else {
                return Ok(false);
            };
            remaining = after;
        }
        let path_edges = interior_capacity - remaining + pairs.len();
        limits.require_states(order)?;
        require_verification_work(limits, order, path_edges, order)?;

        let mut used = vec![false; order];
        for v in branches {
            if !claim_vertex(&mut used, v) {
                return Ok(false);
            }
        }
        for (path, (u, v)) in self.paths.iter().zip(pairs) {
            if path[0] != u || path[path.len() - 1] != v {
                return Ok(false);
            }
            for &w in &path[1..path.len() - 1] {
                if !claim_vertex(&mut used, w) {
                    return Ok(false);
                }
            }
            if !path.windows(2).all(|edge| graph.has_edge(edge[0], edge[1])) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn from_minimal_edges(order: usize, edges: &[(usize, usize)]) -> Self {
        let mut adj = vec![Vec::new(); order];
        for &(u, v) in edges {
            adj[u].push(v);
            adj[v].push(u);
        }
        let branches: Vec<_> = (0..order).filter(|&v| adj[v].len() > 2).collect();
        let mut paths = BTreeMap::new();
        for &origin in &branches {
            for &neighbor in &adj[origin] {
                let mut path = vec![origin, neighbor];
                let (mut prev, mut v) = (origin, neighbor);
                while let [a, b] = adj[v].as_slice() {
                    (prev, v) = (v, if *a == prev { *b } else { *a });
                    path.push(v);
                }
                if origin < v {
                    paths.insert((origin, v), path);
                }
            }
        }

        // Edge-minimal nonplanarity means all remaining edges belong to one subdivision.
        let kind = match branches.as_slice() {
            &[a, b, c, d, e] => KuratowskiKind::K5([a, b, c, d, e]),
            &[a, ..] => {
                let right: Vec<_> = paths
                    .keys()
                    .filter(|&&(u, _)| u == a)
                    .map(|&(_, v)| v)
                    .collect();
                let left: Vec<_> = branches
                    .into_iter()
                    .filter(|v| !right.contains(v))
                    .collect();
                KuratowskiKind::K33 {
                    left: left
                        .try_into()
                        .expect("edge-minimal K3,3 has three branches in each part"),
                    right: right
                        .try_into()
                        .expect("edge-minimal K3,3 has three branches in each part"),
                }
            }
            [] => unreachable!("an edge-minimal nonplanar graph has branch vertices"),
        };
        let paths = kind
            .pairs()
            .into_iter()
            .map(|(u, v)| {
                let mut path = paths
                    .remove(&(u.min(v), u.max(v)))
                    .expect("each forbidden edge has a path");
                if u > v {
                    path.reverse();
                }
                path
            })
            .collect();
        Self { kind, paths }
    }
}

impl KuratowskiKind {
    fn pairs(&self) -> Vec<(usize, usize)> {
        match self {
            Self::K5(vertices) => vertices
                .iter()
                .enumerate()
                .flat_map(|(i, &u)| vertices[i + 1..].iter().map(move |&v| (u, v)))
                .collect(),
            Self::K33 { left, right } => left
                .iter()
                .flat_map(|&u| right.iter().map(move |&v| (u, v)))
                .collect(),
        }
    }

    fn branches(&self) -> impl Iterator<Item = usize> + Clone + '_ {
        let (a, b): (&[usize], &[usize]) = match self {
            Self::K5(vertices) => (vertices, &[]),
            Self::K33 { left, right } => (left, right),
        };
        a.iter().chain(b).copied()
    }
}

fn component_counts(graph: &UndirectedGraph) -> (usize, usize) {
    let mut components = 0;
    let mut isolated = 0;
    let mut seen = vec![false; graph.order()];
    let mut stack = Vec::new();
    for v in 0..graph.order() {
        if seen[v] {
            continue;
        }
        let neighbors = graph.neighbors(v).expect("root index is a graph vertex");
        if neighbors.is_empty() {
            isolated += 1;
            continue;
        }
        components += 1;
        seen[v] = true;
        stack.push(v);
        while let Some(u) = stack.pop() {
            for &w in graph
                .neighbors(u)
                .expect("neighbors only contain graph vertices")
            {
                if !std::mem::replace(&mut seen[w], true) {
                    stack.push(w);
                }
            }
        }
    }
    (components, isolated)
}

fn claim_vertex(used: &mut [bool], v: usize) -> bool {
    used.get_mut(v)
        .is_some_and(|seen| !std::mem::replace(seen, true))
}

fn require_verification_work(
    limits: TcsLimits,
    order: usize,
    lookups: usize,
    search_size: usize,
) -> Result<()> {
    let comparison_bound = search_size.max(1).ilog2() as usize + 2;
    let work = lookups
        .checked_mul(comparison_bound + 3)
        .and_then(|work| work.checked_add(3 * order))
        .ok_or(TcsError::LimitExceeded(
            "planarity certificate verification",
        ))?;
    limits.require_work(work)
}
