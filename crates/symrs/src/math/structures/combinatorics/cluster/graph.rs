//! Exchange graph closure and the polygon model of type A.

use std::collections::{HashMap, hash_map::Entry};
use std::hash::Hash;
use std::sync::Arc;

use super::seed::check_rank;
use super::{ClusterError, ClusterLimits, ClusterSeed};

/// The complete exchange graph, with seeds modulo permutation of mutable coordinates.
#[derive(Clone, Debug)]
pub struct ExchangeGraph(Closure<ClusterSeed>);

impl ExchangeGraph {
    /// Enumerates the connected mutation class in breadth-first order, starting at vertex 0.
    ///
    /// The mutable coordinates of each seed (including the root) are canonically
    /// sorted by Laurent variable, moving the exchange rows and columns with them.
    /// The initial `x` and `y` indeterminates are never relabeled.
    ///
    /// # Errors
    /// Returns an error on mutation failure or when the graph does not close within
    /// the vertex limit. In particular, infinite types do not return a partial graph.
    pub fn enumerate(seed: ClusterSeed, limits: ClusterLimits) -> Result<Self, ClusterError> {
        let (initial, _) = seed.canonicalized();
        let rank = initial.rank();
        let closure = Closure::enumerate(initial, rank, limits.max_vertices, |seed, direction| {
            let (mutated, old_to_new) = seed.mutate(direction, limits)?.canonicalized();
            Ok((mutated, old_to_new[direction]))
        })?;
        Ok(Self(closure))
    }

    /// Iterates over the canonical seeds in vertex-index order.
    pub fn seeds(&self) -> impl ExactSizeIterator<Item = &ClusterSeed> + '_ {
        self.0.vertices.iter().map(Arc::as_ref)
    }

    /// Returns outgoing edges in source mutation-coordinate order.
    pub fn mutations(&self, vertex: usize) -> Option<&[MutationEdge]> {
        self.0.edges.get(vertex).map(Vec::as_slice)
    }
}

/// One directed traversal of an involutive exchange or flip.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MutationEdge {
    target: usize,
    reverse_direction: usize,
}

impl MutationEdge {
    /// Returns the index of the adjacent vertex.
    pub fn target(self) -> usize {
        self.target
    }

    /// Returns the coordinate to mutate or flip at the target to reach the source.
    pub fn reverse_direction(self) -> usize {
        self.reverse_direction
    }
}

/// The vertex and edge graph of a type A associahedron.
#[derive(Clone, Debug)]
pub struct Associahedron {
    polygon_vertices: usize,
    closure: Closure<Triangulation>,
}

impl Associahedron {
    /// Enumerates triangulations of a convex `(rank + 3)`-gon and their diagonal flips.
    /// Vertex 0 is the fan based at polygon vertex 0.
    ///
    /// # Errors
    /// Returns an error if rank exceeds 64 or the graph exceeds the vertex budget.
    pub fn type_a(rank: usize, limits: ClusterLimits) -> Result<Self, ClusterError> {
        check_rank(rank)?;
        let polygon_vertices = rank + 3;
        let initial = Triangulation((2..polygon_vertices - 1).map(|i| (0, i)).collect());
        let closure = Closure::enumerate(
            initial,
            rank,
            limits.max_vertices,
            |triangulation, direction| Ok(triangulation.flip(direction, polygon_vertices)),
        )?;
        Ok(Self {
            polygon_vertices,
            closure,
        })
    }

    /// Returns the number of cyclically ordered polygon vertices.
    pub fn polygon_vertices(&self) -> usize {
        self.polygon_vertices
    }

    /// Iterates over distinct triangulations in graph-vertex order.
    pub fn triangulations(&self) -> impl ExactSizeIterator<Item = &Triangulation> + '_ {
        self.closure.vertices.iter().map(Arc::as_ref)
    }

    /// Returns the flips of the triangulation in its diagonal order.
    pub fn flips(&self, vertex: usize) -> Option<&[MutationEdge]> {
        self.closure.edges.get(vertex).map(Vec::as_slice)
    }
}

/// The internal diagonals of a triangulated convex polygon.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Triangulation(Vec<(usize, usize)>);

impl Triangulation {
    /// Returns the lexicographically sorted diagonals, smallest endpoint first.
    pub fn diagonals(&self) -> &[(usize, usize)] {
        &self.0
    }

    fn flip(&self, direction: usize, polygon_vertices: usize) -> (Self, usize) {
        let (a, b) = self.0[direction];
        let mut corners = (0..polygon_vertices).filter(|&v| {
            v != a
                && v != b
                && self.has_edge(a, v, polygon_vertices)
                && self.has_edge(b, v, polygon_vertices)
        });
        // The two triangles incident to an internal diagonal form its flip quadrilateral.
        let c = corners
            .next()
            .expect("internal diagonal has a first incident triangle");
        let d = corners
            .next()
            .expect("internal diagonal has a second incident triangle");
        debug_assert!(corners.next().is_none());
        let mut diagonals = self.0.clone();
        diagonals.remove(direction);
        let replacement = (c, d);
        let new_direction = diagonals.partition_point(|diagonal| *diagonal < replacement);
        diagonals.insert(new_direction, replacement);
        (Self(diagonals), new_direction)
    }

    fn has_edge(&self, a: usize, b: usize, polygon_vertices: usize) -> bool {
        let (a, b) = (a.min(b), a.max(b));
        b - a == 1 || (a == 0 && b == polygon_vertices - 1) || self.0.binary_search(&(a, b)).is_ok()
    }
}

#[derive(Clone, Debug)]
struct Closure<Vertex> {
    vertices: Vec<Arc<Vertex>>,
    edges: Vec<Vec<MutationEdge>>,
}

impl<Vertex: Eq + Hash> Closure<Vertex> {
    fn enumerate(
        start: Vertex,
        degree: usize,
        limit: usize,
        step: impl Fn(&Vertex, usize) -> Result<(Vertex, usize), ClusterError>,
    ) -> Result<Self, ClusterError> {
        if limit == 0 {
            return Err(ClusterError::VertexLimitExceeded { limit });
        }
        let start = Arc::new(start);
        let mut by_value = HashMap::from([(Arc::clone(&start), 0)]);
        let mut vertices = vec![start];
        let mut edges = Vec::new();
        while edges.len() < vertices.len() {
            crate::check_cancelled()?;
            let source = Arc::clone(&vertices[edges.len()]);
            let mut outgoing = Vec::with_capacity(degree);
            for direction in 0..degree {
                crate::check_cancelled()?;
                let (neighbor, reverse_direction) = step(&source, direction)?;
                let target = match by_value.entry(Arc::new(neighbor)) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let target = vertices.len();
                        if target == limit {
                            return Err(ClusterError::VertexLimitExceeded { limit });
                        }
                        vertices.push(Arc::clone(entry.key()));
                        entry.insert(target);
                        target
                    }
                };
                outgoing.push(MutationEdge {
                    target,
                    reverse_direction,
                });
            }
            edges.push(outgoing);
        }
        Ok(Self { vertices, edges })
    }
}
