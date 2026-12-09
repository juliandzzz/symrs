//! Oriented ribbon graphs and their left-hand face cycles.

use crate::topological_order::error::{Result, TopologicalOrderError};

/// Direction of an incident half-edge relative to its vertex.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Orientation {
    Incoming,
    Outgoing,
}

impl Orientation {
    /// Reverses the edge direction.
    pub const fn reverse(self) -> Self {
        match self {
            Self::Incoming => Self::Outgoing,
            Self::Outgoing => Self::Incoming,
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Incoming => 0,
            Self::Outgoing => 1,
        }
    }
}

/// An edge and direction, either at a vertex or as the departure half-edge of a face step.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct HalfEdge {
    edge: usize,
    orientation: Orientation,
}

impl HalfEdge {
    pub const fn new(edge: usize, orientation: Orientation) -> Self {
        Self { edge, orientation }
    }

    pub const fn edge(self) -> usize {
        self.edge
    }

    pub const fn orientation(self) -> Orientation {
        self.orientation
    }

    const fn reversed(self) -> Self {
        Self::new(self.edge, self.orientation.reverse())
    }
}

/// A directed boundary edge, its destination vertex, and the remaining leg at that vertex.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlaquetteStep {
    traversal: HalfEdge,
    vertex: usize,
    external: HalfEdge,
}

impl PlaquetteStep {
    pub const fn traversal(self) -> HalfEdge {
        self.traversal
    }

    pub const fn vertex(self) -> usize {
        self.vertex
    }

    pub const fn external(self) -> HalfEdge {
        self.external
    }
}

/// A finite trivalent ribbon graph. A dangling edge is incident at just one vertex.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrivalentGraph {
    vertices: Vec<[HalfEdge; 3]>,
    plaquettes: Vec<Vec<PlaquetteStep>>,
    edge_count: usize,
    boundary_edges: Vec<usize>,
    genus: Option<usize>,
}

impl TrivalentGraph {
    /// Builds a graph from CCW vertex rotations and selected left-hand face cycles.
    ///
    /// The face cycles must use each side at most once; on a closed graph they must
    /// include every side. A self-loop has two distinct, oppositely directed half-edges.
    pub fn new(
        edge_count: usize,
        vertices: Vec<[HalfEdge; 3]>,
        cycles: Vec<Vec<HalfEdge>>,
    ) -> Result<Self> {
        let incidence = Incidence::new(edge_count, &vertices)?;
        Self::with_incidence(vertices, &cycles, incidence)
    }

    /// Builds a ribbon graph and takes all closed face cycles induced by its vertex rotations.
    pub fn from_rotation(edge_count: usize, vertices: Vec<[HalfEdge; 3]>) -> Result<Self> {
        let incidence = Incidence::new(edge_count, &vertices)?;
        let cycles = incidence.closed_cycles(&vertices);
        Self::with_incidence(vertices, &cycles, incidence)
    }

    /// One oriented polygon with a fixed-size loop and one dangling leg at each vertex.
    pub fn n_gon_plaquette(n: usize) -> Result<Self> {
        let edge_count = n.checked_mul(2).filter(|_| n > 0).ok_or_else(|| {
            invalid_graph("the polygon needs a positive, representable edge count")
        })?;
        let vertices = (0..n)
            .map(|i| {
                [
                    outgoing(i),
                    incoming(if i == 0 { n - 1 } else { i - 1 }),
                    outgoing(n + i),
                ]
            })
            .collect();
        Self::from_rotation(edge_count, vertices)
    }

    /// The spherical theta spine: two vertices, three edges, and three bigon faces.
    pub fn theta_graph() -> Self {
        Self::from_rotation(
            3,
            vec![
                [outgoing(0), outgoing(1), outgoing(2)],
                [incoming(0), incoming(2), incoming(1)],
            ],
        )
        .expect("the spherical theta rotation is fixed and valid")
    }

    /// The tetrahedral sphere with four triangular faces.
    pub fn tetrahedron() -> Self {
        Self::from_rotation(
            6,
            vec![
                [outgoing(0), outgoing(1), outgoing(2)],
                [incoming(0), outgoing(4), outgoing(3)],
                [incoming(1), incoming(3), outgoing(5)],
                [incoming(2), incoming(5), incoming(4)],
            ],
        )
        .expect("the tetrahedral rotation is fixed and valid")
    }

    /// The torus with one hexagonal face incident to both sides of each of its three edges.
    pub fn torus_minimal() -> Self {
        Self::torus_honeycomb(1, 1).expect("one periodic honeycomb cell is valid")
    }

    /// The periodic honeycomb with `lx * ly` hexagons and two vertices per cell.
    pub fn torus_honeycomb(lx: usize, ly: usize) -> Result<Self> {
        let cells = lx
            .checked_mul(ly)
            .filter(|&n| n > 0)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| {
                invalid_graph("the honeycomb needs positive, representable side lengths")
            })?;
        let edge_base = |x, y| 3 * (y * lx + x);
        let mut vertices = Vec::with_capacity(2 * (cells / 3));
        for y in 0..ly {
            for x in 0..lx {
                let base = edge_base(x, y);
                vertices.push([outgoing(base), outgoing(base + 1), outgoing(base + 2)]);
                vertices.push([
                    incoming(base),
                    incoming(edge_base((x + 1) % lx, y) + 1),
                    incoming(edge_base(x, (y + 1) % ly) + 2),
                ]);
            }
        }
        Self::from_rotation(cells, vertices)
    }

    fn with_incidence(
        vertices: Vec<[HalfEdge; 3]>,
        cycles: &[Vec<HalfEdge>],
        incidence: Incidence,
    ) -> Result<Self> {
        let edge_count = incidence.0.len();
        let mut visited = vec![[false; 2]; edge_count];
        let plaquettes = cycles
            .iter()
            .map(|cycle| incidence.validate_cycle(&vertices, cycle, &mut visited))
            .collect::<Result<_>>()?;
        let boundary_edges = incidence.boundary_edges();
        if boundary_edges.is_empty() && visited.iter().any(|used| !used[0] || !used[1]) {
            return Err(invalid_graph("closed graph is missing a face side"));
        }
        let genus = incidence.genus(&vertices, cycles.len(), &boundary_edges);
        Ok(Self {
            vertices,
            plaquettes,
            edge_count,
            boundary_edges,
            genus,
        })
    }

    /// Vertex rotations indexed by vertex number.
    pub fn vertices(&self) -> &[[HalfEdge; 3]] {
        &self.vertices
    }

    /// Ordered directed boundary steps indexed by face number.
    pub fn plaquettes(&self) -> &[Vec<PlaquetteStep>] {
        &self.plaquettes
    }

    pub const fn edge_count(&self) -> usize {
        self.edge_count
    }

    /// Indices of the dangling edges, in ascending order.
    pub fn boundary_edges(&self) -> &[usize] {
        &self.boundary_edges
    }

    /// Genus of the cellular surface if the graph is closed and connected.
    pub const fn genus(&self) -> Option<usize> {
        self.genus
    }
}

#[derive(Clone, Copy, Debug)]
struct Corner {
    vertex: usize,
    slot: usize,
}

struct Incidence(Vec<[Option<Corner>; 2]>);

impl Incidence {
    fn new(edge_count: usize, vertices: &[[HalfEdge; 3]]) -> Result<Self> {
        if vertices.is_empty() || edge_count > vertices.len().saturating_mul(3) {
            return Err(invalid_graph(
                "edge count does not match the nonempty vertex set",
            ));
        }
        let mut edges = vec![[None; 2]; edge_count];
        for (vertex, rotation) in vertices.iter().enumerate() {
            for (slot, &half) in rotation.iter().enumerate() {
                let Some(edge) = edges.get_mut(half.edge) else {
                    return Err(invalid_graph(format!(
                        "vertex {vertex} uses nonexistent edge {}",
                        half.edge
                    )));
                };
                if edge[half.orientation.index()]
                    .replace(Corner { vertex, slot })
                    .is_some()
                {
                    return Err(invalid_graph(format!("repeated half-edge {half:?}")));
                }
            }
        }
        if edges.iter().any(|&[a, b]| a.is_none() && b.is_none()) {
            return Err(invalid_graph("edge has no incident vertex"));
        }
        Ok(Self(edges))
    }

    fn validate_cycle(
        &self,
        vertices: &[[HalfEdge; 3]],
        cycle: &[HalfEdge],
        visited: &mut [[bool; 2]],
    ) -> Result<Vec<PlaquetteStep>> {
        if cycle.is_empty() {
            return Err(invalid_graph("empty plaquette cycle"));
        }
        cycle
            .iter()
            .zip(cycle.iter().cycle().skip(1))
            .map(|(&from, &to)| {
                let Some((step, next)) = self.advance(vertices, from) else {
                    return Err(invalid_graph(format!(
                        "face crosses a dangling or nonexistent edge: {from:?}"
                    )));
                };
                if next != to
                    || std::mem::replace(&mut visited[from.edge][from.orientation.index()], true)
                {
                    return Err(invalid_graph(format!(
                        "inconsistent or repeated face side: {from:?} → {to:?}"
                    )));
                }
                Ok(step)
            })
            .collect()
    }

    fn closed_cycles(&self, vertices: &[[HalfEdge; 3]]) -> Vec<Vec<HalfEdge>> {
        let mut visited = vec![[false; 2]; self.0.len()];
        let mut cycles = Vec::new();
        for edge in 0..self.0.len() {
            for start in [outgoing(edge), incoming(edge)] {
                let mut side = start;
                let mut cycle = Vec::new();
                while !visited[side.edge][side.orientation.index()] {
                    visited[side.edge][side.orientation.index()] = true;
                    let Some((_, next)) = self.advance(vertices, side) else {
                        break;
                    };
                    cycle.push(side);
                    if next == start {
                        cycles.push(cycle);
                        break;
                    }
                    side = next;
                }
            }
        }
        cycles
    }

    fn advance(
        &self,
        vertices: &[[HalfEdge; 3]],
        side: HalfEdge,
    ) -> Option<(PlaquetteStep, HalfEdge)> {
        let edge = self.0.get(side.edge)?;
        edge[side.orientation.index()]?;
        let destination = edge[side.orientation.reverse().index()]?;
        let rotation = vertices[destination.vertex];
        Some((
            PlaquetteStep {
                traversal: side,
                vertex: destination.vertex,
                external: rotation[(destination.slot + 1) % 3],
            },
            rotation[(destination.slot + 2) % 3],
        ))
    }

    fn boundary_edges(&self) -> Vec<usize> {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(i, [a, b])| (a.is_none() || b.is_none()).then_some(i))
            .collect()
    }

    fn genus(&self, vertices: &[[HalfEdge; 3]], faces: usize, boundary: &[usize]) -> Option<usize> {
        if !boundary.is_empty() {
            return None;
        }
        let mut reached = vec![false; vertices.len()];
        let mut queue = vec![0];
        reached[0] = true;
        let mut i = 0;
        while i < queue.len() {
            for half in vertices[queue[i]] {
                let other = self.0[half.edge][half.reversed().orientation.index()]?.vertex;
                if !std::mem::replace(&mut reached[other], true) {
                    queue.push(other);
                }
            }
            i += 1;
        }
        (queue.len() == vertices.len()).then(|| (self.0.len() + 2 - vertices.len() - faces) / 2)
    }
}

const fn outgoing(edge: usize) -> HalfEdge {
    HalfEdge::new(edge, Orientation::Outgoing)
}

const fn incoming(edge: usize) -> HalfEdge {
    HalfEdge::new(edge, Orientation::Incoming)
}

pub(super) fn invalid_graph(detail: impl Into<String>) -> TopologicalOrderError {
    TopologicalOrderError::InvalidGraph {
        detail: detail.into(),
    }
}
