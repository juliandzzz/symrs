//! Conforming simplex connectivity and the boundary trace of nodal fields.

use std::collections::{BTreeMap, BTreeSet};

use symrs::discretize::fem::weak::Lagrange;
use symrs_core::check_cancelled;

use super::{AssemblyError, ensure_finite};

/// Constant outward flux or traction component on a single exterior facet.
/// Supply the original vertex indices of the facet, in any order. Contributions
/// add; a strong Dirichlet condition takes precedence at a shared node.
#[derive(Clone, Debug)]
pub struct Neumann {
    pub vertices: Vec<usize>,
    pub component: usize,
    pub flux: f64,
}

/// A conforming mesh of straight-sided simplices, with shared P2 edge nodes.
#[derive(Clone, Debug)]
pub struct SimplexMesh {
    pub(super) order: Lagrange,
    nodes: Vec<Vec<f64>>,
    topology: Topology,
}

impl SimplexMesh {
    /// Each cell lists just its `dimension + 1` vertices. Reversed cells are
    /// allowed; the compiled kernel checks the physical volume at evaluation.
    /// Edges are numbered in first encounter order after the original vertices.
    pub fn new(
        order: Lagrange,
        vertices: &[Vec<f64>],
        cells: &[Vec<usize>],
    ) -> Result<Self, AssemblyError> {
        check_cancelled()?;
        let d = vertices
            .first()
            .ok_or(AssemblyError::Mesh("no vertices"))?
            .len();
        for vertex in vertices {
            if vertex.len() != d {
                return Err(AssemblyError::Dimension("vertex coordinates"));
            }
            ensure_finite(vertex)?;
        }
        let topology = Topology::new(order, d, vertices.len(), cells)?;
        let mut nodes = vertices.to_vec();
        nodes
            .try_reserve_exact(topology.edges.len())
            .map_err(|_| AssemblyError::Size)?;
        for &(i, j) in &topology.edges {
            check_cancelled()?;
            nodes.push(
                vertices[i]
                    .iter()
                    .zip(&vertices[j])
                    .map(|(&a, &b)| a.midpoint(b))
                    .collect(),
            );
        }
        Ok(Self {
            order,
            nodes,
            topology,
        })
    }

    /// Global coordinates, including generated edge midpoints.
    pub fn nodes(&self) -> &[Vec<f64>] {
        &self.nodes
    }

    /// The local-to-global node map for each cell, including P2 nodes.
    pub fn cells(&self) -> &[Vec<usize>] {
        &self.topology.cells
    }

    pub(super) fn add_fluxes(
        &self,
        components: usize,
        fluxes: &[Neumann],
        rhs: &mut [f64],
    ) -> Result<(), AssemblyError> {
        if fluxes.is_empty() {
            return Ok(());
        }
        let d = self.nodes[0].len();
        let mut requested = BTreeMap::new();
        for flux in fluxes {
            check_cancelled()?;
            if flux.vertices.len() != d || flux.component >= components || !flux.flux.is_finite() {
                return Err(AssemblyError::Boundary(
                    "invalid Neumann facet, component or flux",
                ));
            }
            let mut face = flux.vertices.clone();
            face.sort_unstable();
            requested.entry(face).or_insert_with(Vec::new).push(flux);
        }
        let pairs = self.order.node_pairs(d)?;
        let mut seen = BTreeSet::new();
        for cell in self.cells() {
            check_cancelled()?;
            for opposite in 0..=d {
                let mut face = cell[..=d].to_vec();
                face.swap_remove(opposite);
                face.sort_unstable();
                let Some(loads) = requested.get(&face) else {
                    continue;
                };
                if !seen.insert(face.clone()) {
                    return Err(AssemblyError::Boundary("Neumann facet is not exterior"));
                }
                let measure = self.face_measure(&face);
                for (&node, &(i, j)) in cell.iter().zip(&pairs) {
                    if i == opposite || j == opposite {
                        continue;
                    }
                    // Integrals of λ_i, λ_i(2λ_i−1), 4λ_iλ_j on a (d−1)-simplex.
                    let n = d as f64;
                    let weight = match self.order {
                        Lagrange::P1 => 1.0 / n,
                        Lagrange::P2 if i == j => (3.0 - n) / (n * (n + 1.0)),
                        Lagrange::P2 => 4.0 / (n * (n + 1.0)),
                    };
                    for load in loads {
                        rhs[node * components + load.component] += weight * measure * load.flux;
                    }
                }
            }
        }
        if seen.len() != requested.len() {
            return Err(AssemblyError::Boundary("unknown Neumann facet"));
        }
        Ok(())
    }

    fn face_measure(&self, face: &[usize]) -> f64 {
        let edge = |i: usize, k: usize| self.nodes[face[i]][k] - self.nodes[face[0]][k];
        match face.len() {
            1 => 1.0,
            2 => edge(1, 0).hypot(edge(1, 1)),
            _ => {
                let cross = |i, j| edge(1, i) * edge(2, j) - edge(1, j) * edge(2, i);
                0.5 * cross(1, 2).hypot(cross(2, 0)).hypot(cross(0, 1))
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Topology {
    pub(super) cells: Vec<Vec<usize>>,
    edges: Vec<(usize, usize)>,
}

impl Topology {
    pub(super) fn new(
        order: Lagrange,
        d: usize,
        vertices: usize,
        cells: &[Vec<usize>],
    ) -> Result<Self, AssemblyError> {
        let pairs = order.node_pairs(d)?;
        if cells.is_empty() {
            return Err(AssemblyError::Mesh("no cells"));
        }
        let mut edge_ids = BTreeMap::new();
        let mut edges = Vec::new();
        let mut distinct = BTreeSet::new();
        let mut maps = Vec::with_capacity(cells.len());
        for cell in cells {
            check_cancelled()?;
            if cell.len() != d + 1 || cell.iter().any(|&v| v >= vertices) {
                return Err(AssemblyError::Mesh("invalid simplex connectivity"));
            }
            let mut key = cell.clone();
            key.sort_unstable();
            if key.windows(2).any(|p| p[0] == p[1]) || !distinct.insert(key) {
                return Err(AssemblyError::Mesh("repeated vertex or duplicate simplex"));
            }
            let mut map = cell.clone();
            for &(i, j) in &pairs[d + 1..] {
                let (a, b) = (cell[i], cell[j]);
                let key = (a.min(b), a.max(b));
                let next = vertices
                    .checked_add(edges.len())
                    .ok_or(AssemblyError::Size)?;
                let global = edge_ids.entry(key).or_insert_with(|| {
                    edges.push(key);
                    next
                });
                map.push(*global);
            }
            maps.push(map);
        }
        Ok(Self { cells: maps, edges })
    }

    pub(super) fn dofs(&self, vertices: usize, components: usize) -> Result<usize, AssemblyError> {
        vertices
            .checked_add(self.edges.len())
            .and_then(|n| n.checked_mul(components))
            .ok_or(AssemblyError::Size)
    }
}
