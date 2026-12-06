use std::{cmp::Ordering, collections::BTreeMap};

use num_bigint::BigUint;
use symrs_core::Expr;

use super::topology::{Topology, VertexDecoration, VertexId};

/// An exact, vertex- and edge-ID-independent certificate for a labeled multigraph.
/// Vertex rules, momentum labels, masses, particle tags, and physical directions are fixed.
/// Renormalization vertices retain their insertion degree; cut-leg routing names are ignored.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CanonicalGraph(Vec<ComponentCertificate>);

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct EdgeColor {
    mass_squared: Expr,
    particle: Option<String>,
    direction: Direction,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum Direction {
    Undirected,
    In,
    Out,
    Loop,
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct VertexColor {
    decoration: VertexDecoration,
    legs: Vec<LegColor>,
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct LegColor {
    label: Option<String>,
    mass_squared: Expr,
    particle: Option<String>,
    outgoing: bool,
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct ComponentCertificate {
    vertices: Vec<VertexColor>,
    edges: Vec<(usize, usize, EdgeColor)>,
}

pub(super) fn canonicalize(graph: &Topology) -> (CanonicalGraph, BigUint) {
    let mut colors: Vec<_> = graph
        .vertices()
        .map(|vertex| VertexColor {
            decoration: graph.vertex_decoration(vertex),
            legs: Vec::new(),
        })
        .collect();
    for leg in graph.external_legs() {
        colors[leg.vertex().index()].legs.push(LegColor {
            label: leg.momentum_label().map(str::to_owned),
            mass_squared: leg.mass_squared().clone(),
            particle: leg.particle().map(str::to_owned),
            outgoing: leg.is_outgoing(),
        });
    }
    for color in &mut colors {
        color.legs.sort_unstable();
    }
    let mut components: Vec<_> = graph
        .connected_components()
        .iter()
        .map(|vertices| Component::new(graph, vertices, &colors).canonicalize())
        .collect();
    components.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut count = BigUint::from(1u8);
    for identical in components.chunk_by(|a, b| a.0 == b.0) {
        count *= factorial(identical.len());
        for (_, order) in identical {
            count *= order;
        }
    }
    (
        CanonicalGraph(components.into_iter().map(|(cert, _)| cert).collect()),
        count,
    )
}

struct Component<'a> {
    vertices: Vec<&'a VertexColor>,
    adjacency: Vec<BTreeMap<usize, Vec<EdgeColor>>>,
}

impl<'a> Component<'a> {
    fn new(graph: &Topology, vertices: &[VertexId], colors: &'a [VertexColor]) -> Self {
        let adjacency = vertices
            .iter()
            .map(|&vertex| {
                let mut row = BTreeMap::<_, Vec<_>>::new();
                for (_, edge) in graph.incident_edges(vertex) {
                    let to = vertices
                        .binary_search(&edge.opposite_end(vertex))
                        .expect("an adjacent vertex belongs to the same component");
                    row.entry(to).or_default().push(EdgeColor {
                        mass_squared: edge.mass_squared().clone(),
                        particle: edge.particle().map(str::to_owned),
                        direction: if !edge.is_directed() {
                            Direction::Undirected
                        } else if edge.is_tadpole() {
                            Direction::Loop
                        } else if edge.endpoints().0 == vertex {
                            Direction::Out
                        } else {
                            Direction::In
                        },
                    });
                }
                for colors in row.values_mut() {
                    colors.sort_unstable();
                }
                row
            })
            .collect();
        Self {
            vertices: vertices
                .iter()
                .map(|vertex| &colors[vertex.index()])
                .collect(),
            adjacency,
        }
    }

    fn canonicalize(&self) -> (ComponentCertificate, BigUint) {
        let mut by_labels = BTreeMap::<_, Vec<_>>::new();
        for (vertex, &color) in self.vertices.iter().enumerate() {
            by_labels.entry(color).or_default().push(vertex);
        }
        let mut best = None;
        self.search(
            by_labels.into_values().collect(),
            BigUint::from(1u8),
            &mut best,
        );
        let (certificate, mut count) = best.expect("every component has a labeling");
        // Vertex permutations have fibers of equal size in the half-edge group:
        // permute identical edges, and independently flip each undirected loop.
        for (from, row) in self.adjacency.iter().enumerate() {
            for (&to, colors) in row.range(from..) {
                for identical in colors.chunk_by(|a, b| a == b) {
                    count *= factorial(identical.len());
                }
                if from == to {
                    count <<= colors
                        .iter()
                        .filter(|edge| edge.direction == Direction::Undirected)
                        .count();
                }
            }
        }
        (certificate, count)
    }

    fn search(
        &self,
        cells: Vec<Vec<usize>>,
        weight: BigUint,
        best: &mut Option<(ComponentCertificate, BigUint)>,
    ) {
        let cells = self.refine(cells);
        let target = cells
            .iter()
            .enumerate()
            .filter(|(_, cell)| cell.len() > 1)
            .min_by_key(|(_, cell)| cell.len());
        if let Some((index, cell)) = target {
            for (vertex, multiplicity) in self.branch_representatives(cell) {
                let mut split = cells.clone();
                split[index].retain(|&candidate| candidate != vertex);
                split.insert(index, vec![vertex]);
                self.search(split, &weight * BigUint::from(multiplicity), best);
            }
        } else {
            let cert = self.certificate(cells.into_iter().flatten().collect());
            if let Some((current, count)) = best {
                match cert.cmp(current) {
                    Ordering::Less => *best = Some((cert, weight)),
                    Ordering::Equal => *count += weight,
                    Ordering::Greater => {}
                }
            } else {
                *best = Some((cert, weight));
            }
        }
    }

    fn refine(&self, mut cells: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
        loop {
            let mut colors = vec![0; self.vertices.len()];
            for (color, cell) in cells.iter().enumerate() {
                for &vertex in cell {
                    colors[vertex] = color;
                }
            }
            let mut refined = Vec::new();
            for cell in &cells {
                let mut profiles = BTreeMap::<_, Vec<_>>::new();
                for &vertex in cell {
                    let mut profile: Vec<_> = self.adjacency[vertex]
                        .iter()
                        .map(|(&neighbor, edges)| (colors[neighbor], edges.as_slice()))
                        .collect();
                    profile.sort_unstable();
                    profiles.entry(profile).or_default().push(vertex);
                }
                refined.extend(profiles.into_values());
            }
            if refined.len() == cells.len() {
                return refined;
            }
            cells = refined;
        }
    }

    fn branch_representatives(&self, cell: &[usize]) -> Vec<(usize, usize)> {
        let mut reps = Vec::<(usize, usize)>::new();
        for &v in cell {
            if let Some((_, count)) = reps.iter_mut().find(|(u, _)| self.can_swap(*u, v)) {
                *count += 1;
            } else {
                reps.push((v, 1));
            }
        }
        reps
    }

    fn can_swap(&self, u: usize, v: usize) -> bool {
        let [a, b] = [&self.adjacency[u], &self.adjacency[v]];
        // Same-cell vertices already have identical external labels. True
        // transposition twins give equivalent subtrees; count their multiplicity.
        a.get(&u) == b.get(&v)
            && a.get(&v) == b.get(&u)
            && a.iter()
                .filter(|&(&w, _)| w != u && w != v)
                .eq(b.iter().filter(|&(&w, _)| w != u && w != v))
    }

    fn certificate(&self, order: Vec<usize>) -> ComponentCertificate {
        let mut position = vec![0; order.len()];
        for (i, &vertex) in order.iter().enumerate() {
            position[vertex] = i;
        }
        let mut edges = Vec::new();
        for (i, &vertex) in order.iter().enumerate() {
            for (&neighbor, colors) in &self.adjacency[vertex] {
                let j = position[neighbor];
                if i <= j {
                    edges.extend(colors.iter().cloned().map(|kind| (i, j, kind)));
                }
            }
        }
        edges.sort_unstable();
        ComponentCertificate {
            vertices: order
                .iter()
                .map(|&vertex| self.vertices[vertex].clone())
                .collect(),
            edges,
        }
    }
}

fn factorial(n: usize) -> BigUint {
    (2..=n).map(BigUint::from).product()
}
