use std::collections::BTreeMap;
use symrs::math::combinatorics::canonical::ColorPartition;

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
        let Ok((certificate, _, mut count)) = ColorPartition::new(&self.vertices).canonical(
            &mut (),
            |_| Ok::<_, std::convert::Infallible>(()),
            |_, colors, _| {
                Ok(self
                    .adjacency
                    .iter()
                    .map(|row| {
                        let mut profile: Vec<_> = row
                            .iter()
                            .map(|(&neighbor, edges)| (colors[neighbor], edges.as_slice()))
                            .collect();
                        profile.sort_unstable();
                        profile
                    })
                    .collect())
            },
            |_, u, v| Ok(self.can_swap(u, v)),
            |_, order, position| Ok(self.certificate(order, position)),
        );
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

    fn certificate(&self, order: &[usize], position: &[usize]) -> ComponentCertificate {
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
