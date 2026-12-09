//! Enumeration of edge labelings subject to the vertex and boundary constraints.

use crate::topological_order::error::{Result, TopologicalOrderError};
use crate::topological_order::fusion::FusionRing;

use super::graph::{HalfEdge, Orientation, TrivalentGraph, invalid_graph};

pub(super) fn admissible_states(
    ring: &FusionRing,
    graph: &TrivalentGraph,
    boundary: &[(usize, usize)],
    limit: usize,
) -> Result<Vec<Vec<usize>>> {
    let mut assignment = fixed_labels(graph, ring.rank(), boundary)?;
    let triples = ring.admissible_triples();
    let rules = graph
        .vertices()
        .iter()
        .map(|&vertex| VertexRule::new(ring, vertex, &triples))
        .collect::<Vec<_>>();
    if rules.iter().any(|rule| !rule.allows(&assignment)) {
        return Ok(Vec::new());
    }

    let mut incidence = vec![Vec::new(); graph.edge_count()];
    for rule in &rules {
        for edge in rule.edges {
            incidence[edge].push(rule);
        }
    }
    let free_edges = (0..graph.edge_count())
        .filter(|&edge| assignment[edge].is_none())
        .collect::<Vec<_>>();
    search(ring.rank(), &mut assignment, &incidence, &free_edges, limit)
}

pub(super) fn vertex_allows(ring: &FusionRing, vertex: [HalfEdge; 3], state: &[usize]) -> bool {
    let [a, b, c] = vertex.map(|half| oriented_label(ring, half, state[half.edge()]));
    ring.n(a, b, ring.dual(c)) == 1
}

fn fixed_labels(
    graph: &TrivalentGraph,
    rank: usize,
    boundary: &[(usize, usize)],
) -> Result<Vec<Option<usize>>> {
    let mut assignment = vec![None; graph.edge_count()];
    for &(edge, label) in boundary {
        if label >= rank {
            return Err(TopologicalOrderError::InvalidObjectIndex { index: label, rank });
        }
        if graph.boundary_edges().binary_search(&edge).is_err() {
            return Err(invalid_graph(format!("edge {edge} is not a boundary leg")));
        }
        if assignment[edge].replace(label).is_some() {
            return Err(invalid_graph(format!(
                "boundary leg {edge} is specified more than once"
            )));
        }
    }
    Ok(assignment)
}

fn search(
    rank: usize,
    assignment: &mut [Option<usize>],
    incidence: &[Vec<&VertexRule>],
    free_edges: &[usize],
    limit: usize,
) -> Result<Vec<Vec<usize>>> {
    let mut states = Vec::new();
    let mut choices = vec![0; free_edges.len()];
    let mut depth = 0;
    loop {
        if depth == free_edges.len() {
            if states.len() == limit {
                return Err(TopologicalOrderError::LimitExceeded {
                    resource: "max_hilbert_dim",
                    limit,
                });
            }
            states.push(
                assignment
                    .iter()
                    .map(|label| label.expect("every edge has been assigned"))
                    .collect(),
            );
        } else if choices[depth] < rank {
            let edge = free_edges[depth];
            assignment[edge] = Some(choices[depth]);
            choices[depth] += 1;
            if incidence[edge].iter().all(|rule| rule.allows(assignment)) {
                depth += 1;
            }
            continue;
        } else {
            assignment[free_edges[depth]] = None;
            choices[depth] = 0;
        }
        if depth == 0 {
            return Ok(states);
        }
        depth -= 1;
    }
}

struct VertexRule {
    edges: [usize; 3],
    labels: Vec<[usize; 3]>,
}

impl VertexRule {
    fn new(ring: &FusionRing, vertex: [HalfEdge; 3], triples: &[(usize, usize, usize)]) -> Self {
        let edges = vertex.map(HalfEdge::edge);
        let labels = triples
            .iter()
            .filter_map(|&(a, b, c)| {
                let outgoing = [a, b, ring.dual(c)];
                let labels = std::array::from_fn(|i| oriented_label(ring, vertex[i], outgoing[i]));
                (0..3)
                    .all(|i| (0..i).all(|j| edges[i] != edges[j] || labels[i] == labels[j]))
                    .then_some(labels)
            })
            .collect();
        Self { edges, labels }
    }

    fn allows(&self, assignment: &[Option<usize>]) -> bool {
        let labels = self.edges.map(|edge| assignment[edge]);
        self.labels.iter().any(|candidate| {
            labels
                .iter()
                .zip(candidate)
                .all(|(fixed, &value)| fixed.is_none_or(|label| value == label))
        })
    }
}

fn oriented_label(ring: &FusionRing, half: HalfEdge, label: usize) -> usize {
    match half.orientation() {
        Orientation::Outgoing => label,
        Orientation::Incoming => ring.dual(label),
    }
}
