use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::Arc;

use symrs::math::hopf::core::HopfBudget;
use symrs::math::hopf::{HopfError, HopfLimits, Result};

use super::super::topology::VertexDecoration;
use super::super::{CanonicalGraph, EdgeId, ExternalLeg, FeynmanGraph, VertexId};

/// Scalar propagators decay as `k⁻²`; `dimension` is the integer part of `d = dimension − 2ε`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ScalarPowerCounting(u32);

impl ScalarPowerCounting {
    pub const PHI4: Self = Self(4);
    pub const PHI3: Self = Self(6);

    pub const fn new(dimension: u32) -> Self {
        Self(dimension)
    }

    /// `d₀L − 2I + Σ_v deg(v)`, counting the UV degree of contracted insertions.
    pub fn superficial_degree(self, graph: &FeynmanGraph) -> i128 {
        self.degree_from_loops(graph, graph.loop_number())
    }

    fn degree_from_loops(self, graph: &FeynmanGraph, loops: usize) -> i128 {
        let insertions: i128 = graph
            .vertices()
            .filter_map(|v| graph.topology().vertex_decoration(v).counterterm_degree)
            .sum();
        i128::from(self.0) * (loops as i128) - 2 * (graph.internal_edge_count() as i128)
            + insertions
    }
}

/// A connected, positive-loop 1PI generator. Equality is graph isomorphism
/// with fixed physical external labels; generated cut-leg names are not labels.
#[derive(Clone, Debug)]
pub struct GraphGenerator {
    graph: Arc<FeynmanGraph>,
    canonical: CanonicalGraph,
    counting: ScalarPowerCounting,
    loops: usize,
    degree: i128,
}

impl GraphGenerator {
    /// Wrap a graph in the scalar Hopf basis. Rejects graphs that are not 1PI
    /// or have no loops; the overall graph may be superficially convergent.
    pub fn new(graph: FeynmanGraph, counting: ScalarPowerCounting) -> Result<Self> {
        let loops = graph.loop_number();
        if loops == 0 || !graph.is_one_particle_irreducible() {
            return Err(HopfError::Invalid(
                "expected a connected, positive-loop 1PI graph",
            ));
        }
        let degree = counting.degree_from_loops(&graph, loops);
        Ok(Self::from_1pi(graph, counting, loops, degree))
    }

    pub fn graph(&self) -> &FeynmanGraph {
        &self.graph
    }

    pub fn loop_number(&self) -> usize {
        self.loops
    }

    pub fn superficial_degree(&self) -> i128 {
        self.degree
    }

    /// Contracted vertices and their local UV orders, in vertex-ID order.
    pub fn counterterm_vertices(&self) -> impl Iterator<Item = (VertexId, i128)> + '_ {
        self.graph.vertices().filter_map(|v| {
            Some((
                v,
                self.graph
                    .topology()
                    .vertex_decoration(v)
                    .counterterm_degree?,
            ))
        })
    }

    /// Enumerate admissible occurrences rather than isomorphism classes; this
    /// retains distinct embeddings, even when they have equal tensor factors.
    pub fn proper_contractions(&self, limits: HopfLimits) -> Result<Vec<ProperContraction>> {
        let mut results = Vec::new();
        self.visit_contractions(&mut HopfBudget::new(limits), |contraction, budget| {
            budget.check_terms(results.len() + 1)?;
            results.push(contraction);
            Ok(())
        })?;
        Ok(results)
    }

    /// List compatible nested or vertex-disjoint subdivergence occurrences,
    /// including the empty forest. Overlapping occurrences cannot coexist.
    pub fn zimmermann_forests(&self, limits: HopfLimits) -> Result<Vec<ZimmermannForest>> {
        let mut budget = HopfBudget::new(limits);
        let mut candidates = Vec::new();
        self.visit_admissible(&mut budget, true, |mut admissible, budget| {
            budget.check_terms(candidates.len() + 1)?;
            candidates.push(
                admissible
                    .pop()
                    .expect("visited one connected subgraph")
                    .selection,
            );
            Ok(())
        })?;
        enumerate_forests(candidates, &mut budget)
    }

    pub(super) fn visit_contractions(
        &self,
        budget: &mut HopfBudget,
        mut visit: impl FnMut(ProperContraction, &mut HopfBudget) -> Result<()>,
    ) -> Result<()> {
        self.visit_admissible(budget, false, |components, budget| {
            let quotient = self.contract(&components);
            let components = components
                .into_iter()
                .map(|component| {
                    let graph = Self::from_1pi(
                        component.graph,
                        self.counting,
                        component.loops,
                        component.degree,
                    );
                    (component.selection.edges, graph)
                })
                .collect();
            visit(
                ProperContraction {
                    components,
                    quotient,
                },
                budget,
            )
        })
    }

    fn from_1pi(
        graph: FeynmanGraph,
        counting: ScalarPowerCounting,
        loops: usize,
        degree: i128,
    ) -> Self {
        let canonical = graph.canonical();
        Self {
            graph: Arc::new(graph),
            canonical,
            counting,
            loops,
            degree,
        }
    }

    fn visit_admissible(
        &self,
        budget: &mut HopfBudget,
        connected_only: bool,
        mut visit: impl FnMut(Vec<Admissible>, &mut HopfBudget) -> Result<()>,
    ) -> Result<()> {
        budget.check_degree(self.loops)?;
        let mut kept = vec![false; self.graph.internal_edge_count()];
        while next_proper_subset(&mut kept) {
            budget.spend(kept.len())?;
            let selections = selected_components(&self.graph, &kept);
            if connected_only && selections.len() != 1 {
                continue;
            }
            let admissible: Option<Vec<_>> = selections
                .into_iter()
                .map(|selection| {
                    let loops = selection.edges.len() + 1 - selection.vertices.len();
                    if loops == 0 {
                        return None;
                    }
                    let graph = extract(&self.graph, &selection, &kept);
                    let degree = self.counting.degree_from_loops(&graph, loops);
                    if degree < 0 || !graph.bridges().is_empty() {
                        return None;
                    }
                    Some(Admissible {
                        selection,
                        graph,
                        loops,
                        degree,
                    })
                })
                .collect();
            if let Some(admissible) = admissible {
                visit(admissible, budget)?;
            }
        }
        Ok(())
    }

    fn contract(&self, components: &[Admissible]) -> Self {
        let mut contracted = FeynmanGraph::new();
        let mut removed = vec![false; self.graph.internal_edge_count()];
        let mut vertices = vec![None; self.graph.vertex_count()];
        for component in components {
            let collapsed = contracted.add_decorated_vertex(VertexDecoration {
                rule: None,
                counterterm_degree: Some(component.degree),
            });
            for &v in &component.selection.vertices {
                vertices[v.index()] = Some(collapsed);
            }
            for &e in &component.selection.edges {
                removed[e.index()] = true;
            }
        }
        let vertices: Vec<_> = self
            .graph
            .vertices()
            .map(|v| {
                vertices[v.index()].unwrap_or_else(|| {
                    contracted.add_decorated_vertex(self.graph.topology().vertex_decoration(v))
                })
            })
            .collect();
        for (id, edge) in self.graph.internal_edges() {
            if !removed[id.index()] {
                let (u, v) = edge.endpoints();
                contracted
                    .add_internal_edge(
                        edge.with_endpoints(vertices[u.index()], vertices[v.index()]),
                    )
                    .expect("all quotient vertices were inserted");
            }
        }
        for leg in self.graph.external_legs() {
            contracted
                .attach_external_leg(leg.at_vertex(vertices[leg.vertex().index()]))
                .expect("contraction preserves unique external momentum names");
        }
        let loops = self.loops
            - components
                .iter()
                .map(|component| component.loops)
                .sum::<usize>();
        debug_assert!(loops > 0 && contracted.is_one_particle_irreducible());
        debug_assert_eq!(
            self.counting.degree_from_loops(&contracted, loops),
            self.degree
        );
        Self::from_1pi(contracted, self.counting, loops, self.degree)
    }
}

impl PartialEq for GraphGenerator {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for GraphGenerator {}

impl PartialOrd for GraphGenerator {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GraphGenerator {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.counting, &self.canonical).cmp(&(other.counting, &other.canonical))
    }
}

/// One proper edge subset with admissible connected components and its cograph.
#[derive(Clone, Debug)]
pub struct ProperContraction {
    components: Vec<(Vec<EdgeId>, GraphGenerator)>,
    quotient: GraphGenerator,
}

impl ProperContraction {
    /// Edge IDs refer to the uncontracted graph; each list is sorted.
    pub fn components(&self) -> &[(Vec<EdgeId>, GraphGenerator)] {
        &self.components
    }

    pub fn quotient(&self) -> &GraphGenerator {
        &self.quotient
    }

    pub(super) fn into_factors(self) -> (impl Iterator<Item = GraphGenerator>, GraphGenerator) {
        (
            self.components.into_iter().map(|(_, graph)| graph),
            self.quotient,
        )
    }
}

/// One nested/disjoint forest, represented by sorted edge IDs for each occurrence.
pub type ZimmermannForest = Vec<Vec<EdgeId>>;

struct Admissible {
    selection: EdgeSelection,
    graph: FeynmanGraph,
    loops: usize,
    degree: i128,
}

struct EdgeSelection {
    vertices: Vec<VertexId>,
    edges: Vec<EdgeId>,
}

fn next_proper_subset(kept: &mut [bool]) -> bool {
    for bit in kept.iter_mut() {
        *bit = !*bit;
        if *bit {
            return !kept.iter().all(|selected| *selected);
        }
    }
    false
}

fn selected_components(graph: &FeynmanGraph, kept: &[bool]) -> Vec<EdgeSelection> {
    let mut result = Vec::new();
    let mut seen_vertices = vec![false; graph.vertex_count()];
    let mut seen_edges = vec![false; graph.internal_edge_count()];
    for (first_edge, edge) in graph.internal_edges() {
        if !kept[first_edge.index()] || seen_edges[first_edge.index()] {
            continue;
        }
        let root = edge.endpoints().0;
        seen_vertices[root.index()] = true;
        let mut pending = vec![root];
        let mut vertices = Vec::new();
        let mut edges = Vec::new();
        while let Some(vertex) = pending.pop() {
            vertices.push(vertex);
            for (id, edge) in graph.topology().incident_edges(vertex) {
                if !kept[id.index()] || std::mem::replace(&mut seen_edges[id.index()], true) {
                    continue;
                }
                edges.push(id);
                let neighbor = edge.opposite_end(vertex);
                if !std::mem::replace(&mut seen_vertices[neighbor.index()], true) {
                    pending.push(neighbor);
                }
            }
        }
        vertices.sort_unstable();
        edges.sort_unstable();
        result.push(EdgeSelection { vertices, edges });
    }
    result
}

fn extract(parent: &FeynmanGraph, selection: &EdgeSelection, kept: &[bool]) -> FeynmanGraph {
    let mut subgraph = FeynmanGraph::new();
    let mut vertices = vec![None; parent.vertex_count()];
    for &vertex in &selection.vertices {
        vertices[vertex.index()] =
            Some(subgraph.add_decorated_vertex(parent.topology().vertex_decoration(vertex)));
    }
    for leg in parent.external_legs() {
        if let Some(v) = vertices[leg.vertex().index()] {
            subgraph
                .attach_external_leg(leg.at_vertex(v))
                .expect("the parent has distinct momentum names");
        }
    }
    let mut occupied: BTreeSet<_> = subgraph
        .external_legs()
        .map(|leg| leg.momentum_name().to_owned())
        .collect();
    let mut cut_index = 0;
    for (id, edge) in parent.internal_edges() {
        let (u, v) = edge.endpoints();
        let (u, v) = (vertices[u.index()], vertices[v.index()]);
        if kept[id.index()] {
            if let (Some(u), Some(v)) = (u, v) {
                subgraph
                    .add_internal_edge(edge.with_endpoints(u, v))
                    .expect("both component vertices were inserted");
            }
        } else {
            for (end, first) in [(u, true), (v, false)] {
                if let Some(vertex) = end {
                    let momentum = loop {
                        let name = format!("__ck_cut{cut_index}");
                        cut_index += 1;
                        if occupied.insert(name.clone()) {
                            break name;
                        }
                    };
                    subgraph
                        .attach_external_leg(ExternalLeg::from_cut(vertex, momentum, edge, first))
                        .expect("cut momentum names are freshly allocated");
                }
            }
        }
    }
    subgraph
}

fn enumerate_forests(
    candidates: Vec<EdgeSelection>,
    budget: &mut HopfBudget,
) -> Result<Vec<ZimmermannForest>> {
    let mut index_forests: Vec<Vec<usize>> = vec![Vec::new()];
    budget.check_terms(1)?;
    for (i, occurrence) in candidates.iter().enumerate() {
        for j in 0..index_forests.len() {
            let forest = &index_forests[j];
            budget.spend(forest.len() + 1)?;
            if forest
                .iter()
                .all(|&k| compatible(&candidates[k], occurrence))
            {
                let mut forest = forest.clone();
                forest.push(i);
                budget.check_terms(index_forests.len() + 1)?;
                index_forests.push(forest);
            }
        }
    }
    Ok(index_forests
        .into_iter()
        .map(|indices| {
            indices
                .into_iter()
                .map(|i| candidates[i].edges.clone())
                .collect()
        })
        .collect())
}

fn compatible(a: &EdgeSelection, b: &EdgeSelection) -> bool {
    let (smaller, larger) = if a.edges.len() <= b.edges.len() {
        (a, b)
    } else {
        (b, a)
    };
    smaller
        .edges
        .iter()
        .all(|e| larger.edges.binary_search(e).is_ok())
        || a.vertices
            .iter()
            .all(|v| b.vertices.binary_search(v).is_err())
}
