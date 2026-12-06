use std::collections::BTreeMap;
use std::mem;

use symrs_algebra::{RationalFunction, RationalFunctionError};
use symrs_core::Expr;

use super::GraphError;
use super::dot::{Attrs, DotDocument, NodeDef};

/// A vertex index local to its graph.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct VertexId(usize);

impl VertexId {
    pub(crate) fn from_index(index: usize) -> Self {
        Self(index)
    }

    pub fn index(self) -> usize {
        self.0
    }
}

/// An internal-edge index local to its graph.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EdgeId(usize);

impl EdgeId {
    pub fn index(self) -> usize {
        self.0
    }
}

/// A labeled external half-edge. The routing variables are all incoming,
/// even when a leg is marked as physically outgoing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternalLeg {
    vertex: VertexId,
    momentum: String,
    mass_squared: Expr,
    particle: Option<String>,
    outgoing: bool,
    cut_leg: bool,
}

impl ExternalLeg {
    pub fn new(vertex: VertexId, momentum: impl Into<String>, mass_squared: Expr) -> Self {
        Self {
            vertex,
            momentum: momentum.into(),
            mass_squared,
            particle: None,
            outgoing: false,
            cut_leg: false,
        }
    }

    pub(super) fn from_cut(
        vertex: VertexId,
        momentum: String,
        edge: &InternalEdge,
        first: bool,
    ) -> Self {
        Self {
            vertex,
            momentum,
            mass_squared: edge.mass_squared.clone(),
            particle: edge.particle.clone(),
            outgoing: edge.directed && first,
            cut_leg: true,
        }
    }

    /// The fixed external momentum label, or `None` for a generated cut leg.
    /// Use [`Self::momentum_name`] to address any leg during momentum routing.
    pub fn momentum_label(&self) -> Option<&str> {
        (!self.cut_leg).then_some(self.momentum_name())
    }

    pub(super) fn at_vertex(&self, vertex: VertexId) -> Self {
        Self {
            vertex,
            ..self.clone()
        }
    }

    pub fn with_particle(mut self, particle: impl Into<String>) -> Self {
        self.particle = Some(particle.into());
        self
    }

    pub fn particle(&self) -> Option<&str> {
        self.particle.as_deref()
    }

    pub fn outgoing(mut self) -> Self {
        self.outgoing = true;
        self
    }

    pub fn is_outgoing(&self) -> bool {
        self.outgoing
    }

    pub fn vertex(&self) -> VertexId {
        self.vertex
    }

    pub fn momentum_name(&self) -> &str {
        &self.momentum
    }

    pub fn mass_squared(&self) -> &Expr {
        &self.mass_squared
    }

    pub(super) fn matches_mass_shell(
        &self,
        square: &RationalFunction,
    ) -> Result<bool, RationalFunctionError> {
        Ok(RationalFunction::from_expr_algebraic(&self.mass_squared)? == *square)
    }
}

/// A pair of internal half-edges, possibly incident to the same vertex.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InternalEdge {
    ends: (VertexId, VertexId),
    mass_squared: Expr,
    particle: Option<String>,
    directed: bool,
    loop_momentum: Option<usize>,
}

impl InternalEdge {
    pub fn new(from: VertexId, to: VertexId, mass_squared: Expr) -> Self {
        Self {
            ends: (from, to),
            mass_squared,
            particle: None,
            directed: false,
            loop_momentum: None,
        }
    }

    /// Adds a flavor that is held fixed under graph isomorphisms.
    pub fn with_particle(mut self, particle: impl Into<String>) -> Self {
        self.particle = Some(particle.into());
        self
    }

    /// Makes the endpoint order part of the graph isomorphism certificate.
    pub fn directed(mut self) -> Self {
        self.directed = true;
        self
    }

    pub fn is_directed(&self) -> bool {
        self.directed
    }

    /// Records the loop-momentum-basis slot of this edge, if any.
    ///
    /// This is read-only routing metadata: it is preserved by subtopology
    /// extraction but does not participate in the canonical graph key.
    pub fn with_loop_momentum(mut self, slot: usize) -> Self {
        self.loop_momentum = Some(slot);
        self
    }

    pub fn loop_momentum_id(&self) -> Option<usize> {
        self.loop_momentum
    }

    /// In routing the positive momentum flows from the first end to the second.
    pub fn endpoints(&self) -> (VertexId, VertexId) {
        self.ends
    }

    pub fn mass_squared(&self) -> &Expr {
        &self.mass_squared
    }

    pub fn particle(&self) -> Option<&str> {
        self.particle.as_deref()
    }

    pub fn is_tadpole(&self) -> bool {
        self.ends.0 == self.ends.1
    }

    pub(super) fn with_endpoints(&self, from: VertexId, to: VertexId) -> Self {
        Self {
            ends: (from, to),
            ..self.clone()
        }
    }

    pub(super) fn opposite_end(&self, vertex: VertexId) -> VertexId {
        let (from, to) = self.ends;
        debug_assert!(vertex == from || vertex == to);
        if vertex == from { to } else { from }
    }
}

/// A finite multigraph with ordered internal edges and fixed external legs.
#[derive(Clone, Debug, Default)]
pub struct FeynmanGraph(Topology);

#[derive(Clone, Debug, Default)]
pub(super) struct Topology {
    incidence: Vec<Vec<EdgeId>>,
    vertex_decorations: Vec<VertexDecoration>,
    internal: Vec<InternalEdge>,
    external: Vec<ExternalLeg>,
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct VertexDecoration {
    pub(super) rule: Option<usize>,
    pub(super) counterterm_degree: Option<i128>,
}

impl FeynmanGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_vertex(&mut self) -> VertexId {
        self.add_colored_vertex(None)
    }

    pub(crate) fn add_colored_vertex(&mut self, color: Option<usize>) -> VertexId {
        self.add_decorated_vertex(VertexDecoration {
            rule: color,
            counterterm_degree: None,
        })
    }

    pub(super) fn add_decorated_vertex(&mut self, decoration: VertexDecoration) -> VertexId {
        let id = VertexId(self.vertex_count());
        self.0.incidence.push(Vec::new());
        self.0.vertex_decorations.push(decoration);
        id
    }

    pub fn add_internal_edge(&mut self, edge: InternalEdge) -> Result<EdgeId, GraphError> {
        let (from, to) = edge.endpoints();
        self.require_vertex(from)?;
        self.require_vertex(to)?;
        let id = EdgeId(self.internal_edge_count());
        self.0.incidence[from.index()].push(id);
        if from != to {
            self.0.incidence[to.index()].push(id);
        }
        self.0.internal.push(edge);
        Ok(id)
    }

    pub fn attach_external_leg(&mut self, leg: ExternalLeg) -> Result<(), GraphError> {
        self.require_vertex(leg.vertex())?;
        if self
            .external_legs()
            .any(|other| other.momentum_name() == leg.momentum_name())
        {
            return Err(GraphError::DuplicateExternalMomentum(leg.momentum));
        }
        self.0.external.push(leg);
        Ok(())
    }

    pub fn vertex_count(&self) -> usize {
        self.0.vertex_count()
    }
    pub fn internal_edge_count(&self) -> usize {
        self.0.internal_edge_count()
    }
    pub fn external_leg_count(&self) -> usize {
        self.0.external_leg_count()
    }
    pub fn vertices(&self) -> impl ExactSizeIterator<Item = VertexId> + use<> {
        self.0.vertices()
    }
    pub fn internal_edges(&self) -> impl ExactSizeIterator<Item = (EdgeId, &InternalEdge)> {
        self.0.internal_edges()
    }
    pub fn external_legs(&self) -> impl ExactSizeIterator<Item = &ExternalLeg> {
        self.0.external_legs()
    }
    /// Connected components of the internal multigraph, including isolated vertices.
    pub fn connected_components(&self) -> Vec<Vec<VertexId>> {
        self.0.connected_components()
    }
    /// The dimension of the cycle space, `E - V + C`.
    pub fn loop_number(&self) -> usize {
        self.0.loop_number()
    }

    pub fn is_connected(&self) -> bool {
        self.connected_components().len() == 1
    }

    /// Internal edges whose deletion increases the component count.
    pub fn bridges(&self) -> Vec<EdgeId> {
        BridgeSearch::new(self.topology()).run()
    }

    pub fn is_one_particle_irreducible(&self) -> bool {
        self.is_connected() && self.bridges().is_empty()
    }

    pub fn has_tadpole(&self) -> bool {
        self.internal_edges().any(|(_, edge)| edge.is_tadpole())
    }

    /// Deletes unlisted edges (without contracting them), retaining all vertices
    /// and external legs. Kept edges receive consecutive IDs in original order.
    pub fn subtopology(&self, kept_edges: &[EdgeId]) -> Result<Self, GraphError> {
        let mut keep = vec![false; self.internal_edge_count()];
        for id in kept_edges {
            *keep
                .get_mut(id.index())
                .ok_or(GraphError::UnknownEdge(id.index()))? = true;
        }
        let mut subgraph = Self::new();
        for vertex in self.vertices() {
            subgraph.add_decorated_vertex(self.0.vertex_decoration(vertex));
        }
        subgraph.0.external.clone_from(&self.0.external);
        for (id, edge) in self.internal_edges() {
            if keep[id.index()] {
                subgraph.add_internal_edge(edge.clone())?;
            }
        }
        Ok(subgraph)
    }

    pub(super) fn topology(&self) -> &Topology {
        &self.0
    }

    fn require_vertex(&self, vertex: VertexId) -> Result<(), GraphError> {
        if vertex.index() < self.vertex_count() {
            Ok(())
        } else {
            Err(GraphError::UnknownVertex(vertex.index()))
        }
    }
}

impl Topology {
    pub(super) fn vertex_count(&self) -> usize {
        self.incidence.len()
    }

    pub(super) fn vertex_decoration(&self, vertex: VertexId) -> VertexDecoration {
        self.vertex_decorations[vertex.index()]
    }

    pub(super) fn internal_edge_count(&self) -> usize {
        self.internal.len()
    }

    pub(super) fn external_leg_count(&self) -> usize {
        self.external.len()
    }

    pub(super) fn vertices(&self) -> impl ExactSizeIterator<Item = VertexId> + use<> {
        (0..self.vertex_count()).map(VertexId)
    }

    pub(super) fn internal_edges(&self) -> impl ExactSizeIterator<Item = (EdgeId, &InternalEdge)> {
        self.internal
            .iter()
            .enumerate()
            .map(|(i, edge)| (EdgeId(i), edge))
    }

    pub(super) fn external_legs(&self) -> impl ExactSizeIterator<Item = &ExternalLeg> {
        self.external.iter()
    }

    /// Connected components of the internal multigraph, including isolated vertices.
    pub(super) fn connected_components(&self) -> Vec<Vec<VertexId>> {
        let mut components = Vec::new();
        let mut seen = vec![false; self.vertex_count()];
        for vertex in self.vertices() {
            if std::mem::replace(&mut seen[vertex.index()], true) {
                continue;
            }
            let mut pending = vec![vertex];
            let mut component = Vec::new();
            while let Some(current) = pending.pop() {
                component.push(current);
                for (_, edge) in self.incident_edges(current) {
                    let next = edge.opposite_end(current);
                    if !std::mem::replace(&mut seen[next.index()], true) {
                        pending.push(next);
                    }
                }
            }
            component.sort_unstable();
            components.push(component);
        }
        components
    }

    /// The dimension of the cycle space, `E - V + C`.
    pub(super) fn loop_number(&self) -> usize {
        self.internal_edge_count() - (self.vertex_count() - self.connected_components().len())
    }

    pub(super) fn incident_edges(
        &self,
        vertex: VertexId,
    ) -> impl DoubleEndedIterator<Item = (EdgeId, &InternalEdge)> {
        self.incidence[vertex.index()]
            .iter()
            .map(|&id| (id, &self.internal[id.index()]))
    }
}

struct BridgeSearch<'a> {
    graph: &'a Topology,
    discovered: Vec<Option<usize>>,
    time: usize,
    bridges: Vec<EdgeId>,
}

impl<'a> BridgeSearch<'a> {
    fn new(graph: &'a Topology) -> Self {
        Self {
            graph,
            discovered: vec![None; graph.vertex_count()],
            time: 0,
            bridges: Vec::new(),
        }
    }

    fn run(mut self) -> Vec<EdgeId> {
        for vertex in self.graph.vertices() {
            if self.discovered[vertex.index()].is_none() {
                self.visit(vertex, None);
            }
        }
        self.bridges.sort_unstable();
        self.bridges
    }

    fn visit(&mut self, vertex: VertexId, parent_edge: Option<EdgeId>) -> usize {
        let entry = self.time;
        self.time += 1;
        self.discovered[vertex.index()] = Some(entry);
        let mut low = entry;
        for (id, edge) in self.graph.incident_edges(vertex) {
            if Some(id) == parent_edge {
                continue;
            }
            let neighbor = edge.opposite_end(vertex);
            let reachable = match self.discovered[neighbor.index()] {
                Some(known) => known,
                None => {
                    let child_low = self.visit(neighbor, Some(id));
                    if child_low > entry {
                        self.bridges.push(id);
                    }
                    child_low
                }
            };
            low = low.min(reachable);
        }
        low
    }
}

impl FeynmanGraph {
    /// Parses a directed Graphviz DOT document into a Feynman graph.
    ///
    /// Internal edges are inserted in ascending `id` order. The internal
    /// multigraph must be nonempty; disconnected diagrams are accepted.
    /// `lmb_id` values, when present, must describe a complete
    /// loop-momentum basis for every component; they are stored as hints only
    /// and never change the canonical graph key.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::DotSyntax`] for malformed DOT and
    /// [`GraphError::DotGraph`] for structurally invalid diagrams (external
    /// vertices with zero or several edges, duplicate edge ids, or an
    /// incomplete loop-momentum basis).
    pub fn from_dot(dot: &str) -> Result<Self, GraphError> {
        convert(super::dot::parse(dot)?)
    }
}

fn convert(document: DotDocument) -> Result<FeynmanGraph, GraphError> {
    let external: Vec<bool> = document
        .nodes
        .iter()
        .map(|node| is_external(&node.attrs))
        .collect();
    let origin = document
        .nodes
        .first()
        .map_or((1, 1), |node| (node.line, node.column));
    let node_index: BTreeMap<&str, usize> = document
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.name.as_str(), index))
        .collect();
    let mut internal_index = BTreeMap::new();
    let mut internal_nodes = Vec::new();
    for (index, node) in document.nodes.iter().enumerate() {
        if !external[index] {
            internal_index.insert(node.name.as_str(), internal_nodes.len());
            internal_nodes.push(index);
        }
    }
    if internal_nodes.is_empty() {
        return Err(invalid_graph(
            origin,
            "the graph has no interaction vertices",
        ));
    }

    let mut external_degree = vec![0usize; document.nodes.len()];
    for edge in &document.edges {
        let from = node_index[edge.from.as_str()];
        let to = node_index[edge.to.as_str()];
        if external[from] && external[to] {
            return Err(invalid_graph(
                (edge.line, edge.column),
                "an edge cannot join two external vertices",
            ));
        }
        for end in [from, to] {
            if external[end] {
                external_degree[end] += 1;
            }
        }
    }
    for (index, node) in document.nodes.iter().enumerate() {
        if external[index] && external_degree[index] != 1 {
            return Err(invalid_graph(
                (node.line, node.column),
                format!(
                    "external vertex {:?} has {} incident edges; exactly one is required",
                    node.name, external_degree[index]
                ),
            ));
        }
    }

    let mut graph = FeynmanGraph::new();
    let mut vertices = Vec::with_capacity(internal_nodes.len());
    for &index in &internal_nodes {
        let node = &document.nodes[index];
        vertices.push(graph.add_colored_vertex(vertex_rule(node)?));
    }
    let vertex_of = |index: usize| vertices[internal_index[document.nodes[index].name.as_str()]];

    let mut pending = Vec::new();
    for edge in document.edges {
        let from = node_index[edge.from.as_str()];
        let to = node_index[edge.to.as_str()];
        match (external[from], external[to]) {
            (true, false) | (false, true) => {
                let (external_node, internal_node) = if external[from] {
                    (from, to)
                } else {
                    (to, from)
                };
                let leg_node = &document.nodes[external_node];
                let momentum = edge
                    .attrs
                    .get("momentum")
                    .or_else(|| leg_node.attrs.get("momentum"))
                    .cloned()
                    .unwrap_or_else(|| leg_node.name.clone());
                let mass = mass_squared(&edge.attrs, Some(&leg_node.attrs))?;
                let mut leg = ExternalLeg::new(vertex_of(internal_node), momentum, mass);
                if let Some(particle) = edge.attrs.get("particle").filter(|tag| !tag.is_empty()) {
                    leg = leg.with_particle(particle.clone());
                }
                if from != external_node {
                    leg = leg.outgoing();
                }
                graph.attach_external_leg(leg)?;
            }
            (false, false) => {
                let id = optional_index(&edge.attrs, "id", edge.line, edge.column)?;
                let lmb_id = optional_index(&edge.attrs, "lmb_id", edge.line, edge.column)?;
                let particle = edge
                    .attrs
                    .get("particle")
                    .filter(|tag| !tag.is_empty())
                    .cloned();
                let mass = mass_squared(&edge.attrs, None)?;
                let (mut from_vertex, mut to_vertex) = (vertex_of(from), vertex_of(to));
                let direction = edge.attrs.get("dir").map(String::as_str);
                let directed = match direction {
                    None | Some("none") => false,
                    Some("forward") => true,
                    Some("back") => {
                        mem::swap(&mut from_vertex, &mut to_vertex);
                        true
                    }
                    Some(other) => {
                        return Err(invalid_graph(
                            (edge.line, edge.column),
                            format!("unsupported dir={other:?}; expected forward, back, or none"),
                        ));
                    }
                };
                pending.push(PendingEdge {
                    from: from_vertex,
                    to: to_vertex,
                    mass,
                    particle,
                    directed,
                    id,
                    lmb_id,
                    line: edge.line,
                    column: edge.column,
                });
            }
            (true, true) => unreachable!("rejected while counting external degree"),
        }
    }

    order_by_id(&mut pending)?;
    let mut loop_edges = Vec::new();
    for edge in pending {
        let mut internal = InternalEdge::new(edge.from, edge.to, edge.mass);
        if let Some(particle) = edge.particle {
            internal = internal.with_particle(particle);
        }
        if edge.directed {
            internal = internal.directed();
        }
        if let Some(slot) = edge.lmb_id {
            internal = internal.with_loop_momentum(slot);
        }
        let id = graph.add_internal_edge(internal)?;
        if let Some(slot) = edge.lmb_id {
            loop_edges.push((id, slot, edge.line, edge.column));
        }
    }

    if !loop_edges.is_empty() {
        let location = loop_edges
            .first()
            .map_or((1, 1), |&(_, _, line, column)| (line, column));
        let loops = graph.loop_number();
        if loop_edges.len() != loops {
            return Err(invalid_graph(
                location,
                format!(
                    "lmb_id labels {} edges but the graph has {loops} loops",
                    loop_edges.len()
                ),
            ));
        }
        let mut seen = vec![false; loops];
        for &(_, slot, line, column) in &loop_edges {
            let Some(entry) = seen.get_mut(slot) else {
                return Err(invalid_graph(
                    (line, column),
                    format!("lmb_id {slot} is outside the loop range 0..{loops}"),
                ));
            };
            if mem::replace(entry, true) {
                return Err(invalid_graph(
                    (line, column),
                    format!("duplicate lmb_id {slot}"),
                ));
            }
        }
        let kept: Vec<_> = graph
            .internal_edges()
            .map(|(id, _)| id)
            .filter(|id| !loop_edges.iter().any(|(edge, ..)| *edge == *id))
            .collect();
        let tree = graph.subtopology(&kept)?;
        let components = graph.connected_components().len();
        if tree.connected_components().len() != components
            || tree.internal_edge_count() != graph.vertex_count().saturating_sub(components)
        {
            return Err(invalid_graph(
                location,
                "the lmb_id edges do not form a complete loop-momentum basis",
            ));
        }
    }
    Ok(graph)
}

struct PendingEdge {
    from: super::VertexId,
    to: super::VertexId,
    mass: Expr,
    particle: Option<String>,
    directed: bool,
    id: Option<usize>,
    lmb_id: Option<usize>,
    line: usize,
    column: usize,
}

fn order_by_id(edges: &mut [PendingEdge]) -> Result<(), GraphError> {
    let labelled = edges.iter().filter(|edge| edge.id.is_some()).count();
    if labelled == 0 {
        return Ok(());
    }
    if labelled != edges.len() {
        let edge = edges
            .iter()
            .find(|edge| edge.id.is_none())
            .expect("mixed ids");
        return Err(invalid_graph(
            (edge.line, edge.column),
            "edge id must be supplied on every internal edge or on none of them",
        ));
    }
    edges.sort_by_key(|edge| edge.id.expect("id present on every edge"));
    for pair in edges.windows(2) {
        if pair[0].id == pair[1].id {
            return Err(invalid_graph(
                (pair[1].line, pair[1].column),
                format!("duplicate internal edge id {}", pair[1].id.expect("id")),
            ));
        }
    }
    Ok(())
}

fn is_external(attrs: &Attrs) -> bool {
    flag(attrs, "external")
        || flag(attrs, "is_external")
        || attrs.get("style").is_some_and(|style| {
            style.split([' ', ',']).any(|part| {
                part.eq_ignore_ascii_case("invis") || part.eq_ignore_ascii_case("invisible")
            })
        })
}

fn flag(attrs: &Attrs, key: &str) -> bool {
    attrs.get(key).is_some_and(|value| {
        value.eq_ignore_ascii_case("true") || value.eq_ignore_ascii_case("yes") || value == "1"
    })
}

fn vertex_rule(node: &NodeDef) -> Result<Option<usize>, GraphError> {
    for key in ["int_id", "vertex_rule", "rule"] {
        if let Some(raw) = node.attrs.get(key) {
            return index_value(raw, key, node.line, node.column).map(Some);
        }
    }
    Ok(None)
}

fn optional_index(
    attrs: &Attrs,
    key: &str,
    line: usize,
    column: usize,
) -> Result<Option<usize>, GraphError> {
    attrs
        .get(key)
        .map(|raw| index_value(raw, key, line, column))
        .transpose()
}

fn index_value(raw: &str, key: &str, line: usize, column: usize) -> Result<usize, GraphError> {
    raw.parse::<usize>().map_err(|_| {
        invalid_graph(
            (line, column),
            format!("{key} must be a non-negative integer, got {raw:?}"),
        )
    })
}

fn mass_squared(edge: &Attrs, fallback: Option<&Attrs>) -> Result<Expr, GraphError> {
    for attrs in [Some(edge), fallback].into_iter().flatten() {
        if let Some(raw) = attrs.get("mass_squared").or_else(|| attrs.get("mass")) {
            return parse_mass(raw);
        }
    }
    Ok(Expr::integer(0))
}

fn parse_mass(raw: &str) -> Result<Expr, GraphError> {
    let text = raw.trim();
    if let Ok(value) = text.parse::<i64>() {
        return Ok(Expr::integer(value));
    }
    if let Some((numerator, denominator)) = text.split_once('/')
        && let (Ok(numerator), Ok(denominator)) = (
            numerator.trim().parse::<i64>(),
            denominator.trim().parse::<i64>(),
        )
    {
        return Expr::rational(numerator, denominator)
            .map_err(|_| invalid_graph((1, 1), format!("invalid mass expression {raw:?}")));
    }
    if let Some((base, exponent)) = text.split_once('^')
        && is_symbol_name(base.trim())
        && let Ok(exponent) = exponent.trim().parse::<i64>()
    {
        return Expr::pow(Expr::symbol(base.trim()), exponent)
            .map_err(|_| invalid_graph((1, 1), format!("invalid mass expression {raw:?}")));
    }
    if is_symbol_name(text) {
        return Ok(Expr::symbol(text));
    }
    Err(invalid_graph(
        (1, 1),
        format!(
            "mass must be an integer, a rational, a symbol name, or a symbol power, got {raw:?}"
        ),
    ))
}

fn is_symbol_name(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_alphabetic() || first == '_')
        && chars.all(|character| character.is_alphanumeric() || character == '_')
}

fn invalid_graph(location: (usize, usize), message: impl Into<String>) -> GraphError {
    GraphError::DotGraph {
        line: location.0,
        column: location.1,
        message: message.into(),
    }
}
