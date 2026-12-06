//! Acyclic directed mixed graphs and separation in their latent projections.

use std::collections::BTreeSet;

use thiserror::Error;

/// A directed acyclic graph with optional bidirected edges between distinct vertices.
/// Bows (both an arrow and a bidirected edge on the same pair) are allowed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Admg {
    labels: Vec<String>,
    parents: Vec<Nodes>,
    spouses: Vec<Nodes>,
    order: Vec<Node>,
}

/// An invalid graph or separation query.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum GraphError {
    #[error("duplicate vertex {0:?}")]
    DuplicateVertex(String),
    #[error("unknown vertex {0:?}")]
    UnknownVertex(String),
    #[error("self-edge at {0:?}")]
    SelfEdge(String),
    #[error("the directed edges contain a cycle")]
    DirectedCycle,
    #[error("the query sets must be disjoint; overlap at {0:?}")]
    OverlappingQuery(String),
    #[error("d-separation requires a graph without bidirected edges; use m-separation")]
    NotDag,
}

impl Admg {
    /// Constructs a graph. Vertex labels must be distinct; repeated edges coalesce.
    /// Directed pairs are ordered `(parent, child)`; bidirected pairs are unordered.
    pub fn new(
        vertices: &[&str],
        directed: &[(&str, &str)],
        bidirected: &[(&str, &str)],
    ) -> Result<Self, GraphError> {
        let mut names = BTreeSet::new();
        for &name in vertices {
            if !names.insert(name) {
                return Err(GraphError::DuplicateVertex(name.to_owned()));
            }
        }
        let mut graph = Self {
            labels: vertices.iter().map(|name| (*name).to_owned()).collect(),
            parents: vec![Nodes::new(); vertices.len()],
            spouses: vec![Nodes::new(); vertices.len()],
            order: Vec::new(),
        };
        for &(from, to) in directed {
            let (parent, child) = graph.edge_endpoints(from, to)?;
            graph.parents[child].insert(parent);
        }
        for &(left, right) in bidirected {
            let (a, b) = graph.edge_endpoints(left, right)?;
            graph.spouses[a].insert(b);
            graph.spouses[b].insert(a);
        }
        graph.order = topological_order(&graph.parents)?;
        Ok(graph)
    }

    /// Returns vertex labels in construction order.
    pub fn vertices(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.labels.iter().map(String::as_str)
    }

    /// Iterates over `(parent, child)` pairs.
    pub fn directed_edges(&self) -> impl Iterator<Item = (&str, &str)> + '_ {
        self.directed_edges_indexed()
            .map(|(from, to)| (self.label(from), self.label(to)))
    }

    /// Iterates over bidirected edges once each.
    pub fn bidirected_edges(&self) -> impl Iterator<Item = (&str, &str)> + '_ {
        self.bidirected_edges_indexed()
            .map(|(left, right)| (self.label(left), self.label(right)))
    }

    /// Tests d-separation among disjoint vertex sets in a DAG.
    pub fn d_separated(&self, x: &[&str], y: &[&str], given: &[&str]) -> Result<bool, GraphError> {
        if self.spouses.iter().any(|spouses| !spouses.is_empty()) {
            return Err(GraphError::NotDag);
        }
        self.m_separated(x, y, given)
    }

    /// Tests m-separation among disjoint vertex sets in an ADMG.
    /// In the directed ancestral graph of all query vertices, collider-connected
    /// vertices form undirected cliques: each district together with its parents.
    /// Remove the conditioned vertices before testing connectivity in this augmentation.
    pub fn m_separated(&self, x: &[&str], y: &[&str], given: &[&str]) -> Result<bool, GraphError> {
        let x = self.nodes_named(x)?;
        let y = self.nodes_named(y)?;
        let given = self.nodes_named(given)?;
        self.check_disjoint(&x, &y)?;
        self.check_disjoint(&x, &given)?;
        self.check_disjoint(&y, &given)?;
        Ok(self.view().m_separated(&x, &y, &given))
    }

    pub(super) fn exchange_observation(
        &self,
        outcomes: &Nodes,
        interventions: &Nodes,
        observation: Node,
        given: &Nodes,
    ) -> bool {
        let mut graph = self.clone();
        for (node, parents) in graph.parents.iter_mut().enumerate() {
            if interventions.contains(&node) {
                parents.clear();
            } else {
                parents.remove(&observation);
            }
        }
        for (node, spouses) in graph.spouses.iter_mut().enumerate() {
            if interventions.contains(&node) {
                spouses.clear();
            } else {
                spouses.retain(|spouse| !interventions.contains(spouse));
            }
        }
        let mut conditioning = interventions | given;
        conditioning.remove(&observation);
        graph
            .view()
            .m_separated(outcomes, &Nodes::from([observation]), &conditioning)
    }

    pub(super) fn nodes_named(&self, labels: &[&str]) -> Result<Nodes, GraphError> {
        labels.iter().map(|label| self.node(label)).collect()
    }

    pub(super) fn check_disjoint(&self, left: &Nodes, right: &Nodes) -> Result<(), GraphError> {
        match left.intersection(right).next() {
            Some(&node) => Err(GraphError::OverlappingQuery(self.label(node).to_owned())),
            None => Ok(()),
        }
    }

    pub(super) fn label(&self, node: Node) -> &str {
        &self.labels[node]
    }

    pub(super) fn view(&self) -> GraphView<'_> {
        GraphView {
            graph: self,
            nodes: (0..self.labels.len()).collect(),
        }
    }

    fn edge_endpoints(&self, from: &str, to: &str) -> Result<(Node, Node), GraphError> {
        let (from_index, to_index) = (self.node(from)?, self.node(to)?);
        if from_index == to_index {
            return Err(GraphError::SelfEdge(from.to_owned()));
        }
        Ok((from_index, to_index))
    }

    fn node(&self, label: &str) -> Result<Node, GraphError> {
        self.labels
            .iter()
            .position(|name| name == label)
            .ok_or_else(|| GraphError::UnknownVertex(label.to_owned()))
    }

    fn directed_edges_indexed(&self) -> impl Iterator<Item = (Node, Node)> + '_ {
        self.parents
            .iter()
            .enumerate()
            .flat_map(|(child, parents)| parents.iter().map(move |&parent| (parent, child)))
    }

    fn bidirected_edges_indexed(&self) -> impl Iterator<Item = (Node, Node)> + '_ {
        self.spouses.iter().enumerate().flat_map(|(left, spouses)| {
            spouses.range((left + 1)..).map(move |&right| (left, right))
        })
    }
}

pub(super) type Node = usize;
pub(super) type Nodes = BTreeSet<Node>;

/// An induced subgraph with stable vertex identities inherited from its original ADMG.
pub(super) struct GraphView<'g> {
    graph: &'g Admg,
    nodes: Nodes,
}

impl<'g> GraphView<'g> {
    pub(super) fn nodes(&self) -> &Nodes {
        &self.nodes
    }

    pub(super) fn retain(&self, nodes: Nodes) -> Self {
        debug_assert!(nodes.is_subset(&self.nodes));
        Self {
            graph: self.graph,
            nodes,
        }
    }

    pub(super) fn label(&self, node: Node) -> &'g str {
        self.graph.label(node)
    }

    pub(super) fn order(&self) -> impl DoubleEndedIterator<Item = Node> + '_ {
        self.graph
            .order
            .iter()
            .copied()
            .filter(|node| self.nodes.contains(node))
    }

    fn m_separated(&self, x: &Nodes, y: &Nodes, given: &Nodes) -> bool {
        let query = x.iter().chain(y).chain(given).copied().collect();
        self.retain(self.ancestors(&query))
            .augmented_separation(x, y, given)
    }

    pub(super) fn ancestors(&self, nodes: &Nodes) -> Nodes {
        let mut ancestors = nodes.clone();
        let mut pending: Vec<_> = nodes.iter().copied().collect();
        while let Some(node) = pending.pop() {
            for &parent in self.graph.parents[node].intersection(&self.nodes) {
                if ancestors.insert(parent) {
                    pending.push(parent);
                }
            }
        }
        ancestors
    }

    pub(super) fn districts(&self) -> Vec<Nodes> {
        let mut remaining = self.nodes.clone();
        let mut districts = Vec::new();
        while let Some(root) = remaining.pop_first() {
            let mut district = Nodes::from([root]);
            let mut pending = vec![root];
            while let Some(node) = pending.pop() {
                for &neighbor in &self.graph.spouses[node] {
                    if remaining.remove(&neighbor) {
                        district.insert(neighbor);
                        pending.push(neighbor);
                    }
                }
            }
            districts.push(district);
        }
        districts
    }

    pub(super) fn hedge_forests(&self, smaller: &Self, roots: &Nodes) -> (Admg, Admg) {
        let inner = smaller.forest_arrows(roots, Vec::new());
        let outer = self.forest_arrows(roots, inner.clone());
        (self.forest_with(&outer), smaller.forest_with(&inner))
    }

    fn forest_arrows(&self, roots: &Nodes, mut arrows: Vec<(Node, Node)>) -> Vec<(Node, Node)> {
        let mut reached = roots.clone();
        reached.extend(arrows.iter().map(|&(parent, _)| parent));
        for child in self.order().rev() {
            if reached.contains(&child) {
                for &parent in self.graph.parents[child].intersection(&self.nodes) {
                    if reached.insert(parent) {
                        arrows.push((parent, child));
                    }
                }
            }
        }
        assert_eq!(reached, self.nodes, "a hedge vertex must reach a root");
        arrows
    }

    fn forest_with(&self, arrows: &[(Node, Node)]) -> Admg {
        let vertices: Vec<_> = self.nodes.iter().map(|&node| self.label(node)).collect();
        let directed: Vec<_> = arrows
            .iter()
            .map(|&(parent, child)| (self.label(parent), self.label(child)))
            .collect();
        let bidirected: Vec<_> = self
            .graph
            .bidirected_edges_indexed()
            .filter(|(left, right)| self.nodes.contains(left) && self.nodes.contains(right))
            .map(|(left, right)| (self.label(left), self.label(right)))
            .collect();
        Admg::new(&vertices, &directed, &bidirected).expect("a subgraph of an ADMG is an ADMG")
    }

    fn augmented_separation(&self, x: &Nodes, y: &Nodes, given: &Nodes) -> bool {
        let mut adjacency = vec![Vec::new(); self.graph.labels.len()];
        for district in self.districts() {
            let family: Nodes =
                district
                    .iter()
                    .copied()
                    .chain(district.iter().flat_map(|&node| {
                        self.graph.parents[node].intersection(&self.nodes).copied()
                    }))
                    .collect();
            let mut visible = family.difference(given).copied();
            // A star preserves connectivity of the clique after removing conditioned vertices.
            if let Some(hub) = visible.next() {
                for other in visible {
                    adjacency[hub].push(other);
                    adjacency[other].push(hub);
                }
            }
        }
        let mut pending: Vec<_> = x.iter().copied().collect();
        let mut seen = x.clone();
        while let Some(node) = pending.pop() {
            if y.contains(&node) {
                return false;
            }
            pending.extend(
                adjacency[node]
                    .iter()
                    .copied()
                    .filter(|&next| seen.insert(next)),
            );
        }
        true
    }
}

fn topological_order(parents: &[Nodes]) -> Result<Vec<Node>, GraphError> {
    let mut children = vec![Vec::new(); parents.len()];
    let mut indegree: Vec<_> = parents.iter().map(Nodes::len).collect();
    let mut ready = Nodes::new();
    for (node, sources) in parents.iter().enumerate() {
        for &parent in sources {
            children[parent].push(node);
        }
        if sources.is_empty() {
            ready.insert(node);
        }
    }
    let mut order = Vec::with_capacity(parents.len());
    while let Some(next) = ready.pop_first() {
        order.push(next);
        for &child in &children[next] {
            indegree[child] -= 1;
            if indegree[child] == 0 {
                ready.insert(child);
            }
        }
    }
    if order.len() == parents.len() {
        Ok(order)
    } else {
        Err(GraphError::DirectedCycle)
    }
}
