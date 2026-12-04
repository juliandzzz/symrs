use num_rational::BigRational;
use symrs_algebra::RationalFunction;
use symrs_core::Expr;

use super::{
    GraphError,
    topology::{EdgeId, Topology, VertexId},
};
use crate::ibp::Propagator;

/// An edge momentum in an integer loop and external momentum basis.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoutedEdge {
    loop_coefficients: Vec<i32>,
    external_coefficients: Vec<i32>,
    mass_squared: Expr,
}

impl RoutedEdge {
    pub fn loop_coefficients(&self) -> &[i32] {
        &self.loop_coefficients
    }

    pub fn external_coefficients(&self) -> &[i32] {
        &self.external_coefficients
    }

    pub fn mass_squared(&self) -> &Expr {
        &self.mass_squared
    }

    fn to_propagator(&self, edge: usize) -> Result<Propagator, GraphError> {
        let lift = |coefficients: &[i32]| coefficients.iter().copied().map(integer).collect();
        let mass = RationalFunction::from_expr_algebraic(self.mass_squared())
            .map_err(|source| GraphError::PropagatorMass { edge, source })?;
        Ok(Propagator::new(
            lift(self.loop_coefficients()),
            lift(self.external_coefficients()),
            mass,
        ))
    }
}

/// Spanning-tree routing in edge-ID order, with fundamental loop momenta
/// `l_1, ..., l_L` and the last attached external momentum eliminated.
#[derive(Clone, Debug)]
pub struct MomentumRouting {
    edges: Vec<RoutedEdge>,
    loop_count: usize,
    external_names: Vec<String>,
}

impl MomentumRouting {
    pub fn loop_count(&self) -> usize {
        self.loop_count
    }

    /// Independent incoming momenta in the order of the external coefficients.
    pub fn external_momenta(&self) -> impl ExactSizeIterator<Item = &str> {
        self.external_names.iter().map(String::as_str)
    }

    pub fn edges(&self) -> impl ExactSizeIterator<Item = &RoutedEdge> {
        self.edges.iter()
    }

    pub fn edge(&self, id: EdgeId) -> Option<&RoutedEdge> {
        self.edges.get(id.index())
    }

    /// Converts the routed lines to IBP denominators `q^2 - m^2` in edge-ID
    /// order. As with IBP itself, masses must be algebraic rational functions.
    pub fn to_propagators(&self) -> Result<Vec<Propagator>, GraphError> {
        self.edges()
            .enumerate()
            .map(|(index, edge)| edge.to_propagator(index))
            .collect()
    }

    pub(super) fn conserves_momentum(&self, graph: &Topology) -> bool {
        if self.edges().len() != graph.internal_edge_count()
            || self.loop_count() != graph.loop_number()
            || !self.external_momenta().eq(external_basis(graph))
        {
            return false;
        }
        let mut balances = external_sources(graph, self.loop_count());
        for ((_, edge), routed) in graph.internal_edges().zip(self.edges()) {
            if edge.mass_squared() != routed.mass_squared() {
                return false;
            }
            let (tail, head) = edge.endpoints();
            if tail != head {
                for (i, &coeff) in routed
                    .loop_coefficients()
                    .iter()
                    .chain(routed.external_coefficients())
                    .enumerate()
                {
                    balances[tail.index()][i] -= coeff;
                    balances[head.index()][i] += coeff;
                }
            }
        }
        balances.iter().flatten().all(|&entry| entry == 0)
    }

    pub(super) fn from_topology(graph: &Topology) -> Result<Self, GraphError> {
        let tree = SpanningTree::grow(graph)?;
        let loop_count = graph.internal_edge_count() - tree.branches.len();
        let mut balances = external_sources(graph, loop_count);
        let width = loop_count + external_basis(graph).len();
        let mut momenta = vec![vec![0; width]; graph.internal_edge_count()];
        let chords = graph
            .internal_edges()
            .filter(|(id, _)| !tree.used[id.index()]);
        for (index, (id, edge)) in chords.enumerate() {
            momenta[id.index()][index] = 1;
            let (tail, head) = edge.endpoints();
            balances[tail.index()][index] -= 1;
            balances[head.index()][index] += 1;
        }
        for branch in tree.branches.iter().rev() {
            // After its descendants are summed out, this vertex has only one
            // unknown incident momentum: the edge to its parent.
            for i in 0..width {
                let child_balance = balances[branch.child.index()][i];
                momenta[branch.edge.index()][i] = branch.outward_sign * child_balance;
                balances[branch.parent.index()][i] += child_balance;
            }
        }
        let routing = Self {
            edges: graph
                .internal_edges()
                .zip(momenta)
                .map(|((_, edge), mut loop_coefficients)| {
                    let external_coefficients = loop_coefficients.split_off(loop_count);
                    RoutedEdge {
                        loop_coefficients,
                        external_coefficients,
                        mass_squared: edge.mass_squared().clone(),
                    }
                })
                .collect(),
            loop_count,
            external_names: external_basis(graph).map(str::to_owned).collect(),
        };
        debug_assert!(routing.conserves_momentum(graph));
        Ok(routing)
    }
}

struct Branch {
    parent: VertexId,
    child: VertexId,
    edge: EdgeId,
    outward_sign: i32,
}

struct SpanningTree {
    branches: Vec<Branch>,
    used: Vec<bool>,
}

impl SpanningTree {
    fn grow(graph: &Topology) -> Result<Self, GraphError> {
        let root = graph
            .vertices()
            .next()
            .ok_or(GraphError::DisconnectedRouting)?;
        let mut visited = vec![false; graph.vertex_count()];
        visited[root.index()] = true;
        let mut order = vec![root];
        let mut tree = Self {
            branches: Vec::new(),
            used: vec![false; graph.internal_edge_count()],
        };
        let mut cursor = 0;
        while let Some(&parent) = order.get(cursor) {
            cursor += 1;
            for (id, edge) in graph.incident_edges(parent).rev() {
                let child = edge.opposite_end(parent);
                if std::mem::replace(&mut visited[child.index()], true) {
                    continue;
                }
                order.push(child);
                tree.used[id.index()] = true;
                tree.branches.push(Branch {
                    parent,
                    child,
                    edge: id,
                    outward_sign: if edge.endpoints().0 == child { 1 } else { -1 },
                });
            }
        }
        if order.len() == graph.vertex_count() {
            Ok(tree)
        } else {
            Err(GraphError::DisconnectedRouting)
        }
    }
}

fn external_basis(graph: &Topology) -> impl ExactSizeIterator<Item = &str> {
    graph
        .external_legs()
        .take(graph.external_leg_count().saturating_sub(1))
        .map(|leg| leg.momentum_name())
}

fn external_sources(graph: &Topology, loop_count: usize) -> Vec<Vec<i32>> {
    let external_count = external_basis(graph).len();
    let mut balances = vec![vec![0; loop_count + external_count]; graph.vertex_count()];
    for (i, leg) in graph.external_legs().enumerate() {
        let row = &mut balances[leg.vertex().index()];
        if i < external_count {
            row[loop_count + i] += 1;
        } else {
            for coefficient in &mut row[loop_count..] {
                *coefficient -= 1;
            }
        }
    }
    balances
}

fn integer(n: i32) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(n.into()))
}
