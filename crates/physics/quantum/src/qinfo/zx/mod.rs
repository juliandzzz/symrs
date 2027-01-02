//! Exact scalar-aware ZX diagrams, circuit lowering and local graph rewriting.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use symrs::math::SymbolicMatrixError;
use symrs_core::{BudgetExceeded, DomainCondition, ExactConstant, Expr, ExprError, WorkGuard};
use thiserror::Error;

use super::circuit::{Circuit, CircuitError, Gate};
use super::spectrum::{AngleError, Phase};

mod contraction;
pub mod pyzx;
mod t_count;

pub use pyzx::PyzxError;
pub use t_count::{ZxCliffordTError, ZxTCountOptimization};

const MAX_BOUNDARIES: usize = 128;
const MAX_VERTICES: usize = 1024;
const MAX_EDGES: usize = 4096;
const MAX_SCALAR_EXPONENT: u32 = 4096;

/// Stable identifier within one diagram. Rewrites never reassign removed identifiers.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct VertexId(usize);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpiderColor {
    Z,
    X,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EdgeKind {
    Plain,
    Hadamard,
}

/// A local tensor identity, oriented towards smaller diagrams.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ZxRule {
    SpiderFusion,
    IdentityRemoval,
    Copy,
    Hopf,
    Bialgebra,
    LocalComplementation,
    Pivot,
}

/// A multigraph of normalized-Hadamard tensors with ordered input/output ports.
#[derive(Clone, Debug)]
pub struct ZxDiagram {
    inputs: usize,
    outputs: usize,
    spiders: Vec<Option<Spider>>,
    edges: Vec<Edge>,
    scalar: Scalar,
    conditions: Vec<DomainCondition>,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ZxError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("at most {MAX_BOUNDARIES} total boundary ports are supported")]
    BoundaryLimit,
    #[error("boundary wire index {index} is outside 0..{count}")]
    InvalidBoundaryIndex { index: usize, count: usize },
    #[error("unknown or removed vertex {0:?}")]
    InvalidVertex(VertexId),
    #[error("vertex {0:?} is a boundary, not a spider")]
    ExpectedSpider(VertexId),
    #[error("boundary vertex {0:?} must have exactly one incident edge")]
    BoundaryDegree(VertexId),
    #[error("at most {MAX_VERTICES} vertex identifiers can be issued per diagram")]
    VertexLimit,
    #[error("at most {MAX_EDGES} simultaneous edges are supported")]
    EdgeLimit,
    #[error("ZX scalars are limited to at most {MAX_SCALAR_EXPONENT} factors of √2 or its inverse")]
    ScalarLimit,
    #[error("ZX contraction exhausted its exact work budget")]
    ContractionLimit,
    #[error("the rewrite budget of {0} changes is exhausted")]
    RewriteLimit(usize),
    #[error("diagram has no circuit-form extraction on its ordered boundary wires")]
    NotCircuitForm,
    #[error(transparent)]
    Circuit(#[from] CircuitError),
    #[error(transparent)]
    Angle(#[from] AngleError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

impl ZxDiagram {
    pub fn new(inputs: usize, outputs: usize) -> Result<Self, ZxError> {
        if inputs.saturating_add(outputs) > MAX_BOUNDARIES {
            return Err(ZxError::BoundaryLimit);
        }
        Ok(Self {
            inputs,
            outputs,
            spiders: Vec::new(),
            edges: Vec::new(),
            scalar: Scalar::default(),
            conditions: Vec::new(),
        })
    }

    pub fn input(&self, index: usize) -> Result<VertexId, ZxError> {
        boundary_at(index, self.inputs, 0)
    }

    pub fn output(&self, index: usize) -> Result<VertexId, ZxError> {
        boundary_at(index, self.outputs, self.inputs)
    }

    /// Input boundary vertices in computational-basis port order.
    pub fn input_vertices(&self) -> impl ExactSizeIterator<Item = VertexId> {
        (0..self.inputs).map(VertexId)
    }

    /// Output boundary vertices in computational-basis port order.
    pub fn output_vertices(&self) -> impl ExactSizeIterator<Item = VertexId> {
        (self.inputs..self.boundary_count()).map(VertexId)
    }

    /// Live spiders and their exact phases in radians, in vertex identifier order.
    pub fn spiders(&self) -> impl Iterator<Item = (VertexId, SpiderColor, Expr)> + '_ {
        self.active_spiders()
            .map(|(id, spider)| (id, spider.color, spider.phase.to_expr()))
    }

    /// Wires with their unordered endpoints and edge kinds, including loops and parallel wires.
    pub fn edges(&self) -> impl ExactSizeIterator<Item = ([VertexId; 2], EdgeKind)> + '_ {
        self.edges.iter().map(|edge| (edge.vertices, edge.kind))
    }

    /// Returns `(k, angle)` for the scalar `(√2)^k exp(i angle)`.
    pub fn global_scalar(&self) -> (i32, Expr) {
        (self.scalar.exponent, self.scalar.phase.to_expr())
    }

    /// Adds an exact real phase angle in radians, modulo 2π.
    pub fn add_spider(&mut self, color: SpiderColor, angle: Expr) -> Result<VertexId, ZxError> {
        Phase::check_input(&angle)?;
        let vertex = self.insert_spider(color, Phase::from_expr(&angle))?;
        self.conditions.extend_from_slice(angle.domain_conditions());
        Ok(vertex)
    }

    /// Adds a phase measured in exact rational multiples of π.
    pub fn add_pi_spider(
        &mut self,
        color: SpiderColor,
        turns: BigRational,
    ) -> Result<VertexId, ZxError> {
        self.add_spider(
            color,
            Expr::mul([
                Expr::from_rational(turns)?,
                Expr::exact_constant(ExactConstant::Pi),
            ]),
        )
    }

    /// Adds a wire; parallel edges and internal loops have ordinary tensor semantics.
    pub fn connect(&mut self, lhs: VertexId, rhs: VertexId, kind: EdgeKind) -> Result<(), ZxError> {
        for vertex in [lhs, rhs] {
            if self.is_boundary(vertex) {
                if lhs == rhs || self.edges.iter().any(|edge| edge.has(vertex)) {
                    return Err(ZxError::BoundaryDegree(vertex));
                }
            } else if self.spider(vertex).is_none() {
                return Err(ZxError::InvalidVertex(vertex));
            }
        }
        self.insert_edge(lhs, rhs, kind)
    }

    /// Changes a spider color and pushes a Hadamard onto each incident leg.
    pub fn color_change(&mut self, vertex: VertexId) -> Result<(), ZxError> {
        if self.is_boundary(vertex) {
            return Err(ZxError::ExpectedSpider(vertex));
        }
        let spider = self
            .spider_mut(vertex)
            .ok_or(ZxError::InvalidVertex(vertex))?;
        spider.color = spider.color.opposite();
        for edge in &mut self.edges {
            if edge.has(vertex) && !edge.is_loop() {
                edge.kind = edge.kind.toggled();
            }
        }
        Ok(())
    }

    fn insert_spider(&mut self, color: SpiderColor, phase: Phase) -> Result<VertexId, ZxError> {
        let id = self.capacity();
        if id == MAX_VERTICES {
            return Err(ZxError::VertexLimit);
        }
        self.spiders.push(Some(Spider {
            color,
            phase: phase.modulo_pi_multiple(2),
        }));
        Ok(VertexId(id))
    }

    fn insert_edge(&mut self, lhs: VertexId, rhs: VertexId, kind: EdgeKind) -> Result<(), ZxError> {
        if self.edges.len() == MAX_EDGES {
            return Err(ZxError::EdgeLimit);
        }
        self.edges.push(Edge::new(lhs, rhs, kind));
        Ok(())
    }

    fn vertex_count(&self) -> usize {
        self.boundary_count() + self.spiders.iter().flatten().count()
    }
    fn boundary_count(&self) -> usize {
        self.inputs + self.outputs
    }
    fn capacity(&self) -> usize {
        self.boundary_count() + self.spiders.len()
    }
    fn is_boundary(&self, vertex: VertexId) -> bool {
        vertex.0 < self.boundary_count()
    }

    fn spider(&self, vertex: VertexId) -> Option<&Spider> {
        let index = vertex.0.checked_sub(self.boundary_count())?;
        self.spiders.get(index)?.as_ref()
    }

    fn spider_mut(&mut self, vertex: VertexId) -> Option<&mut Spider> {
        let index = vertex.0.checked_sub(self.boundary_count())?;
        self.spiders.get_mut(index)?.as_mut()
    }

    fn active_spiders(&self) -> impl Iterator<Item = (VertexId, &Spider)> {
        let offset = self.boundary_count();
        self.spiders
            .iter()
            .enumerate()
            .filter_map(move |(index, spider)| {
                spider
                    .as_ref()
                    .map(|spider| (VertexId(offset + index), spider))
            })
    }

    fn incidents(
        &self,
        vertex: VertexId,
    ) -> impl Iterator<Item = (usize, VertexId, EdgeKind)> + '_ {
        self.edges
            .iter()
            .enumerate()
            .filter_map(move |(idx, edge)| edge.other(vertex).map(|other| (idx, other, edge.kind)))
    }

    fn add_phase(&mut self, vertex: VertexId, rhs: &Phase) {
        let spider = self
            .spider_mut(vertex)
            .expect("rewrite targets live spider");
        spider.phase = spider.phase.added(rhs).modulo_pi_multiple(2);
    }

    fn remove_spider(&mut self, vertex: VertexId) -> Spider {
        let index = vertex.0 - self.boundary_count();
        self.edges.retain(|edge| !edge.has(vertex));
        self.spiders[index]
            .take()
            .expect("rewrite removes a live spider")
    }

    fn effective_hadamard(&self, edge: Edge) -> bool {
        let [a, b] = edge
            .vertices
            .map(|v| self.spider(v).map_or(SpiderColor::Z, |spider| spider.color));
        (a != b) ^ (edge.kind == EdgeKind::Hadamard)
    }

    /// Fuses the first same-color pair connected by a plain edge.
    pub fn fuse_spiders(&mut self) -> Result<bool, ZxError> {
        self.apply_rule(ZxRule::SpiderFusion)
    }

    /// Removes the first bivalent zero-phase spider.
    pub fn remove_identities(&mut self) -> Result<bool, ZxError> {
        self.apply_rule(ZxRule::IdentityRemoval)
    }

    /// Applies a single match of the requested rule atomically.
    pub fn apply_rule(&mut self, rule: ZxRule) -> Result<bool, ZxError> {
        let mut candidate = self.clone();
        if !candidate.apply(rule)? {
            return Ok(false);
        }
        *self = candidate;
        Ok(true)
    }

    /// Rewrites to a local fixed point within 100 steps; failure leaves the diagram unchanged.
    pub fn simplify(&mut self) -> Result<usize, ZxError> {
        self.simplify_zx(100)
    }

    /// Rewrites to a local fixed point. On budget or resource failure nothing is changed.
    pub fn simplify_zx(&mut self, max_steps: usize) -> Result<usize, ZxError> {
        let mut candidate = self.clone();
        let steps = candidate.rewrite_to_fixed_point(max_steps, Self::simplify_step)?;
        *self = candidate;
        Ok(steps)
    }

    fn rewrite_to_fixed_point(
        &mut self,
        max_steps: usize,
        mut step: impl FnMut(&mut Self) -> Result<bool, ZxError>,
    ) -> Result<usize, ZxError> {
        let mut steps = WorkGuard::with_limit(Some(max_steps));
        while step(self)? {
            steps.tick().map_err(|error| match error {
                BudgetExceeded::Cancelled(reason) => ZxError::Cancelled(reason),
                BudgetExceeded::Exhausted { .. } | BudgetExceeded::Overflow => {
                    ZxError::RewriteLimit(max_steps)
                }
            })?;
        }
        Ok(steps.used())
    }

    fn simplify_step(&mut self) -> Result<bool, ZxError> {
        if self.remove_loop()? {
            return Ok(true);
        }
        for rule in [
            ZxRule::SpiderFusion,
            ZxRule::IdentityRemoval,
            ZxRule::Copy,
            ZxRule::Hopf,
            ZxRule::Bialgebra,
            ZxRule::LocalComplementation,
            ZxRule::Pivot,
        ] {
            if self.apply(rule)? {
                return Ok(true);
            }
        }
        let red = self
            .active_spiders()
            .find(|(_, spider)| spider.color == SpiderColor::X)
            .map(|(id, _)| id);
        if let Some(red) = red {
            self.color_change(red)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn apply(&mut self, rule: ZxRule) -> Result<bool, ZxError> {
        match rule {
            ZxRule::SpiderFusion => Ok(self.fuse_one()),
            ZxRule::IdentityRemoval => self.remove_identity(),
            ZxRule::Copy => self.copy_basis_state(),
            ZxRule::Hopf => self.remove_hopf_pair(),
            ZxRule::Bialgebra => self.contract_bialgebra(),
            ZxRule::LocalComplementation => self.complement(),
            ZxRule::Pivot => self.pivot(),
        }
    }

    fn remove_loop(&mut self) -> Result<bool, ZxError> {
        let Some(index) = self.edges.iter().position(|edge| edge.is_loop()) else {
            return Ok(false);
        };
        let loop_edge = self.edges.remove(index);
        if loop_edge.kind == EdgeKind::Hadamard {
            self.add_phase(loop_edge.vertices[0], &Phase::pi(1, 1));
            self.scalar.multiply(-1, &Phase::default())?;
        }
        Ok(true)
    }

    fn fuse_one(&mut self) -> bool {
        let matched = self.edges.iter().enumerate().find_map(|(idx, edge)| {
            if edge.kind != EdgeKind::Plain || edge.is_loop() {
                return None;
            }
            let [a, b] = edge.vertices;
            let first = self.spider(a)?;
            let second = self.spider(b)?;
            (first.color == second.color).then(|| (idx, a, b, second.phase.clone()))
        });
        let Some((index, keep, remove, phase)) = matched else {
            return false;
        };
        self.edges.remove(index);
        for edge in &mut self.edges {
            if edge.has(remove) {
                let [a, b] = edge.vertices.map(|id| if id == remove { keep } else { id });
                *edge = Edge::new(a, b, edge.kind);
            }
        }
        self.remove_spider(remove);
        self.add_phase(keep, &phase);
        true
    }

    fn remove_identity(&mut self) -> Result<bool, ZxError> {
        let matched = self.active_spiders().find_map(|(vertex, spider)| {
            if !spider.phase.is_zero() {
                return None;
            }
            let mut incident = self.incidents(vertex);
            let (_, a, kind_a) = incident.next()?;
            let (_, b, kind_b) = incident.next()?;
            (a != vertex && b != vertex && incident.next().is_none()).then_some((
                vertex,
                a,
                b,
                kind_a.compose(kind_b),
            ))
        });
        let Some((vertex, a, b, kind)) = matched else {
            return Ok(false);
        };
        self.remove_spider(vertex);
        self.insert_edge(a, b, kind)?;
        Ok(true)
    }

    fn copy_basis_state(&mut self) -> Result<bool, ZxError> {
        let matched = self.active_spiders().find_map(|(leaf, spider)| {
            let bit = pauli_phase(&spider.phase)?;
            let mut edges = self.incidents(leaf);
            let (index, center, _) = edges.next()?;
            if center == leaf
                || edges.next().is_some()
                || !self.effective_hadamard(self.edges[index])
            {
                return None;
            }
            let spider = self.spider(center)?;
            let ports = self
                .incidents(center)
                .filter(|(index2, _, _)| *index2 != index)
                .map(|(_, port, wire)| (port, wire))
                .collect::<Vec<_>>();
            if ports.iter().any(|&(port, _)| port == center) {
                return None;
            }
            let phase = if bit {
                spider.phase.clone()
            } else {
                Phase::default()
            };
            Some((leaf, center, bit, spider.color.opposite(), phase, ports))
        });
        let Some((leaf, center, bit, color, phase, ports)) = matched else {
            return Ok(false);
        };
        self.remove_spider(leaf);
        self.remove_spider(center);
        self.scalar.multiply(1 - ports.len() as i32, &phase)?;
        for (port, kind) in ports {
            let leaf = self.insert_spider(color, Phase::pi(i32::from(bit), 1))?;
            self.insert_edge(leaf, port, kind)?;
        }
        Ok(true)
    }

    fn remove_hopf_pair(&mut self) -> Result<bool, ZxError> {
        let mut first_edges = BTreeMap::new();
        let matched = self
            .edges
            .iter()
            .copied()
            .enumerate()
            .find_map(|(index, edge)| {
                if edge.is_loop() || !self.effective_hadamard(edge) {
                    return None;
                }
                first_edges
                    .insert(edge.vertices, index)
                    .map(|first| (first, index))
            });
        let Some((first, second)) = matched else {
            return Ok(false);
        };
        self.edges.remove(second);
        self.edges.remove(first);
        self.scalar.multiply(-2, &Phase::default())?;
        Ok(true)
    }

    fn contract_bialgebra(&mut self) -> Result<bool, ZxError> {
        let matched = self
            .active_spiders()
            .filter(|(_, s)| s.color == SpiderColor::Z && s.phase.is_zero())
            .find_map(|(z, _)| self.bialgebra_square(z));
        let Some(square) = matched else {
            return Ok(false);
        };
        for vertex in square.vertices {
            self.remove_spider(vertex);
        }
        let a = self.insert_spider(SpiderColor::X, Phase::default())?;
        let b = self.insert_spider(SpiderColor::Z, Phase::default())?;
        self.insert_edge(a, b, EdgeKind::Plain)?;
        let (ports, []) = square.ports.as_chunks::<2>() else {
            unreachable!("four ports split into pairs")
        };
        for (center, ports) in [a, b].into_iter().zip(ports) {
            for &(port, kind) in ports {
                self.insert_edge(center, port, kind)?;
            }
        }
        self.scalar.multiply(-1, &Phase::default())?;
        Ok(true)
    }

    fn bialgebra_square(&self, z: VertexId) -> Option<BialgebraSquare> {
        if self.incidents(z).count() != 3 {
            return None;
        }
        let neighbors = self.opposite_zero_neighbors(z, SpiderColor::Z);
        for (i, &first_x) in neighbors.iter().enumerate() {
            for &second_x in &neighbors[i + 1..] {
                if first_x == second_x {
                    continue;
                }
                for second_z in self.opposite_zero_neighbors(first_x, SpiderColor::X) {
                    if second_z == z {
                        continue;
                    }
                    let vertices = [z, second_z, first_x, second_x];
                    if let Some(ports) = self.bialgebra_ports(vertices) {
                        return Some(BialgebraSquare { vertices, ports });
                    }
                }
            }
        }
        None
    }

    fn opposite_zero_neighbors(&self, center: VertexId, color: SpiderColor) -> Vec<VertexId> {
        self.incidents(center)
            .filter_map(|(_, other, kind)| {
                let spider = self.spider(other)?;
                (kind == EdgeKind::Plain
                    && spider.color != color
                    && spider.phase.is_zero()
                    && self.incidents(other).count() == 3)
                    .then_some(other)
            })
            .collect()
    }

    fn bialgebra_ports(&self, vertices: [VertexId; 4]) -> Option<[(VertexId, EdgeKind); 4]> {
        let mut ports = Vec::with_capacity(4);
        for (i, vertex) in vertices.into_iter().enumerate() {
            let mut needed = if i < 2 {
                [Some(vertices[2]), Some(vertices[3])]
            } else {
                [Some(vertices[0]), Some(vertices[1])]
            };
            let mut exterior = None;
            for (_, other, kind) in self.incidents(vertex) {
                if vertices.contains(&other) {
                    if kind != EdgeKind::Plain {
                        return None;
                    }
                    *needed.iter_mut().find(|slot| **slot == Some(other))? = None;
                } else if exterior.replace((other, kind)).is_some() {
                    return None;
                }
            }
            if needed.iter().any(Option::is_some) {
                return None;
            }
            ports.push(exterior?);
        }
        Some(
            ports
                .try_into()
                .expect("there is one exterior port per vertex"),
        )
    }

    fn complement(&mut self) -> Result<bool, ZxError> {
        let matched = self.active_spiders().find_map(|(center, spider)| {
            let sign = if spider.phase == Phase::pi(1, 2) {
                1
            } else if spider.phase == Phase::pi(3, 2) {
                -1
            } else {
                return None;
            };
            Some((center, sign, self.graph_neighbors(center)?))
        });
        let Some((center, sign, neighbors)) = matched else {
            return Ok(false);
        };
        self.remove_spider(center);
        let mut exponent = 1 - neighbors.len() as i32;
        for (index, &a) in neighbors.iter().enumerate() {
            self.add_phase(a, &Phase::pi(-sign, 2));
            for &b in &neighbors[index + 1..] {
                exponent += self.toggle_hadamard(a, b)?;
            }
        }
        self.scalar.multiply(exponent, &Phase::pi(sign, 4))?;
        Ok(true)
    }

    fn pivot(&mut self) -> Result<bool, ZxError> {
        let matched = self.edges.iter().find_map(|edge| {
            if edge.kind != EdgeKind::Hadamard || edge.is_loop() {
                return None;
            }
            let [a, b] = edge.vertices;
            let p = pauli_phase(&self.spider(a)?.phase)?;
            let q = pauli_phase(&self.spider(b)?.phase)?;
            let left: Vec<_> = self
                .graph_neighbors(a)?
                .into_iter()
                .filter(|&v| v != b)
                .collect();
            let right: Vec<_> = self
                .graph_neighbors(b)?
                .into_iter()
                .filter(|&v| v != a)
                .collect();
            Some((a, b, p, q, left, right))
        });
        let Some((a, b, p, q, left, right)) = matched else {
            return Ok(false);
        };
        self.remove_spider(a);
        self.remove_spider(b);
        let pi = Phase::pi(1, 1);
        let mut exponent = 1 - (left.len() + right.len()) as i32;
        for &u in &left {
            if q {
                self.add_phase(u, &pi);
            }
            for &v in &right {
                if u == v {
                    self.add_phase(u, &pi);
                } else {
                    exponent += self.toggle_hadamard(u, v)?;
                }
            }
        }
        if p {
            for &v in &right {
                self.add_phase(v, &pi);
            }
        }
        self.scalar
            .multiply(exponent, &Phase::pi(i32::from(p && q), 1))?;
        Ok(true)
    }

    fn graph_neighbors(&self, vertex: VertexId) -> Option<Vec<VertexId>> {
        if self.spider(vertex)?.color != SpiderColor::Z {
            return None;
        }
        let mut seen = BTreeSet::new();
        for (_, other, kind) in self.incidents(vertex) {
            if other == vertex
                || kind != EdgeKind::Hadamard
                || self.spider(other)?.color != SpiderColor::Z
                || !seen.insert(other)
            {
                return None;
            }
        }
        Some(seen.into_iter().collect())
    }

    // The returned change in the number of normalized H tensors fixes the scalar.
    fn toggle_hadamard(&mut self, a: VertexId, b: VertexId) -> Result<i32, ZxError> {
        let needle = Edge::new(a, b, EdgeKind::Hadamard);
        if let Some(index) = self
            .edges
            .iter()
            .position(|edge| edge.vertices == needle.vertices && edge.kind == needle.kind)
        {
            self.edges.remove(index);
            Ok(-1)
        } else {
            self.insert_edge(a, b, EdgeKind::Hadamard)?;
            Ok(1)
        }
    }
}

#[derive(Clone, Debug)]
struct Spider {
    color: SpiderColor,
    phase: Phase,
}

#[derive(Clone, Debug, Default)]
struct Scalar {
    exponent: i32,
    phase: Phase,
}

impl Scalar {
    fn multiply(&mut self, exponent: i32, phase: &Phase) -> Result<(), ZxError> {
        let exponent = self.exponent + exponent;
        if exponent.unsigned_abs() > MAX_SCALAR_EXPONENT {
            return Err(ZxError::ScalarLimit);
        }
        self.exponent = exponent;
        self.phase = self.phase.added(phase).modulo_pi_multiple(2);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    vertices: [VertexId; 2],
    kind: EdgeKind,
}

impl Edge {
    fn new(lhs: VertexId, rhs: VertexId, kind: EdgeKind) -> Self {
        let mut vertices = [lhs, rhs];
        vertices.sort_unstable();
        Self { vertices, kind }
    }

    fn has(self, vertex: VertexId) -> bool {
        self.vertices.contains(&vertex)
    }
    fn is_loop(self) -> bool {
        self.vertices[0] == self.vertices[1]
    }

    fn other(self, vertex: VertexId) -> Option<VertexId> {
        let [a, b] = self.vertices;
        if a == vertex {
            Some(b)
        } else if b == vertex {
            Some(a)
        } else {
            None
        }
    }
}

impl EdgeKind {
    fn toggled(self) -> Self {
        match self {
            Self::Plain => Self::Hadamard,
            Self::Hadamard => Self::Plain,
        }
    }

    fn compose(self, rhs: Self) -> Self {
        if self == rhs {
            Self::Plain
        } else {
            Self::Hadamard
        }
    }
}

impl SpiderColor {
    fn opposite(self) -> Self {
        match self {
            Self::Z => Self::X,
            Self::X => Self::Z,
        }
    }
}

impl From<BudgetExceeded> for ZxError {
    fn from(error: BudgetExceeded) -> Self {
        match error {
            BudgetExceeded::Cancelled(reason) => Self::Cancelled(reason),
            BudgetExceeded::Exhausted { .. } | BudgetExceeded::Overflow => Self::ContractionLimit,
        }
    }
}

fn boundary_at(index: usize, count: usize, offset: usize) -> Result<VertexId, ZxError> {
    if index < count {
        Ok(VertexId(offset + index))
    } else {
        Err(ZxError::InvalidBoundaryIndex { index, count })
    }
}

impl Circuit {
    /// Lowers this circuit to an exact ZX diagram, including its global scalar.
    pub fn to_zx(&self) -> Result<ZxDiagram, ZxError> {
        ZxDiagram::from_circuit(self)
    }
}

impl ZxDiagram {
    /// Lowers every gate to ZX primitives, retaining the exact global scalar.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, ZxError> {
        let width = circuit.qubit_count();
        let mut diagram = Self::new(width, width)?;
        let phase = circuit.global_phase_expression();
        diagram.scalar.multiply(0, &Phase::from_expr(&phase))?;
        diagram
            .conditions
            .extend_from_slice(phase.domain_conditions());
        let mut builder = Lowering {
            wires: (0..width)
                .map(|id| WireEnd {
                    vertex: VertexId(id),
                    outgoing: EdgeKind::Plain,
                })
                .collect(),
            diagram,
        };
        for gate in circuit.gates() {
            builder.gate(gate)?;
        }
        for (index, wire) in builder.wires.into_iter().enumerate() {
            let output = builder.diagram.output(index)?;
            builder
                .diagram
                .insert_edge(wire.vertex, output, wire.outgoing)?;
        }
        Ok(builder.diagram)
    }

    /// Extracts a time-ordered gate sequence from a wire-and-coupler circuit-form diagram.
    /// General ZX diagrams need not be unitary or have a circuit-form extraction.
    pub fn to_circuit(&self) -> Result<Circuit, ZxError> {
        if self.inputs != self.outputs {
            return Err(ZxError::NotCircuitForm);
        }
        Extraction::new(self)?.run()
    }
}

struct Lowering {
    wires: Vec<WireEnd>,
    diagram: ZxDiagram,
}

struct WireEnd {
    vertex: VertexId,
    outgoing: EdgeKind,
}

impl Lowering {
    fn gate(&mut self, gate: &Gate) -> Result<(), ZxError> {
        use Gate::*;
        use SpiderColor::{X as Red, Z as Green};
        match gate {
            H(q) => self.wires[*q].outgoing = self.wires[*q].outgoing.toggled(),
            X(q) => {
                self.spider(*q, Red, self::Phase::pi(1, 1))?;
            }
            Z(q) => {
                self.spider(*q, Green, self::Phase::pi(1, 1))?;
            }
            Y(q) => self.y_rotation(*q, self::Phase::pi(1, 1))?,
            Phase(q, angle) => {
                self.spider(*q, Green, self::Phase::from_expr(angle))?;
            }
            Rx(q, angle) | Ry(q, angle) | Rz(q, angle) => {
                let phase = self::Phase::from_expr(angle);
                self.diagram.scalar.multiply(0, &phase.scaled(-1, 2))?;
                match gate {
                    Rx(..) => {
                        self.spider(*q, Red, phase)?;
                    }
                    Ry(..) => self.y_rotation(*q, phase)?,
                    Rz(..) => {
                        self.spider(*q, Green, phase)?;
                    }
                    _ => unreachable!("match restricted to single-qubit rotations"),
                }
            }
            Cnot(c, q) => self.coupler(*c, *q, false)?,
            Cz(c, q) => self.coupler(*c, *q, true)?,
            CRz(c, q, angle) => {
                let half = self::Phase::from_expr(angle).scaled(1, 2);
                self.spider(*q, Green, half.clone())?;
                self.coupler(*c, *q, false)?;
                self.spider(*q, Green, half.scaled(-1, 1))?;
                self.coupler(*c, *q, false)?;
            }
        }
        Ok(())
    }

    fn y_rotation(&mut self, wire: usize, middle: Phase) -> Result<(), ZxError> {
        self.spider(wire, SpiderColor::Z, Phase::pi(-1, 2))?;
        self.spider(wire, SpiderColor::X, middle)?;
        self.spider(wire, SpiderColor::Z, Phase::pi(1, 2))?;
        Ok(())
    }

    fn coupler(&mut self, control: usize, target: usize, diagonal: bool) -> Result<(), ZxError> {
        let control_vertex = self.spider(control, SpiderColor::Z, Phase::default())?;
        let target_color = if diagonal {
            SpiderColor::Z
        } else {
            SpiderColor::X
        };
        let target_vertex = self.spider(target, target_color, Phase::default())?;
        let kind = if diagonal {
            EdgeKind::Hadamard
        } else {
            EdgeKind::Plain
        };
        self.diagram
            .insert_edge(control_vertex, target_vertex, kind)?;
        self.diagram.scalar.multiply(1, &Phase::default())
    }

    fn spider(
        &mut self,
        wire: usize,
        color: SpiderColor,
        phase: Phase,
    ) -> Result<VertexId, ZxError> {
        let vertex = self.diagram.insert_spider(color, phase)?;
        let end = &mut self.wires[wire];
        self.diagram.insert_edge(end.vertex, vertex, end.outgoing)?;
        *end = WireEnd {
            vertex,
            outgoing: EdgeKind::Plain,
        };
        Ok(vertex)
    }
}

#[derive(Clone, Copy)]
enum Cursor {
    Advance(VertexId),
    Ready(VertexId),
    Done,
}

struct Extraction<'a> {
    diagram: &'a ZxDiagram,
    circuit: Circuit,
    cursors: Vec<Cursor>,
    used_edges: Vec<bool>,
    visited: BTreeSet<VertexId>,
    couplers: i32,
}

impl<'a> Extraction<'a> {
    fn new(diagram: &'a ZxDiagram) -> Result<Self, ZxError> {
        Ok(Self {
            diagram,
            circuit: Circuit::new(diagram.inputs)?,
            cursors: (0..diagram.inputs)
                .map(|i| Cursor::Advance(VertexId(i)))
                .collect(),
            used_edges: vec![false; diagram.edges.len()],
            visited: BTreeSet::new(),
            couplers: 0,
        })
    }

    fn run(mut self) -> Result<Circuit, ZxError> {
        loop {
            for wire in 0..self.cursors.len() {
                if let Cursor::Advance(id) = self.cursors[wire] {
                    self.advance(wire, id)?;
                }
            }
            if self
                .cursors
                .iter()
                .all(|cursor| matches!(cursor, Cursor::Done))
            {
                break;
            }
            if !self.emit_ready()? {
                return Err(ZxError::NotCircuitForm);
            }
        }
        if self.couplers != self.diagram.scalar.exponent
            || self.used_edges.contains(&false)
            || self.visited.len() + self.diagram.boundary_count() != self.diagram.vertex_count()
        {
            return Err(ZxError::NotCircuitForm);
        }
        let phase = self
            .diagram
            .scalar
            .phase
            .to_expr()
            .with_conditions(self.diagram.conditions.iter().cloned());
        self.circuit.add_global_phase(phase)?;
        Ok(self.circuit)
    }

    fn advance(&mut self, wire: usize, from: VertexId) -> Result<(), ZxError> {
        let mut remaining = self
            .diagram
            .incidents(from)
            .filter(|(index, _, _)| !self.used_edges[*index]);
        let (index, next, kind) = remaining.next().ok_or(ZxError::NotCircuitForm)?;
        if remaining.next().is_some() || from == next {
            return Err(ZxError::NotCircuitForm);
        }
        self.used_edges[index] = true;
        if kind == EdgeKind::Hadamard {
            self.circuit.push(Gate::H(wire))?;
        }
        if self.diagram.is_boundary(next) {
            if next != self.diagram.output(wire)? {
                return Err(ZxError::NotCircuitForm);
            }
            self.cursors[wire] = Cursor::Done;
        } else {
            if !self.visited.insert(next) {
                return Err(ZxError::NotCircuitForm);
            }
            self.cursors[wire] = Cursor::Ready(next);
        }
        Ok(())
    }

    fn emit_ready(&mut self) -> Result<bool, ZxError> {
        for (wire, cursor) in self.cursors.iter().copied().enumerate() {
            let Cursor::Ready(id) = cursor else { continue };
            if self.diagram.incidents(id).count() == 2 {
                self.emit_phase(wire, id)?;
                self.cursors[wire] = Cursor::Advance(id);
                return Ok(true);
            }
            if let Some((other_wire, other, edge, gate)) = self.ready_coupler(wire, id) {
                self.emit_phase(wire, id)?;
                self.emit_phase(other_wire, other)?;
                self.circuit.push(gate)?;
                self.couplers += 1;
                self.used_edges[edge] = true;
                self.cursors[wire] = Cursor::Advance(id);
                self.cursors[other_wire] = Cursor::Advance(other);
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn emit_phase(&mut self, wire: usize, id: VertexId) -> Result<(), ZxError> {
        let spider = self.diagram.spider(id).expect("ready vertex is a spider");
        if !spider.phase.is_zero() {
            let red = spider.color == SpiderColor::X;
            if red {
                self.circuit.push(Gate::H(wire))?;
            }
            self.circuit
                .push(Gate::Phase(wire, spider.phase.to_expr()))?;
            if red {
                self.circuit.push(Gate::H(wire))?;
            }
        }
        Ok(())
    }

    fn ready_coupler(&self, wire: usize, id: VertexId) -> Option<(usize, VertexId, usize, Gate)> {
        if self.diagram.incidents(id).count() != 3 {
            return None;
        }
        self.diagram.incidents(id).find_map(|(edge, other, kind)| {
            if self.used_edges[edge] || id == other || self.diagram.incidents(other).count() != 3 {
                return None;
            }
            let other_wire = self
                .cursors
                .iter()
                .position(|cursor| matches!(cursor, Cursor::Ready(at) if *at == other))?;
            let left = self.diagram.spider(id)?.color;
            let right = self.diagram.spider(other)?.color;
            let gate = match (left, right, kind) {
                (SpiderColor::Z, SpiderColor::X, EdgeKind::Plain) => Gate::Cnot(wire, other_wire),
                (SpiderColor::X, SpiderColor::Z, EdgeKind::Plain) => Gate::Cnot(other_wire, wire),
                (SpiderColor::Z, SpiderColor::Z, EdgeKind::Hadamard) => Gate::Cz(wire, other_wire),
                _ => return None,
            };
            Some((other_wire, other, edge, gate))
        })
    }
}

struct BialgebraSquare {
    vertices: [VertexId; 4],
    ports: [(VertexId, EdgeKind); 4],
}

fn pauli_phase(phase: &Phase) -> Option<bool> {
    if phase.is_zero() {
        Some(false)
    } else if phase == &Phase::pi(1, 1) {
        Some(true)
    } else {
        None
    }
}

#[cfg(test)]
mod tests;
