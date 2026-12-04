//! Scalar-preserving local rules on normalized ZX tensors.

use std::collections::{BTreeMap, BTreeSet};

use super::{Edge, EdgeKind, Phase, SpiderColor, VertexId, ZxDiagram, ZxError, ZxRule};

impl ZxDiagram {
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

    pub(super) fn rewrite_to_fixed_point(
        &mut self,
        max_steps: usize,
        mut step: impl FnMut(&mut Self) -> Result<bool, ZxError>,
    ) -> Result<usize, ZxError> {
        for steps in 0..=max_steps {
            if !step(self)? {
                return Ok(steps);
            }
        }
        Err(ZxError::RewriteLimit(max_steps))
    }

    pub(super) fn simplify_step(&mut self) -> Result<bool, ZxError> {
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

    pub(super) fn graph_neighbors(&self, vertex: VertexId) -> Option<Vec<VertexId>> {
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
