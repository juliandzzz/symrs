//! Diagram analysis: attach every line to its ordered vertex slot and extract
//! fermion lines and tree momentum flow. The generator stores species counts
//! rather than slot numbers, so slots are reconstructed from the all-incoming
//! vertex rule and the directed internal edges.

use std::collections::BTreeMap;

use crate::model::{GeneratedDiagram, Model, Particle, Process, Spin};

use super::AmplitudeError;

/// One line attached to a vertex slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LineRef {
    External(usize),
    Internal(usize),
}

/// External-leg bookkeeping.
#[derive(Clone, Debug)]
pub(crate) struct Leg {
    pub particle: Particle,
    pub incoming: bool,
    /// Physical momentum offset: +1 for a process-incoming leg, -1 otherwise.
    pub sign: i32,
    pub vertex: usize,
    pub slot: usize,
}

impl Leg {
    /// True when this leg is the right (ket) end of its fermion line.
    pub fn right_end(&self) -> Option<i32> {
        if self.particle.pdg > 0 {
            self.incoming.then_some(1)
        } else if self.particle.pdg < 0 {
            (!self.incoming).then_some(-1)
        } else {
            None
        }
    }

    /// Spinor sign for the right end: +1 for u, -1 for v.
    pub fn right_sign(&self) -> i32 {
        if self.particle.pdg > 0 { 1 } else { -1 }
    }

    /// Spinor sign for the left end: +1 for ubar, -1 for vbar.
    pub fn left_sign(&self) -> i32 {
        if self.particle.pdg > 0 { 1 } else { -1 }
    }
}

/// Internal-edge bookkeeping.
#[derive(Clone, Debug)]
pub(crate) struct Edge {
    pub particle: Particle,
    /// (vertex, slot) at the particle-flow tail (antiparticle slot).
    pub from: (usize, usize),
    /// (vertex, slot) at the particle-flow head (particle slot).
    pub to: (usize, usize),
    /// Momentum flow as coefficients over physical external legs.
    pub flow: BTreeMap<usize, i32>,
}

/// A vertex with its lines in rule-slot order.
#[derive(Clone, Debug)]
pub(crate) struct Vertex {
    pub rule: usize,
    pub lines: Vec<LineRef>,
}

/// A traversed fermion line.
#[derive(Clone, Debug)]
pub(crate) struct FermionLine {
    pub right_leg: usize,
    pub left_leg: usize,
    /// Vertices crossed from the right (ket) end to the left (bra) end.
    pub vertices: Vec<usize>,
    /// Internal propagators between consecutive vertices.
    pub propagators: Vec<usize>,
}

impl FermionLine {
    pub fn key(&self) -> (usize, usize) {
        (
            self.right_leg.min(self.left_leg),
            self.right_leg.max(self.left_leg),
        )
    }
}

/// A fully analyzed tree diagram.
#[derive(Clone, Debug)]
pub(crate) struct Diagram<'a> {
    pub process: &'a Process,
    pub legs: Vec<Leg>,
    pub edges: Vec<Edge>,
    pub vertices: Vec<Vertex>,
    pub fermion_lines: Vec<FermionLine>,
}

impl<'a> Diagram<'a> {
    pub fn new(
        process: &'a Process,
        generated: &'a GeneratedDiagram,
        model: &'a Model,
    ) -> Result<Self, AmplitudeError> {
        let graph = generated.graph();
        if graph.loop_number() != 0 {
            return Err(AmplitudeError::LoopAmplitude(graph.loop_number()));
        }
        let external_names: Vec<&str> = process
            .incoming()
            .iter()
            .chain(process.outgoing().iter())
            .map(String::as_str)
            .collect();
        if external_names.len() != graph.external_leg_count() {
            return Err(AmplitudeError::InconsistentDiagram(format!(
                "process has {} legs but the graph has {}",
                external_names.len(),
                graph.external_leg_count()
            )));
        }

        let mut legs = Vec::with_capacity(external_names.len());
        for (index, leg) in graph.external_legs().enumerate() {
            let name = external_names[index];
            let particle = model
                .particle(name)
                .ok_or_else(|| AmplitudeError::UnknownParticle {
                    leg: index,
                    particle: name.to_owned(),
                })?
                .clone();
            let incoming = index < process.incoming().len();
            if leg.particle() != Some(name) || leg.is_outgoing() == incoming {
                return Err(AmplitudeError::InconsistentDiagram(format!(
                    "external leg {index} does not match the process"
                )));
            }
            legs.push(Leg {
                particle,
                incoming,
                sign: if incoming { 1 } else { -1 },
                vertex: leg.vertex().index(),
                slot: usize::MAX,
            });
        }

        let mut edges = Vec::with_capacity(graph.internal_edge_count());
        for (index, edge) in graph.internal_edges() {
            let particle_name = edge
                .particle()
                .ok_or_else(|| {
                    AmplitudeError::InconsistentDiagram(format!(
                        "internal edge {} has no particle label",
                        index.index()
                    ))
                })?
                .to_owned();
            let particle = model
                .particle(&particle_name)
                .ok_or_else(|| {
                    AmplitudeError::InconsistentDiagram(format!(
                        "internal edge {} refers to unknown particle {particle_name:?}",
                        index.index()
                    ))
                })?
                .clone();
            edges.push(Edge {
                from: (edge.endpoints().0.index(), usize::MAX),
                to: (edge.endpoints().1.index(), usize::MAX),
                particle,
                flow: BTreeMap::new(),
            });
        }

        let mut vertices = Vec::with_capacity(graph.vertex_count());
        for vertex in graph.vertices() {
            let rule = generated.vertex_rule(vertex);
            let slots = model
                .vertices()
                .get(rule)
                .ok_or_else(|| {
                    AmplitudeError::InconsistentDiagram(format!(
                        "vertex rule {rule} is absent from the process model"
                    ))
                })?
                .particles
                .len();
            vertices.push(Vertex {
                rule,
                lines: vec![LineRef::External(usize::MAX); slots],
            });
        }

        for (index, leg) in legs.iter_mut().enumerate() {
            let field = if leg.incoming {
                leg.particle.name.clone()
            } else {
                leg.particle.anti_name.clone()
            };
            let slot = assign_slot(
                model,
                &mut vertices,
                leg.vertex,
                &field,
                LineRef::External(index),
            )?;
            leg.slot = slot;
        }
        for (index, edge) in edges.iter_mut().enumerate() {
            let anti = edge.particle.anti_name.clone();
            let particle = edge.particle.name.clone();
            let slot = assign_slot(
                model,
                &mut vertices,
                edge.from.0,
                &anti,
                LineRef::Internal(index),
            )?;
            edge.from.1 = slot;
            let slot = assign_slot(
                model,
                &mut vertices,
                edge.to.0,
                &particle,
                LineRef::Internal(index),
            )?;
            edge.to.1 = slot;
        }

        // Tree momentum flow: removing an edge splits the graph; momentum on
        // the tail side flows through the edge into the head side.
        for (index, edge) in edges.iter_mut().enumerate() {
            let mut visited = vec![false; vertices.len()];
            let mut stack = vec![edge.from.0];
            visited[edge.from.0] = true;
            while let Some(vertex) = stack.pop() {
                for (other, other_edge) in graph.internal_edges() {
                    if other.index() == index {
                        continue;
                    }
                    let (a, b) = other_edge.endpoints();
                    let (a, b) = (a.index(), b.index());
                    let next = if a == vertex && !visited[b] {
                        Some(b)
                    } else if b == vertex && !visited[a] {
                        Some(a)
                    } else {
                        None
                    };
                    if let Some(next) = next {
                        visited[next] = true;
                        stack.push(next);
                    }
                }
            }
            let mut flow = BTreeMap::new();
            for (leg_index, leg) in legs.iter().enumerate() {
                if visited[leg.vertex] {
                    *flow.entry(leg_index).or_insert(0) += leg.sign;
                }
            }
            flow.retain(|_, coefficient| *coefficient != 0);
            edge.flow = flow;
        }

        let mut fermion_lines = Vec::new();
        let mut used = vec![false; legs.len()];
        for leg_index in 0..legs.len() {
            if used[leg_index] || legs[leg_index].particle.spin != Spin::Fermion {
                continue;
            }
            if legs[leg_index].right_end().is_none() {
                continue;
            }
            let line = traverse_fermion_line(model, &legs, &edges, &vertices, leg_index)?;
            used[line.right_leg] = true;
            used[line.left_leg] = true;
            fermion_lines.push(line);
        }

        Ok(Self {
            process,
            legs,
            edges,
            vertices,
            fermion_lines,
        })
    }

    pub fn model(&self) -> &'a Model {
        self.process.model()
    }

    pub fn rule(&self, vertex: usize) -> &'a crate::model::InteractionVertex {
        &self.model().vertices()[self.vertices[vertex].rule]
    }
}

fn assign_slot(
    model: &Model,
    vertices: &mut [Vertex],
    vertex: usize,
    field: &str,
    line: LineRef,
) -> Result<usize, AmplitudeError> {
    let rule = model.vertices()[vertices[vertex].rule].clone();
    for (slot, particle) in rule.particles.iter().enumerate() {
        if particle == field && vertices[vertex].lines[slot] == LineRef::External(usize::MAX) {
            vertices[vertex].lines[slot] = line;
            return Ok(slot);
        }
    }
    Err(AmplitudeError::InconsistentDiagram(format!(
        "vertex {vertex} rule {:?} has no free {field:?} slot",
        rule.particles
    )))
}

fn traverse_fermion_line(
    model: &Model,
    legs: &[Leg],
    edges: &[Edge],
    vertices: &[Vertex],
    right_leg: usize,
) -> Result<FermionLine, AmplitudeError> {
    let mut line = FermionLine {
        right_leg,
        left_leg: right_leg,
        vertices: Vec::new(),
        propagators: Vec::new(),
    };
    let mut current_vertex = legs[right_leg].vertex;
    let mut current_slot = legs[right_leg].slot;
    let mut guard = 0;
    loop {
        guard += 1;
        if guard > 4 * legs.len() + 4 {
            return Err(AmplitudeError::InconsistentDiagram(
                "fermion line traversal did not terminate".to_owned(),
            ));
        }
        line.vertices.push(current_vertex);
        let vertex = &vertices[current_vertex];
        let other_slot = fermion_slots(model, vertex)?
            .into_iter()
            .find(|&slot| slot != current_slot)
            .ok_or_else(|| {
                AmplitudeError::InconsistentDiagram(format!(
                    "vertex {current_vertex} has no second fermion slot"
                ))
            })?;

        match vertex.lines[other_slot] {
            LineRef::External(leg) => {
                line.left_leg = leg;
                break;
            }
            LineRef::Internal(edge_index) => {
                line.propagators.push(edge_index);
                let edge = &edges[edge_index];
                if edge.from == (current_vertex, other_slot) {
                    current_vertex = edge.to.0;
                    current_slot = edge.to.1;
                } else if edge.to == (current_vertex, other_slot) {
                    current_vertex = edge.from.0;
                    current_slot = edge.from.1;
                } else {
                    return Err(AmplitudeError::InconsistentDiagram(format!(
                        "edge {edge_index} does not touch vertex {current_vertex} slot {other_slot}"
                    )));
                }
            }
        }
    }
    Ok(line)
}

pub(crate) fn fermion_slots(model: &Model, vertex: &Vertex) -> Result<Vec<usize>, AmplitudeError> {
    let rule = &model.vertices()[vertex.rule];
    let slots: Vec<usize> = rule
        .particles
        .iter()
        .enumerate()
        .filter(|(_, field)| {
            model
                .particle(field)
                .is_some_and(|particle| particle.statistics == crate::model::Statistics::Fermion)
        })
        .map(|(slot, _)| slot)
        .collect();
    if slots.len() == 2 {
        Ok(slots)
    } else {
        Err(AmplitudeError::InconsistentDiagram(format!(
            "vertex rule {:?} does not have exactly two fermion slots",
            rule.particles
        )))
    }
}
