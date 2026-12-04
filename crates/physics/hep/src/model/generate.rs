use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::Expr;

use crate::graph::{CanonicalGraph, ExternalLeg, FeynmanGraph, InternalEdge};

use super::{DiagramGenOptions, GeneratedDiagram, Model, Process, Statistics};

impl Process {
    /// Enumerates connected diagrams of the given loop order, fixing every
    /// external label `p0`, `p1`, … individually. Unknown external particles
    /// or impossible processes have no diagrams. Internal endpoint order is
    /// physical particle flow (from the antiparticle slot to the particle slot).
    pub fn generate_diagrams(
        &self,
        loops: usize,
        options: &DiagramGenOptions,
    ) -> Vec<GeneratedDiagram> {
        let len = self.incoming.len() + self.outgoing.len();
        // Euler's relation and half-edge counting give ∑(valence − 2) = 2L + E − 2.
        let Some(budget) = loops
            .checked_mul(2)
            .and_then(|n| n.checked_add(len))
            .and_then(|n| n.checked_sub(2))
        else {
            return Vec::new();
        };
        Enumeration::new(&self.model, &self.incoming, &self.outgoing, options)
            .map_or_else(Vec::new, |enumeration| enumeration.run(budget))
    }
}

struct External {
    crossed_species: usize,
    particle: usize,
    outgoing: bool,
    label: String,
}

struct RuleShape {
    rule: usize,
    budget: usize,
    slots: Vec<usize>,
}

struct Selection {
    rules: Vec<usize>,
    slots: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Link {
    from: usize,
    to: usize,
    particle: usize,
}

struct Enumeration<'a> {
    model: &'a Model,
    options: &'a DiagramGenOptions,
    external: Vec<External>,
    external_counts: Vec<usize>,
    shapes: Vec<RuleShape>,
    allowed_internal: Vec<bool>,
    mass_squared: Vec<Expr>,
    diagrams: BTreeMap<CanonicalGraph, GeneratedDiagram>,
}

impl<'a> Enumeration<'a> {
    fn run(mut self, budget: usize) -> Vec<GeneratedDiagram> {
        let mut selection = Selection {
            rules: Vec::new(),
            slots: vec![0; self.model.particles.len()],
        };
        self.choose_rules(budget, 0, &mut selection);
        self.diagrams.into_values().collect()
    }

    fn new(
        model: &'a Model,
        incoming: &[String],
        outgoing: &[String],
        options: &'a DiagramGenOptions,
    ) -> Option<Self> {
        let species = model.particles.len();
        let mut external_counts = vec![0; species];
        let external = incoming
            .iter()
            .chain(outgoing)
            .enumerate()
            .map(|(i, name)| {
                let &particle = model.particle_index.get(name)?;
                let outgoing = i >= incoming.len();
                let crossed_species = if outgoing {
                    model.conjugates[particle]
                } else {
                    particle
                };
                external_counts[crossed_species] += 1;
                Some(External {
                    crossed_species,
                    particle,
                    outgoing,
                    label: format!("p{i}"),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let shapes = model
            .vertices
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                options
                    .vertex_allow
                    .as_ref()
                    .is_none_or(|allowed| allowed.contains(index))
            })
            .map(|(rule, vertex)| {
                let mut slots = vec![0; species];
                for field in &vertex.particles {
                    slots[model.particle_index[field]] += 1;
                }
                RuleShape {
                    rule,
                    budget: vertex.particles.len() - 2,
                    slots,
                }
            })
            .collect();
        let allowed_internal = model
            .particles
            .iter()
            .map(|p| {
                !options.particle_veto.contains(&p.name)
                    && !options.particle_veto.contains(&p.anti_name)
            })
            .collect();
        let mass_squared = model
            .particles
            .iter()
            .map(|p| Expr::pow(p.mass.clone(), 2).expect("mass squared"))
            .collect();
        Some(Self {
            model,
            options,
            external,
            external_counts,
            shapes,
            allowed_internal,
            mass_squared,
            diagrams: BTreeMap::new(),
        })
    }

    fn choose_rules(&mut self, budget: usize, first: usize, selection: &mut Selection) {
        if budget == 0 {
            if !selection.rules.is_empty() && self.has_compatible_slots(&selection.slots) {
                let rules: Vec<_> = selection
                    .rules
                    .iter()
                    .map(|&i| self.shapes[i].rule)
                    .collect();
                let mut slots: Vec<_> = selection
                    .rules
                    .iter()
                    .map(|&i| self.shapes[i].slots.clone())
                    .collect();
                self.attach_legs(
                    &rules,
                    &mut slots,
                    &mut Vec::with_capacity(self.external.len()),
                );
            }
            return;
        }
        if self
            .options
            .max_vertices
            .is_some_and(|max| selection.rules.len() == max)
        {
            return;
        }
        for index in first..self.shapes.len() {
            let cost = self.shapes[index].budget;
            if cost > budget {
                continue;
            }
            selection.rules.push(index);
            for (total, count) in selection.slots.iter_mut().zip(&self.shapes[index].slots) {
                *total += count;
            }
            self.choose_rules(budget - cost, index, selection);
            for (total, count) in selection.slots.iter_mut().zip(&self.shapes[index].slots) {
                *total -= count;
            }
            selection.rules.pop();
        }
    }

    fn has_compatible_slots(&self, slots: &[usize]) -> bool {
        if slots
            .iter()
            .zip(&self.external_counts)
            .any(|(actual, needed)| actual < needed)
        {
            return false;
        }
        let internal = |i: usize| slots[i] - self.external_counts[i];
        (0..slots.len()).all(|i| {
            let n = internal(i);
            let j = self.model.conjugates[i];
            (n == 0 || self.allowed_internal[i])
                && if i == j {
                    n.is_multiple_of(2)
                } else {
                    n == internal(j)
                }
        })
    }

    fn attach_legs(
        &mut self,
        rules: &[usize],
        slots: &mut [Vec<usize>],
        external_vertices: &mut Vec<usize>,
    ) {
        let Some(leg) = self.external.get(external_vertices.len()) else {
            self.pair_edges(rules, slots, external_vertices, &mut Vec::new());
            return;
        };
        let particle = leg.crossed_species;
        for vertex in 0..slots.len() {
            if slots[vertex][particle] > 0 {
                slots[vertex][particle] -= 1;
                external_vertices.push(vertex);
                self.attach_legs(rules, slots, external_vertices);
                external_vertices.pop();
                slots[vertex][particle] += 1;
            }
        }
    }

    fn pair_edges(
        &mut self,
        rules: &[usize],
        slots: &mut [Vec<usize>],
        external_vertices: &[usize],
        links: &mut Vec<Link>,
    ) {
        let Some((a, particle)) = slots
            .iter()
            .enumerate()
            .find_map(|(v, row)| row.iter().position(|&count| count > 0).map(|p| (v, p)))
        else {
            self.finish(rules, external_vertices, links);
            return;
        };
        let conjugate = self.model.conjugates[particle];
        let representative = self.model.representatives[particle];
        slots[a][particle] -= 1;
        for b in 0..slots.len() {
            if slots[b][conjugate] == 0 || (a == b && !self.options.allow_self_loops) {
                continue;
            }
            let (from, to) = if conjugate != particle && particle == representative {
                (b, a)
            } else {
                (a, b)
            };
            links.push(Link {
                from,
                to,
                particle: representative,
            });
            slots[b][conjugate] -= 1;
            self.pair_edges(rules, slots, external_vertices, links);
            slots[b][conjugate] += 1;
            links.pop();
        }
        slots[a][particle] += 1;
    }

    fn finish(&mut self, rules: &[usize], external_vertices: &[usize], links: &[Link]) {
        let mut graph = FeynmanGraph::new();
        let vertices: Vec<_> = rules
            .iter()
            .map(|&rule| graph.add_colored_vertex(Some(rule)))
            .collect();
        for &Link { from, to, particle } in links {
            let mut edge = InternalEdge::new(
                vertices[from],
                vertices[to],
                self.mass_squared[particle].clone(),
            )
            .with_particle(self.model.particles[particle].name.clone());
            if self.model.conjugates[particle] != particle {
                edge = edge.directed();
            }
            graph
                .add_internal_edge(edge)
                .expect("graph endpoints created above");
        }
        if !graph.is_connected() {
            return;
        }
        let max_bridges = if self.options.one_particle_irreducible {
            Some(0)
        } else {
            self.options.max_bridges
        };
        if max_bridges.is_some_and(|max| graph.bridges().len() > max) {
            return;
        }
        for (leg, &vertex) in self.external.iter().zip(external_vertices) {
            let external = ExternalLeg::new(
                vertices[vertex],
                leg.label.clone(),
                self.mass_squared[leg.crossed_species].clone(),
            )
            .with_particle(self.model.particles[leg.particle].name.clone());
            graph
                .attach_external_leg(if leg.outgoing {
                    external.outgoing()
                } else {
                    external
                })
                .expect("valid external vertex and unique momentum label");
        }
        let (key, order) = graph.canonical_with_order();
        self.diagrams.entry(key).or_insert_with(|| {
            let sign = closed_loop_sign(self.model, rules.len(), links);
            GeneratedDiagram {
                graph,
                rules: rules.to_vec(),
                symmetry_factor: BigRational::new(BigInt::from(sign), order.into()),
            }
        });
    }
}

fn closed_loop_sign(model: &Model, vertices: usize, links: &[Link]) -> i32 {
    fn root(parents: &mut [usize], mut v: usize) -> usize {
        while parents[v] != v {
            parents[v] = parents[parents[v]];
            v = parents[v];
        }
        v
    }
    let mut parents: Vec<_> = (0..vertices).collect();
    let mut sign = 1;
    for &Link { from, to, particle } in links {
        if model.particles[particle].statistics == Statistics::Fermion {
            let a = root(&mut parents, from);
            let b = root(&mut parents, to);
            if a == b {
                sign = -sign;
            } else {
                parents[a] = b;
            }
        }
    }
    sign
}
