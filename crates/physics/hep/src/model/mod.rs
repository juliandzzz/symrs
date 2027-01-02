//! Particle models, processes, and automatic half-edge diagram generation.

mod json;
mod ufo;

pub use ufo::{
    UfoCoupling, UfoImportError, UfoImportReport, UfoLorentz, UfoParameter, UfoParameterKind,
    UfoParameterNature, UfoParticle, UfoUnsupportedVertex, UfoVertex,
};

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::Expr;
use thiserror::Error;

use crate::graph::{CanonicalGraph, ExternalLeg, FeynmanGraph, InternalEdge, VertexId};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Spin {
    Scalar,
    Fermion,
    Vector,
}

/// Grassmann statistics, independent of spin (e.g. scalar Faddeev–Popov ghosts).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Statistics {
    Boson,
    Fermion,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColorRepresentation {
    Singlet,
    Fundamental,
    AntiFundamental,
    Adjoint,
}

impl ColorRepresentation {
    fn conjugate(self) -> Self {
        match self {
            Self::Fundamental => Self::AntiFundamental,
            Self::AntiFundamental => Self::Fundamental,
            Self::Singlet | Self::Adjoint => self,
        }
    }
}

/// An oriented field species; mass is the mass, not its square. Propagator rules
/// use `k` for the oriented momentum and omit the universal Feynman prescription.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Particle {
    pub name: String,
    pub anti_name: String,
    pub pdg: i32,
    pub spin: Spin,
    pub statistics: Statistics,
    pub color: ColorRepresentation,
    pub mass: Expr,
    pub propagator_numerator: Expr,
    pub propagator_denominator: Expr,
}

impl Particle {
    fn with_standard_propagator(
        name: String,
        anti_name: String,
        pdg: i32,
        spin: Spin,
        statistics: Statistics,
        color: ColorRepresentation,
        mass: Expr,
    ) -> Self {
        let momentum = Expr::symbol("k");
        let mass2 = Expr::pow(mass.clone(), 2).expect("square");
        let propagator_numerator = match spin {
            Spin::Scalar => Expr::integer(1),
            Spin::Fermion => Expr::add([Expr::apply("slash", [momentum.clone()]), mass.clone()]),
            Spin::Vector if mass.is_zero() => {
                Expr::mul([Expr::integer(-1), Expr::apply("metric", [])])
            }
            Spin::Vector => {
                Expr::apply("unitary_vector_numerator", [momentum.clone(), mass.clone()])
            }
        };
        let propagator_denominator = Expr::add([
            Expr::apply("dot", [momentum.clone(), momentum]),
            Expr::mul([Expr::integer(-1), mass2]),
        ]);
        Self {
            name,
            anti_name,
            pdg,
            spin,
            statistics,
            color,
            mass,
            propagator_numerator,
            propagator_denominator,
        }
    }
}

/// A vertex in the all-incoming convention. Matching uses the particle multiset;
/// slot order remains available to consumers interpreting the tensor rule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InteractionVertex {
    pub particles: Vec<String>,
    pub coupling: Expr,
    pub lorentz_factor: Expr,
    pub color_factor: Expr,
}

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("duplicate or empty particle name {0:?}")]
    ParticleName(String),
    #[error("particle {0:?} has no consistent antiparticle definition")]
    Antiparticle(String),
    #[error("vertex {vertex} refers to unknown particle {particle:?}")]
    UnknownParticle { vertex: usize, particle: String },
    #[error("vertex {0} must have at least three legs")]
    VertexValence(usize),
    #[error("vertex {0} needs zero Grassmann legs or one oriented particle–antiparticle line")]
    FermionFlow(usize),
    #[error("model JSON: {0}")]
    Json(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Model {
    name: String,
    particles: Vec<Particle>,
    vertices: Vec<InteractionVertex>,
    particle_index: BTreeMap<String, usize>,
    conjugates: Vec<usize>,
    representatives: Vec<usize>,
}

/// An imported tree model and the UFO declarations from which it was built.
#[derive(Clone, Debug)]
pub struct UfoModel {
    model: Model,
    metadata: ufo::Metadata,
}

impl UfoModel {
    /// Returns the model, including the topology of reported unsupported vertices.
    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn into_model(self) -> Model {
        self.model
    }

    /// Returns the particle declarations (including `.anti()` results), keyed by binding.
    pub fn particles(&self) -> &BTreeMap<String, UfoParticle> {
        &self.metadata.particles
    }

    /// Returns the declarations keyed by their Python bindings.
    pub fn parameters(&self) -> &BTreeMap<String, UfoParameter> {
        &self.metadata.parameters
    }

    /// Returns the declarations keyed by their Python bindings.
    pub fn couplings(&self) -> &BTreeMap<String, UfoCoupling> {
        &self.metadata.couplings
    }

    /// Returns the declarations keyed by their Python bindings.
    pub fn lorentz(&self) -> &BTreeMap<String, UfoLorentz> {
        &self.metadata.lorentz
    }

    /// Returns the declarations keyed by their Python bindings.
    pub fn vertices(&self) -> &BTreeMap<String, UfoVertex> {
        &self.metadata.vertices
    }

    pub fn report(&self) -> &UfoImportReport {
        &self.metadata.report
    }
}

impl Model {
    /// Reads the five declarative UFO files from a directory; the directory basename is the model name.
    /// Auxiliary modules (e.g. `object_library.py`, `function_library.py`, and `__init__.py`)
    /// are not opened. See [`Self::from_ufo_sources`] for the accepted data and physics conventions.
    pub fn from_ufo_dir(
        directory: impl AsRef<std::path::Path>,
    ) -> Result<UfoModel, UfoImportError> {
        let (name, parts) = ufo::directory(directory.as_ref())?;
        Self::assemble_ufo(name, parts)
    }

    /// Parses file-basename/source pairs for `particles.py`, `parameters.py`, `lorentz.py`,
    /// `couplings.py`, and `vertices.py`. Files with no required declarations may be omitted;
    /// `particles.py` is required. Supports constructor assignments, static imports, and local
    /// `Particle.anti()` assignments. No Python code or auxiliary file is executed.
    /// The model uses zero-width propagators and phase-stripped real tree vertex rules.
    /// Unsupported tensor structures are retained for diagram generation but reject amplitude
    /// evaluation. This is not a loop-level UFO importer.
    pub fn from_ufo_sources(
        name: impl Into<String>,
        sources: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
    ) -> Result<UfoModel, UfoImportError> {
        let name = name.into();
        if name.is_empty() {
            return Err(UfoImportError::Sources(
                "UFO model name must not be empty".into(),
            ));
        }
        Self::assemble_ufo(name, ufo::sources(sources)?)
    }

    fn assemble_ufo(name: String, parts: ufo::ImportParts) -> Result<UfoModel, UfoImportError> {
        let model = Self::new(name, parts.particles, parts.vertices)?;
        Ok(UfoModel {
            model,
            metadata: parts.metadata,
        })
    }

    /// Validates conjugation and interaction legs. Two-point counterterm vertices,
    /// self-conjugate Grassmann fields, and operators without a unique oriented
    /// fermion line per vertex are not supported.
    pub fn new(
        name: impl Into<String>,
        particles: Vec<Particle>,
        vertices: Vec<InteractionVertex>,
    ) -> Result<Self, ModelError> {
        let mut particle_index = BTreeMap::new();
        for (i, p) in particles.iter().enumerate() {
            if p.name.is_empty() || particle_index.insert(p.name.clone(), i).is_some() {
                return Err(ModelError::ParticleName(p.name.clone()));
            }
        }
        let conjugates = particles
            .iter()
            .map(|p| {
                let partner = particle_index.get(&p.anti_name).copied().filter(|&j| {
                    let q = &particles[j];
                    q.anti_name == p.name
                        && q.spin == p.spin
                        && q.statistics == p.statistics
                        && q.color == p.color.conjugate()
                        && q.mass == p.mass
                        && (p.name != q.name || p.statistics == Statistics::Boson)
                });
                partner.ok_or_else(|| ModelError::Antiparticle(p.name.clone()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let representatives: Vec<_> = particles
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let j = conjugates[i];
                let q = &particles[j];
                if (p.pdg <= 0, &p.name) <= (q.pdg <= 0, &q.name) {
                    i
                } else {
                    j
                }
            })
            .collect();
        for (vertex, rule) in vertices.iter().enumerate() {
            if rule.particles.len() < 3 {
                return Err(ModelError::VertexValence(vertex));
            }
            let mut fermions = [0, 0];
            for field in &rule.particles {
                let i = particle_index
                    .get(field)
                    .ok_or_else(|| ModelError::UnknownParticle {
                        vertex,
                        particle: field.clone(),
                    })?;
                if particles[*i].statistics == Statistics::Fermion {
                    fermions[usize::from(representatives[*i] != *i)] += 1;
                }
            }
            if !matches!(fermions, [0, 0] | [1, 1]) {
                return Err(ModelError::FermionFlow(vertex));
            }
        }
        Ok(Self {
            name: name.into(),
            particles,
            vertices,
            particle_index,
            conjugates,
            representatives,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    pub fn particle(&self, name: &str) -> Option<&Particle> {
        self.particle_index.get(name).map(|&i| &self.particles[i])
    }

    pub fn vertices(&self) -> &[InteractionVertex] {
        &self.vertices
    }

    /// One real scalar with a cubic self-interaction.
    pub fn phi3() -> Self {
        Self::from_builtin("phi³", scalar(false))
    }

    /// One real scalar with independent cubic and quartic interactions.
    pub fn phi_3_4() -> Self {
        Self::from_builtin("phi³ + phi⁴", scalar(true))
    }

    /// QED with an electron and a muon, with symbolic masses.
    pub fn qed() -> Self {
        let mut rules = Rules::default();
        rules.photon();
        for (pair, pdg, mass) in [(("e-", "e+"), 11, "m_e"), (("mu-", "mu+"), 13, "m_mu")] {
            rules.charged_fermion(
                pair,
                pdg,
                ColorRepresentation::Singlet,
                mass,
                Expr::symbol("e"),
            );
        }
        Self::from_builtin("QED", rules)
    }

    /// Covariant-gauge QCD with one generic quark flavor and an adjoint ghost.
    pub fn qcd() -> Self {
        let mut rules = Rules::default();
        rules.gluon_sector();
        rules.fermion(
            ("q", "q~"),
            1,
            ColorRepresentation::Fundamental,
            Expr::symbol("m_q"),
        );
        rules.quark_gluon("q", "q~");
        Self::from_builtin("QCD", rules)
    }

    /// The physical-field SM core (unitary electroweak and covariant QCD gauges).
    /// Tensor rule heads encode chiral and non-Abelian structures symbolically.
    pub fn standard_model() -> Self {
        let mut rules = Rules::default();
        rules.photon();
        rules.gluon_sector();
        rules.electroweak_bosons();
        rules.standard_fermions();
        Self::from_builtin("Standard Model", rules)
    }

    fn from_builtin(name: &str, rules: Rules) -> Self {
        Self::new(name, rules.particles, rules.vertices).expect("built-in model is consistent")
    }
}

/// The physical external legs are ordered, and stay individually labeled during
/// graph canonicalization. Outgoing species are crossed for vertex matching.
#[derive(Clone, Debug)]
pub struct Process {
    model: Model,
    incoming: Vec<String>,
    outgoing: Vec<String>,
}

impl Process {
    pub fn new<I, O>(model: Model, incoming: I, outgoing: O) -> Self
    where
        I: IntoIterator,
        I::Item: Into<String>,
        O: IntoIterator,
        O::Item: Into<String>,
    {
        Self {
            model,
            incoming: incoming.into_iter().map(Into::into).collect(),
            outgoing: outgoing.into_iter().map(Into::into).collect(),
        }
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn incoming(&self) -> &[String] {
        &self.incoming
    }

    pub fn outgoing(&self) -> &[String] {
        &self.outgoing
    }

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

/// Filters on connected diagrams. Vetoing a charged particle also vetoes its
/// antiparticle as an internal propagator, but never changes the external state.
#[derive(Clone, Debug)]
pub struct DiagramGenOptions {
    pub particle_veto: BTreeSet<String>,
    pub vertex_allow: Option<BTreeSet<usize>>,
    pub max_vertices: Option<usize>,
    pub allow_self_loops: bool,
    pub max_bridges: Option<usize>,
    pub one_particle_irreducible: bool,
}

impl Default for DiagramGenOptions {
    fn default() -> Self {
        Self {
            particle_veto: BTreeSet::new(),
            vertex_allow: None,
            max_vertices: None,
            allow_self_loops: true,
            max_bridges: None,
            one_particle_irreducible: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GeneratedDiagram {
    graph: FeynmanGraph,
    rules: Vec<usize>,
    symmetry_factor: BigRational,
}

impl GeneratedDiagram {
    pub fn graph(&self) -> &FeynmanGraph {
        &self.graph
    }

    /// Index of the model interaction rule used at this graph vertex.
    pub fn vertex_rule(&self, vertex: VertexId) -> usize {
        self.rules[vertex.index()]
    }

    /// The signed diagram weight: `(-1)^closed_fermion_loops / |Aut(graph)|`.
    pub fn symmetry_factor(&self) -> &BigRational {
        &self.symmetry_factor
    }
}

fn scalar(quartic: bool) -> Rules {
    let mut rules = Rules::default();
    rules.field(
        ("phi", "phi"),
        0,
        Spin::Scalar,
        Statistics::Boson,
        ColorRepresentation::Singlet,
        Expr::symbol("m_phi"),
    );
    rules.vertex(&["phi"; 3], Expr::symbol("g_3"), "1", "1");
    if quartic {
        rules.vertex(&["phi"; 4], Expr::symbol("g_4"), "1", "1");
    }
    rules
}

#[derive(Default)]
struct Rules {
    particles: Vec<Particle>,
    vertices: Vec<InteractionVertex>,
}

impl Rules {
    fn field(
        &mut self,
        names: (&str, &str),
        pdg: i32,
        spin: Spin,
        statistics: Statistics,
        color: ColorRepresentation,
        mass: Expr,
    ) {
        let momentum = Expr::symbol("k");
        let mass2 = Expr::pow(mass.clone(), 2).expect("square");
        let numerator = match spin {
            Spin::Scalar => Expr::integer(1),
            Spin::Fermion => Expr::add([Expr::apply("slash", [momentum.clone()]), mass.clone()]),
            Spin::Vector if mass == Expr::integer(0) => {
                Expr::mul([Expr::integer(-1), Expr::apply("metric", [])])
            }
            Spin::Vector => {
                Expr::apply("unitary_vector_numerator", [momentum.clone(), mass.clone()])
            }
        };
        let particle = Particle {
            name: names.0.into(),
            anti_name: names.1.into(),
            pdg,
            spin,
            statistics,
            color,
            mass,
            propagator_numerator: numerator,
            propagator_denominator: Expr::add([
                Expr::apply("dot", [momentum.clone(), momentum]),
                Expr::mul([Expr::integer(-1), mass2]),
            ]),
        };
        if names.0 != names.1 {
            self.particles.push(Particle {
                name: names.1.into(),
                anti_name: names.0.into(),
                pdg: -pdg,
                color: color.conjugate(),
                ..particle.clone()
            });
        }
        self.particles.push(particle);
    }

    fn vertex(&mut self, fields: &[&str], coupling: Expr, lorentz: &str, color: &str) {
        fn factor(name: &str) -> Expr {
            if name == "1" {
                Expr::integer(1)
            } else {
                Expr::symbol(name)
            }
        }
        self.vertices.push(InteractionVertex {
            particles: fields.iter().map(|&field| field.into()).collect(),
            coupling,
            lorentz_factor: factor(lorentz),
            color_factor: factor(color),
        });
    }

    fn photon(&mut self) {
        self.field(
            ("a", "a"),
            22,
            Spin::Vector,
            Statistics::Boson,
            ColorRepresentation::Singlet,
            Expr::integer(0),
        );
    }

    fn gluon_sector(&mut self) {
        self.field(
            ("g", "g"),
            21,
            Spin::Vector,
            Statistics::Boson,
            ColorRepresentation::Adjoint,
            Expr::integer(0),
        );
        self.field(
            ("ghG", "ghG~"),
            9_000_001,
            Spin::Scalar,
            Statistics::Fermion,
            ColorRepresentation::Adjoint,
            Expr::integer(0),
        );
        let gs = Expr::symbol("g_s");
        self.vertex(&["g"; 3], gs.clone(), "vector3", "structure_constant");
        // The Lorentz and color terms of this standard rule are correlated.
        self.vertex(
            &["g"; 4],
            Expr::pow(gs.clone(), 2).expect("square"),
            "yang_mills4",
            "yang_mills4_color",
        );
        self.vertex(
            &["ghG~", "ghG", "g"],
            gs,
            "ghost_momentum",
            "structure_constant",
        );
    }

    fn fermion(&mut self, pair: (&str, &str), pdg: i32, color: ColorRepresentation, mass: Expr) {
        self.field(pair, pdg, Spin::Fermion, Statistics::Fermion, color, mass);
    }

    fn charged_fermion(
        &mut self,
        pair: (&str, &str),
        pdg: i32,
        color: ColorRepresentation,
        mass: &str,
        charge: Expr,
    ) {
        self.fermion(pair, pdg, color, Expr::symbol(mass));
        self.vertex(
            &[pair.1, pair.0, "a"],
            charge,
            "gamma",
            if color == ColorRepresentation::Singlet {
                "1"
            } else {
                "color_delta"
            },
        );
    }

    fn quark_gluon(&mut self, quark: &str, anti: &str) {
        self.vertex(
            &[anti, quark, "g"],
            Expr::symbol("g_s"),
            "gamma",
            "generator",
        );
    }

    fn electroweak_bosons(&mut self) {
        self.field(
            ("W+", "W-"),
            24,
            Spin::Vector,
            Statistics::Boson,
            ColorRepresentation::Singlet,
            Expr::symbol("m_W"),
        );
        self.field(
            ("Z", "Z"),
            23,
            Spin::Vector,
            Statistics::Boson,
            ColorRepresentation::Singlet,
            Expr::symbol("m_Z"),
        );
        self.field(
            ("H", "H"),
            25,
            Spin::Scalar,
            Statistics::Boson,
            ColorRepresentation::Singlet,
            Expr::symbol("m_H"),
        );
        let e = Expr::symbol("e");
        let gwz = Expr::mul([Expr::symbol("g_2"), Expr::symbol("c_W")]);
        for (v, g) in [("a", e.clone()), ("Z", gwz.clone())] {
            self.vertex(&["W+", "W-", v], g.clone(), "vector3", "1");
            self.vertex(
                &["W+", "W-", v, v],
                Expr::pow(g, 2).expect("square"),
                "vector4",
                "1",
            );
        }
        self.vertex(&["W+", "W-", "a", "Z"], Expr::mul([e, gwz]), "vector4", "1");
        self.vertex(
            &["W+", "W+", "W-", "W-"],
            Expr::pow(Expr::symbol("g_2"), 2).expect("square"),
            "vector4",
            "1",
        );
        for (bosons, mass) in [(["W+", "W-"], "m_W"), (["Z", "Z"], "m_Z")] {
            let m2 = Expr::pow(Expr::symbol(mass), 2).expect("square");
            let v = Expr::symbol("v");
            for (fields, power) in [
                (vec![bosons[0], bosons[1], "H"], -1),
                (vec![bosons[0], bosons[1], "H", "H"], -2),
            ] {
                self.vertex(
                    &fields,
                    Expr::mul([
                        Expr::integer(2),
                        m2.clone(),
                        Expr::pow(v.clone(), power).expect("symbolic inverse"),
                    ]),
                    "metric",
                    "1",
                );
            }
        }
        self.vertex(&["H"; 3], Expr::symbol("g_HHH"), "1", "1");
        self.vertex(&["H"; 4], Expr::symbol("g_HHHH"), "1", "1");
    }

    fn standard_fermions(&mut self) {
        let generations = [
            (
                [("e-", "e+", 11, "m_e"), ("ve", "ve~", 12, "0")],
                [("u", "u~", 2, "m_u"), ("d", "d~", 1, "m_d")],
            ),
            (
                [("mu-", "mu+", 13, "m_mu"), ("vmu", "vmu~", 14, "0")],
                [("c", "c~", 4, "m_c"), ("s", "s~", 3, "m_s")],
            ),
            (
                [("tau-", "tau+", 15, "m_tau"), ("vtau", "vtau~", 16, "0")],
                [("t", "t~", 6, "m_t"), ("b", "b~", 5, "m_b")],
            ),
        ];
        for (leptons, quarks) in generations {
            for ((f, anti, pdg, mass), color, charge, vector_name) in [
                (
                    leptons[0],
                    ColorRepresentation::Singlet,
                    (-1, 1),
                    "z_lepton",
                ),
                (
                    leptons[1],
                    ColorRepresentation::Singlet,
                    (0, 1),
                    "z_neutrino",
                ),
                (quarks[0], ColorRepresentation::Fundamental, (2, 3), "z_up"),
                (
                    quarks[1],
                    ColorRepresentation::Fundamental,
                    (-1, 3),
                    "z_down",
                ),
            ] {
                let color_factor = if color == ColorRepresentation::Singlet {
                    "1"
                } else {
                    "color_delta"
                };
                if charge.0 == 0 {
                    self.fermion((f, anti), pdg, color, Expr::integer(0));
                } else {
                    let electric = Expr::mul([
                        Expr::symbol("e"),
                        Expr::rational(charge.0, charge.1).expect("electric charge"),
                    ]);
                    self.charged_fermion((f, anti), pdg, color, mass, electric);
                    self.vertex(
                        &[anti, f, "H"],
                        Expr::symbol(format!("y_{f}")),
                        "1",
                        color_factor,
                    );
                }
                self.vertex(
                    &[anti, f, "Z"],
                    Expr::symbol("g_Z"),
                    vector_name,
                    color_factor,
                );
                if color != ColorRepresentation::Singlet {
                    self.quark_gluon(f, anti);
                }
            }
            self.vertex(
                &[leptons[0].1, leptons[1].0, "W-"],
                Expr::symbol("g_W"),
                "gamma_left",
                "1",
            );
            self.vertex(
                &[leptons[1].1, leptons[0].0, "W+"],
                Expr::symbol("g_W"),
                "gamma_left",
                "1",
            );
            for (_, other) in generations {
                let (up, down) = (quarks[0], other[1]);
                let v = Expr::symbol(format!("V_{}{}", up.0, down.0));
                self.vertex(
                    &[up.1, down.0, "W+"],
                    Expr::mul([Expr::symbol("g_W"), v.clone()]),
                    "gamma_left",
                    "color_delta",
                );
                self.vertex(
                    &[down.1, up.0, "W-"],
                    Expr::mul([Expr::symbol("g_W"), Expr::apply("conjugate", [v])]),
                    "gamma_left",
                    "color_delta",
                );
            }
        }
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
