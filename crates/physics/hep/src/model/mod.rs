//! Particle models, processes, and automatic half-edge diagram generation.

mod builtins;
mod generate;
mod json;
mod ufo;

pub use ufo::{
    UfoCoupling, UfoImportError, UfoImportReport, UfoLorentz, UfoParameter, UfoParameterKind,
    UfoParameterNature, UfoParticle, UfoUnsupportedVertex, UfoVertex,
};

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use symrs_core::Expr;
use thiserror::Error;

use crate::graph::{FeynmanGraph, VertexId};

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
