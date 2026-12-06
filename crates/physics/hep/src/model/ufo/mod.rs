//! Static decoding of the declarative tree-level UFO modules. No Python is loaded or executed.

mod declarations;
mod expressions;
mod lowering;
mod syntax;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use num_rational::BigRational;
use thiserror::Error;

use self::declarations::Declarations;
use super::{InteractionVertex, ModelError, Particle};

/// Information not encoded in the lowered particle/propagator rule.
#[derive(Clone, Debug)]
pub struct UfoParticle {
    pub name: String,
    pub anti_name: String,
    pub pdg: i32,
    pub spin: i32,
    pub color: i32,
    pub mass: String,
    pub width: Option<String>,
    pub charge: Option<BigRational>,
    pub texname: Option<String>,
    pub antitexname: Option<String>,
    pub line: Option<String>,
    pub quantum_numbers: BTreeMap<String, BigRational>,
    pub goldstone: bool,
}

/// A UFO parameter. Values are retained as source formulas, not applied as default substitutions.
#[derive(Clone, Debug)]
pub struct UfoParameter {
    pub name: String,
    pub nature: UfoParameterNature,
    pub kind: UfoParameterKind,
    pub value: String,
    pub texname: Option<String>,
    pub lhablock: Option<String>,
    pub lhacode: Option<Vec<i32>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UfoParameterNature {
    External,
    Internal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UfoParameterKind {
    Real,
    Complex,
}

#[derive(Clone, Debug)]
pub struct UfoCoupling {
    pub name: String,
    pub value: String,
    pub order: BTreeMap<String, u32>,
}

#[derive(Clone, Debug)]
pub struct UfoLorentz {
    pub name: String,
    pub spins: Vec<i32>,
    pub structure: String,
}

/// A vertex in UFO slot order. References are normalized to declaration bindings.
#[derive(Clone, Debug)]
pub struct UfoVertex {
    pub name: String,
    pub particles: Vec<String>,
    pub color: Vec<String>,
    pub lorentz: Vec<String>,
    pub couplings: BTreeMap<(usize, usize), String>,
}

/// Well-formed vertices retained for diagram generation but not amplitude evaluation.
#[derive(Clone, Debug, Default)]
pub struct UfoImportReport {
    unsupported: Vec<UfoUnsupportedVertex>,
}

impl UfoImportReport {
    pub fn unsupported(&self) -> &[UfoUnsupportedVertex] {
        &self.unsupported
    }
}

#[derive(Clone, Debug)]
pub struct UfoUnsupportedVertex {
    pub vertex: String,
    pub reason: String,
}

#[derive(Debug, Error)]
pub enum UfoImportError {
    #[error("cannot read UFO source {path:?}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid UFO sources: {0}")]
    Sources(String),
    #[error("UFO {file}:{line}:{column}: {message}")]
    Data {
        file: &'static str,
        line: usize,
        column: usize,
        message: String,
    },
    #[error("UFO model: {0}")]
    Model(#[from] ModelError),
}

#[derive(Clone, Debug)]
pub(super) struct Metadata {
    pub(super) particles: BTreeMap<String, UfoParticle>,
    pub(super) parameters: BTreeMap<String, UfoParameter>,
    pub(super) couplings: BTreeMap<String, UfoCoupling>,
    pub(super) lorentz: BTreeMap<String, UfoLorentz>,
    pub(super) vertices: BTreeMap<String, UfoVertex>,
    pub(super) report: UfoImportReport,
}

pub(super) struct ImportParts {
    pub(super) particles: Vec<Particle>,
    pub(super) vertices: Vec<InteractionVertex>,
    pub(super) metadata: Metadata,
}

pub(super) fn directory(directory: &Path) -> Result<(String, ImportParts), UfoImportError> {
    let directory = directory
        .canonicalize()
        .map_err(|source| UfoImportError::Io {
            path: directory.to_owned(),
            source,
        })?;
    let name = directory
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            UfoImportError::Sources(format!(
                "expected a UTF-8 model directory basename: {directory:?}"
            ))
        })?;
    let mut sources = BTreeMap::new();
    for module in Module::DATA {
        let path = directory.join(module.file());
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                sources.insert(module, text);
            }
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => return Err(UfoImportError::Io { path, source }),
        }
    }
    Ok((name.into(), import(sources)?))
}

pub(super) fn sources(
    sources: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
) -> Result<ImportParts, UfoImportError> {
    let mut files = BTreeMap::new();
    for (file, source) in sources {
        let file = file.as_ref();
        let module = Module::DATA
            .into_iter()
            .find(|module| module.file() == file)
            .ok_or_else(|| UfoImportError::Sources(format!("unsupported source file {file:?}")))?;
        if files.insert(module, source.as_ref().to_owned()).is_some() {
            return Err(UfoImportError::Sources(format!(
                "duplicate source file {file:?}"
            )));
        }
    }
    import(files)
}

fn import(sources: BTreeMap<Module, String>) -> Result<ImportParts, UfoImportError> {
    if !sources.contains_key(&Module::Particles) {
        return Err(UfoImportError::Sources("particles.py is required".into()));
    }
    let documents = sources
        .iter()
        .map(|(&module, text)| Ok((module, syntax::document(module, text)?)))
        .collect::<Result<BTreeMap<_, _>, UfoImportError>>()?;
    let declarations = Declarations::decode(&documents)?;
    let (vertices, report) = lowering::lower(&declarations)?;
    let metadata = Metadata {
        particles: declarations.particles.metadata,
        parameters: declarations.parameters.data,
        couplings: declarations.couplings.data,
        lorentz: declarations.lorentz.data,
        vertices: declarations.vertices.data,
        report,
    };
    Ok(ImportParts {
        particles: declarations.particles.fields.into_values().collect(),
        vertices,
        metadata,
    })
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Module {
    Particles,
    Parameters,
    Couplings,
    Lorentz,
    Vertices,
}

impl Module {
    const DATA: [Self; 5] = [
        Self::Particles,
        Self::Parameters,
        Self::Couplings,
        Self::Lorentz,
        Self::Vertices,
    ];

    fn file(self) -> &'static str {
        match self {
            Self::Particles => "particles.py",
            Self::Parameters => "parameters.py",
            Self::Couplings => "couplings.py",
            Self::Lorentz => "lorentz.py",
            Self::Vertices => "vertices.py",
        }
    }
}

#[derive(Clone, Copy)]
struct Site {
    module: Module,
    line: usize,
    column: usize,
}

impl Site {
    fn error(self, message: impl Into<String>) -> UfoImportError {
        UfoImportError::Data {
            file: self.module.file(),
            line: self.line,
            column: self.column,
            message: message.into(),
        }
    }
}

fn math_function(name: &str) -> bool {
    matches!(
        name,
        "sqrt"
            | "sin"
            | "cos"
            | "tan"
            | "asin"
            | "acos"
            | "atan"
            | "exp"
            | "log"
            | "sinh"
            | "cosh"
            | "tanh"
            | "asinh"
            | "acosh"
            | "atanh"
            | "csc"
            | "sec"
            | "acsc"
            | "asec"
            | "cot"
            | "abs"
    )
}
