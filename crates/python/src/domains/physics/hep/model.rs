//! Physics models and process diagram generation.

use std::collections::BTreeMap;
use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs_hep::{
    DiagramGenOptions, GeneratedDiagram, Model, Process, UfoModel, UfoParameterKind,
    UfoParameterNature, UfoParticle,
};

use super::graph::PyFeynmanGraph;

/// A validated particle-physics model.
#[pyclass(frozen, name = "Model", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyModel {
    pub(crate) inner: Model,
}

#[pymethods]
impl PyModel {
    #[staticmethod]
    fn phi3() -> Self {
        Self {
            inner: Model::phi3(),
        }
    }

    #[staticmethod]
    fn phi_3_4() -> Self {
        Self {
            inner: Model::phi_3_4(),
        }
    }

    #[staticmethod]
    fn qed() -> Self {
        Self {
            inner: Model::qed(),
        }
    }

    #[staticmethod]
    fn qcd() -> Self {
        Self {
            inner: Model::qcd(),
        }
    }

    #[staticmethod]
    fn standard_model() -> Self {
        Self {
            inner: Model::standard_model(),
        }
    }

    /// Decode a model from the exact JSON codec.
    #[staticmethod]
    fn from_json(source: &str) -> PyResult<Self> {
        Model::from_json(source)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// Read a tree-level UFO directory without importing or executing Python source.
    /// The resolved directory basename becomes the model name.
    /// Invalid or unreadable UFO input raises ValueError.
    #[staticmethod]
    fn from_ufo_dir(py: Python<'_>, path: PathBuf) -> PyResult<PyUfoModel> {
        py.detach(|| Model::from_ufo_dir(path))
            .map(|inner| PyUfoModel { inner })
            .map_err(value_error)
    }

    /// Parse a dict of UFO file basenames to source strings without executing them.
    /// The supported files are particles.py (required), parameters.py, couplings.py,
    /// lorentz.py, and vertices.py. Invalid UFO input raises ValueError.
    #[staticmethod]
    fn from_ufo_sources(
        py: Python<'_>,
        name: String,
        files: &Bound<'_, PyDict>,
    ) -> PyResult<PyUfoModel> {
        let sources = files
            .items()
            .iter()
            .map(|item| item.extract::<(String, String)>())
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| Model::from_ufo_sources(name, sources))
            .map(|inner| PyUfoModel { inner })
            .map_err(value_error)
    }

    /// Deterministic exact JSON serialization.
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_owned()
    }

    fn __repr__(&self) -> String {
        format!("Model({:?})", self.inner.name())
    }
}

/// An imported tree model and its original UFO declaration metadata.
#[pyclass(frozen, name = "UfoModel", module = "symrs.hep")]
pub struct PyUfoModel {
    inner: UfoModel,
}

#[pymethods]
impl PyUfoModel {
    /// The model for diagram generation, including unsupported interaction topologies.
    #[getter]
    fn model(&self) -> PyModel {
        PyModel {
            inner: self.inner.model().clone(),
        }
    }

    /// Particle declarations keyed by binding, including generated antiparticles.
    /// Charge and quantum numbers are exact fractions.
    fn particles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        declaration_dict(py, self.inner.particles(), particle_record)
    }

    /// Parameter declarations keyed by binding, with values retained as source formulas.
    fn parameters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        declaration_dict(py, self.inner.parameters(), |row, parameter| {
            let nature = match parameter.nature {
                UfoParameterNature::External => "external",
                UfoParameterNature::Internal => "internal",
            };
            let kind = match parameter.kind {
                UfoParameterKind::Real => "real",
                UfoParameterKind::Complex => "complex",
            };
            row.set_item("name", &parameter.name)?;
            row.set_item("nature", nature)?;
            row.set_item("kind", kind)?;
            row.set_item("value", &parameter.value)?;
            row.set_item("texname", parameter.texname.as_deref())?;
            row.set_item("lhablock", parameter.lhablock.as_deref())?;
            row.set_item("lhacode", parameter.lhacode.as_deref())
        })
    }

    /// Coupling declarations keyed by binding, with source formulas and perturbative orders.
    fn couplings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        declaration_dict(py, self.inner.couplings(), |row, coupling| {
            row.set_item("name", &coupling.name)?;
            row.set_item("value", &coupling.value)?;
            row.set_item("order", &coupling.order)
        })
    }

    /// Lorentz declarations keyed by binding, with UFO spin codes and source structures.
    fn lorentz<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        declaration_dict(py, self.inner.lorentz(), |row, lorentz| {
            row.set_item("name", &lorentz.name)?;
            row.set_item("spins", &lorentz.spins)?;
            row.set_item("structure", &lorentz.structure)
        })
    }

    /// Vertex declarations keyed by binding. Coupling keys are zero-based (color, Lorentz) slots.
    fn vertices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        declaration_dict(py, self.inner.vertices(), |row, vertex| {
            row.set_item("name", &vertex.name)?;
            row.set_item("particles", &vertex.particles)?;
            row.set_item("color", &vertex.color)?;
            row.set_item("lorentz", &vertex.lorentz)?;
            row.set_item("couplings", &vertex.couplings)
        })
    }

    /// Report dictionaries with declared vertex names and reasons they cannot be evaluated.
    fn unsupported_vertices<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .report()
            .unsupported()
            .iter()
            .map(|unsupported| {
                let row = PyDict::new(py);
                row.set_item("vertex", &unsupported.vertex)?;
                row.set_item("reason", &unsupported.reason)?;
                Ok(row)
            })
            .collect()
    }
}

/// An ordered external state evaluated against a model.
#[pyclass(frozen, name = "Process", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyProcess {
    pub(crate) inner: Process,
}

#[pymethods]
impl PyProcess {
    #[new]
    fn new(model: PyRef<'_, PyModel>, incoming: Vec<String>, outgoing: Vec<String>) -> Self {
        Self {
            inner: Process::new(model.inner.clone(), incoming, outgoing),
        }
    }

    #[getter]
    fn incoming(&self) -> Vec<String> {
        self.inner.incoming().to_vec()
    }

    #[getter]
    fn outgoing(&self) -> Vec<String> {
        self.inner.outgoing().to_vec()
    }

    /// Enumerate connected diagrams of the given loop order.
    #[pyo3(signature = (loops = 0))]
    fn generate_diagrams(&self, loops: usize) -> Vec<PyGeneratedDiagram> {
        self.inner
            .generate_diagrams(loops, &DiagramGenOptions::default())
            .into_iter()
            .map(|inner| PyGeneratedDiagram { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Process({:?} -> {:?})",
            self.inner.incoming(),
            self.inner.outgoing()
        )
    }
}

impl PyProcess {
    pub(crate) fn process(&self) -> &Process {
        &self.inner
    }
}

/// One generated diagram together with its signed symmetry weight.
#[pyclass(frozen, name = "GeneratedDiagram", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyGeneratedDiagram {
    inner: GeneratedDiagram,
}

#[pymethods]
impl PyGeneratedDiagram {
    #[getter]
    fn graph(&self) -> PyFeynmanGraph {
        PyFeynmanGraph::from_inner(self.inner.graph().clone())
    }

    /// The signed weight `(-1)^closed_fermion_loops / |Aut(graph)|`.
    #[getter]
    fn weight(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        super::rational_object(py, self.inner.symmetry_factor())
    }

    fn __repr__(&self) -> String {
        format!(
            "GeneratedDiagram(loops={}, weight={})",
            self.inner.graph().loop_number(),
            self.inner.symmetry_factor()
        )
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyModel>()?;
    module.add_class::<PyProcess>()?;
    module.add_class::<PyGeneratedDiagram>()?;
    module.add_class::<PyUfoModel>()?;
    Ok(())
}

fn declaration_dict<'py, T>(
    py: Python<'py>,
    declarations: &BTreeMap<String, T>,
    write_record: impl Fn(&Bound<'py, PyDict>, &T) -> PyResult<()>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    for (binding, declaration) in declarations {
        let row = PyDict::new(py);
        write_record(&row, declaration)?;
        result.set_item(binding, row)?;
    }
    Ok(result)
}

fn particle_record(row: &Bound<'_, PyDict>, particle: &UfoParticle) -> PyResult<()> {
    let py = row.py();
    let charge = particle
        .charge
        .as_ref()
        .map(|value| super::rational_object(py, value))
        .transpose()?;
    let quantum_numbers = PyDict::new(py);
    for (name, value) in &particle.quantum_numbers {
        quantum_numbers.set_item(name, super::rational_object(py, value)?)?;
    }
    row.set_item("name", &particle.name)?;
    row.set_item("anti_name", &particle.anti_name)?;
    row.set_item("pdg", particle.pdg)?;
    row.set_item("spin", particle.spin)?;
    row.set_item("color", particle.color)?;
    row.set_item("mass", &particle.mass)?;
    row.set_item("width", particle.width.as_deref())?;
    row.set_item("charge", charge)?;
    row.set_item("texname", particle.texname.as_deref())?;
    row.set_item("antitexname", particle.antitexname.as_deref())?;
    row.set_item("line", particle.line.as_deref())?;
    row.set_item("quantum_numbers", quantum_numbers)?;
    row.set_item("goldstone", particle.goldstone)
}

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}
