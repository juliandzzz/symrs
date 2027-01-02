//! Affine simplex weak forms and reusable sparse Galerkin assembly.

use std::sync::Arc;

use pyo3::prelude::*;
use symrs::discretize::fem::weak::{self, Field, Lagrange};
use symrs_sparse_ad::assembly::{self, FemAssembly as Assembly};

use super::{SparsityPattern, StageProgram, render_sparsity_svg, sparsity_card};
use crate::coerce::{Scalar, Variable, variables};
use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SimplexMesh>()?;
    module.add_class::<WeakForm>()?;
    module.add_class::<FemAssembly>()?;
    module.add_class::<LinearSystem>()
}

/// Conforming segment, triangle or tetrahedron mesh; P2 adds shared edge nodes.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct SimplexMesh(Arc<assembly::SimplexMesh>);

#[pymethods]
impl SimplexMesh {
    #[new]
    #[pyo3(signature = (vertices, cells, *, order=1))]
    fn new(
        py: Python<'_>,
        vertices: Vec<Vec<f64>>,
        cells: Vec<Vec<usize>>,
        order: usize,
    ) -> PyResult<Self> {
        let order = match order {
            1 => Lagrange::P1,
            2 => Lagrange::P2,
            _ => return Err(symrs_error("order must be 1 or 2")),
        };
        py.detach(|| assembly::SimplexMesh::new(order, &vertices, &cells))
            .map(|mesh| Self(Arc::new(mesh)))
            .map_err(symrs_error)
    }

    #[getter]
    fn nodes(&self, py: Python<'_>) -> Vec<Vec<f64>> {
        py.detach(|| self.0.nodes().to_vec())
    }
    #[getter]
    fn cells(&self, py: Python<'_>) -> Vec<Vec<usize>> {
        py.detach(|| self.0.cells().to_vec())
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "SimplexMesh",
            "Conforming Lagrange mesh",
            &[
                ("Dimension", self.0.nodes()[0].len().to_string()),
                ("Nodes", self.0.nodes().len().to_string()),
                ("Cells", self.0.cells().len().to_string()),
            ],
        )
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\mathcal{{T}}_h \subset \mathbb{{R}}^{{{}}}, \quad |\mathcal{{T}}_h| = {}",
            self.0.nodes()[0].len(),
            self.0.cells().len()
        ))
    }
}

/// Use a component index for its value, (component, axis) for its partial derivative.
#[derive(FromPyObject)]
enum FieldSpec {
    Value(usize),
    Partial((usize, usize)),
}

impl From<FieldSpec> for Field {
    fn from(spec: FieldSpec) -> Self {
        match spec {
            FieldSpec::Value(i) => Self::Value(i),
            FieldSpec::Partial((i, j)) => Self::Partial(i, j),
        }
    }
}

/// Bilinear (test, trial, coefficient) and linear (test, source) terms.
/// Fields are zero-based component numbers or (component, derivative axis).
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct WeakForm(weak::WeakForm);

#[pymethods]
impl WeakForm {
    #[new]
    #[pyo3(signature = (components, bilinear, linear=Vec::new()))]
    fn new(
        components: usize,
        bilinear: Vec<(FieldSpec, FieldSpec, Scalar)>,
        linear: Vec<(FieldSpec, Scalar)>,
    ) -> Self {
        Self(weak::WeakForm {
            components,
            bilinear: bilinear
                .into_iter()
                .map(|(test, trial, c)| (test.into(), trial.into(), c.0))
                .collect(),
            linear: linear
                .into_iter()
                .map(|(test, f)| (test.into(), f.0))
                .collect(),
        })
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "WeakForm",
            "Galerkin variational problem",
            &[
                ("Field components", self.0.components.to_string()),
                ("Bilinear terms", self.0.bilinear.len().to_string()),
                ("Linear terms", self.0.linear.len().to_string()),
            ],
        )
    }
}

// The native assembly borrows connectivity for boundary integrals. Retain the
// immutable mesh independently of the Python handle, without copying nodes.
self_cell::self_cell! {
    struct MeshAssembly {
        owner: Arc<assembly::SimplexMesh>,
        #[covariant]
        dependent: Assembly,
    }
}

/// Compile a local element tensor once and reuse its geometry and scatter slots.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct FemAssembly(MeshAssembly);

#[pymethods]
impl FemAssembly {
    #[staticmethod]
    fn compile(
        py: Python<'_>,
        mesh: &SimplexMesh,
        coordinates: Vec<Variable>,
        form: &WeakForm,
    ) -> PyResult<Self> {
        py.detach(|| {
            MeshAssembly::try_new(Arc::clone(&mesh.0), |mesh| {
                Assembly::compile(mesh, &variables(coordinates), &form.0)
            })
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn parameters(&self) -> Vec<String> {
        self.0
            .borrow_dependent()
            .parameters()
            .iter()
            .map(|s| s.name().to_owned())
            .collect()
    }

    #[getter]
    fn kernel(&self, py: Python<'_>) -> StageProgram {
        py.detach(|| self.0.borrow_dependent().kernel().clone().into())
    }

    /// Dirichlet pairs are (global DOF, value); Neumann triples are
    /// (exterior facet vertex indices, component, outward flux).
    #[pyo3(signature = (parameters=Vec::new(), dirichlet=Vec::new(), neumann=Vec::new()))]
    fn assemble(
        &self,
        py: Python<'_>,
        parameters: Vec<f64>,
        dirichlet: Vec<(usize, f64)>,
        neumann: Vec<(Vec<usize>, usize, f64)>,
    ) -> PyResult<LinearSystem> {
        py.detach(|| {
            let fluxes = neumann
                .into_iter()
                .map(|(vertices, component, flux)| assembly::Neumann {
                    vertices,
                    component,
                    flux,
                })
                .collect::<Vec<_>>();
            self.0
                .borrow_dependent()
                .assemble(&parameters, &dirichlet, &fluxes)
        })
        .map(LinearSystem)
        .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let compiled = self.0.borrow_dependent();
        html::card(
            "FemAssembly",
            "Compiled element loop",
            &[
                ("Cells", self.0.borrow_owner().cells().len().to_string()),
                ("Parameters", compiled.parameters().len().to_string()),
                (
                    "Instructions",
                    compiled.kernel().instruction_count().to_string(),
                ),
            ],
        )
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"J = \sum_{{e=1}}^{{{}}} P_e^\top J_e P_e",
            self.0.borrow_owner().cells().len()
        ))
    }
}

/// Reduced sparse system J u = b after strong boundary elimination.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct LinearSystem(assembly::LinearSystem);

#[pymethods]
impl LinearSystem {
    #[getter]
    fn pattern(&self, py: Python<'_>) -> SparsityPattern {
        py.detach(|| SparsityPattern(self.0.jacobian().0.clone()))
    }
    #[getter]
    fn values(&self, py: Python<'_>) -> Vec<f64> {
        py.detach(|| self.0.jacobian().1.to_vec())
    }
    #[getter]
    fn rhs(&self, py: Python<'_>) -> Vec<f64> {
        py.detach(|| self.0.rhs().to_vec())
    }

    fn residual(&self, py: Python<'_>, state: Vec<f64>) -> PyResult<Vec<f64>> {
        py.detach(|| self.0.residual(&state)).map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        sparsity_card("LinearSystem", self.0.jacobian().0)
    }
    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| render_sparsity_svg("Galerkin Jacobian", self.0.jacobian().0))
    }
}
