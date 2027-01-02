//! Affine stage loops, local symbolic AD and optional global CSR scatter.

use std::sync::Arc;

use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use symrs_sparse_ad::stage::{self, MappedDerivative as Derivative, StageInput};

use super::{SparseMatrix, SparsityPattern, render_sparsity_svg, sparsity_card};
use crate::coerce::{Scalar, Variable, expressions, scalars};
use crate::core::PyExpr;
use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<StageProgram>()?;
    module.add_class::<StageArray>()?;
    module.add_class::<StageMap>()?;
    module.add_class::<MappedDerivative>()?;
    module.add_class::<ScatterPlan>()
}

/// A binary64 kernel with one loop body and stage-major flat output.
#[pyclass(frozen, module = "symrs.sparse_ad")]
pub(crate) struct StageProgram(stage::StageProgram);

impl From<stage::StageProgram> for StageProgram {
    fn from(program: stage::StageProgram) -> Self {
        Self(program)
    }
}

#[pymethods]
impl StageProgram {
    /// Read variable i from input[offset_i + k * stride_i] in stage k.
    #[staticmethod]
    #[pyo3(signature = (variables, outputs, inputs, stages))]
    fn compile(
        py: Python<'_>,
        variables: Vec<Variable>,
        outputs: Vec<Scalar>,
        inputs: Vec<(usize, usize)>,
        stages: usize,
    ) -> PyResult<Self> {
        py.detach(|| {
            stage::StageProgram::compile(
                &crate::coerce::variables(variables),
                &scalars(outputs),
                &loads(inputs),
                stages,
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn input_len(&self) -> usize {
        self.0.input_len()
    }
    #[getter]
    fn output_len(&self) -> usize {
        self.0.output_len()
    }
    #[getter]
    fn instruction_count(&self) -> usize {
        self.0.instruction_count()
    }
    #[getter]
    fn scratch_len(&self) -> usize {
        self.0.scratch_len()
    }

    fn evaluate(&self, py: Python<'_>, input: Vec<f64>) -> PyResult<Vec<f64>> {
        py.detach(|| {
            if input.len() < self.input_len() {
                return Err(PyValueError::new_err(format!(
                    "expected at least {} input values",
                    self.input_len()
                )));
            }
            let mut output = Vec::new();
            output
                .try_reserve_exact(self.output_len())
                .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
            output.resize(self.output_len(), 0.0);
            self.0.evaluate(&input, &mut output).map_err(symrs_error)?;
            Ok(output)
        })
    }

    /// Emit a C99 function returning zero on success.
    fn emit_c(&self, py: Python<'_>, name: &str) -> PyResult<String> {
        py.detach(|| self.0.emit_c(name)).map_err(symrs_error)
    }

    /// Emit a Rust function returning true on success.
    fn emit_rust(&self, py: Python<'_>, name: &str) -> PyResult<String> {
        py.detach(|| self.0.emit_rust(name)).map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "StageProgram",
            "Binary64 loop kernel",
            &[
                ("Input length", self.input_len().to_string()),
                ("Output length", self.output_len().to_string()),
                ("Instructions", self.instruction_count().to_string()),
            ],
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"F : \mathbb{{R}}^{{{}}} \to \mathbb{{R}}^{{{}}}",
            self.input_len(),
            self.output_len()
        ))
    }
}

fn loads(inputs: Vec<(usize, usize)>) -> Vec<StageInput> {
    inputs
        .into_iter()
        .map(|(offset, stride)| StageInput { offset, stride })
        .collect()
}

/// Shared rectangular expression, scalarized only when a stage is traced.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct StageArray(stage::StageArray);

#[pymethods]
impl StageArray {
    #[new]
    fn new(py: Python<'_>, rows: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| stage::StageArray::from_rows(rows.into_iter().map(scalars).collect()))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.0.shape()
    }

    fn __add__(&self, other: &Self) -> PyResult<Self> {
        self.0.plus(&other.0).map(Self).map_err(symrs_error)
    }
    fn __matmul__(&self, other: &Self) -> PyResult<Self> {
        self.0.matmul(&other.0).map(Self).map_err(symrs_error)
    }
    fn apply(&self, name: String) -> Self {
        Self(self.0.apply(name))
    }
    fn sum(&self) -> Self {
        Self(self.0.sum())
    }

    fn expressions(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.expressions())
            .map(expressions)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let (r, c) = self.shape();
        inline_math(&format!(r"A \in \mathbb{{R}}^{{{r} \times {c}}}"))
    }
}

/// One local array mapped over affine windows. The first `decisions` buffer
/// slots are differentiated; the rest are parameters.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct StageMap {
    inner: Arc<stage::StageMap>,
    stages: usize,
    decisions: usize,
}

#[pymethods]
impl StageMap {
    #[new]
    fn new(
        py: Python<'_>,
        variables: Vec<Variable>,
        outputs: &Bound<'_, PyAny>,
        inputs: Vec<(usize, usize)>,
        stages: usize,
        decisions: usize,
    ) -> PyResult<Self> {
        let array = if let Ok(array) = outputs.cast::<StageArray>() {
            array.get().0.clone()
        } else {
            let row = outputs.extract::<Vec<Scalar>>()?;
            py.detach(|| stage::StageArray::from_rows(vec![scalars(row)]))
                .map_err(symrs_error)?
        };
        let inner = py
            .detach(|| {
                stage::StageMap::new(
                    &crate::coerce::variables(variables),
                    &array,
                    &loads(inputs),
                    stages,
                    decisions,
                )
            })
            .map_err(symrs_error)?;
        Ok(Self {
            inner: Arc::new(inner),
            stages,
            decisions,
        })
    }

    #[getter]
    fn local_outputs(&self) -> Vec<PyExpr> {
        expressions(self.inner.local_outputs().iter().cloned())
    }

    fn compile(&self, py: Python<'_>) -> PyResult<StageProgram> {
        py.detach(|| self.inner.compile())
            .map(StageProgram)
            .map_err(symrs_error)
    }

    /// Differentiate the stacked vector of stage outputs.
    fn jacobian(&self, py: Python<'_>) -> PyResult<MappedDerivative> {
        py.detach(|| OwnedDerivative::try_new(Arc::clone(&self.inner), |map| map.jacobian()))
            .map(MappedDerivative)
            .map_err(symrs_error)
    }

    /// Differentiate the sum of scalar stage costs twice.
    fn hessian(&self, py: Python<'_>) -> PyResult<MappedDerivative> {
        py.detach(|| OwnedDerivative::try_new(Arc::clone(&self.inner), |map| map.hessian()))
            .map(MappedDerivative)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "StageMap",
            "Affine input windows",
            &[
                ("Stages", self.stages.to_string()),
                ("Decisions", self.decisions.to_string()),
                (
                    "Outputs per stage",
                    self.inner.local_outputs().len().to_string(),
                ),
            ],
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"y_k = f(P_k x), \quad 0 \le k < {}", self.stages))
    }
}

// Keep the map alive without building a horizon-sized scatter table.
self_cell::self_cell! {
    struct OwnedDerivative {
        owner: Arc<stage::StageMap>,
        #[covariant]
        dependent: Derivative,
    }
}

/// Local derivative with an optional, separately materialized global layout.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct MappedDerivative(OwnedDerivative);

#[pymethods]
impl MappedDerivative {
    #[getter]
    fn local(&self) -> SparseMatrix {
        SparseMatrix(self.0.borrow_dependent().local().clone())
    }

    fn compile(&self, py: Python<'_>) -> PyResult<StageProgram> {
        py.detach(|| self.0.borrow_dependent().compile())
            .map(StageProgram)
            .map_err(symrs_error)
    }

    fn scatter_plan(&self, py: Python<'_>) -> PyResult<ScatterPlan> {
        py.detach(|| self.0.borrow_dependent().scatter_plan())
            .map(ScatterPlan)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        sparsity_card(
            "Local derivative",
            self.0.borrow_dependent().local().pattern(),
        )
    }
}

/// Sum overlapping stage contributions in global CSR order.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct ScatterPlan(stage::ScatterPlan);

#[pymethods]
impl ScatterPlan {
    #[getter]
    fn pattern(&self) -> SparsityPattern {
        SparsityPattern(self.0.pattern().clone())
    }

    fn scatter(&self, py: Python<'_>, local: Vec<f64>) -> PyResult<Vec<f64>> {
        py.detach(|| {
            let mut global = vec![0.0; self.0.pattern().column_indices().len()];
            self.0.scatter(&local, &mut global).map_err(symrs_error)?;
            Ok(global)
        })
    }

    fn _repr_html_(&self) -> String {
        sparsity_card("Global derivative", self.0.pattern())
    }
    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| render_sparsity_svg("Global derivative", self.0.pattern()))
    }
}
