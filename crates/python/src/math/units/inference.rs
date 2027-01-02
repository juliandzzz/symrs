//! Affine constraints, diagnostics and the symbol table shared by one analysis.

use std::collections::{BTreeMap, BTreeSet};

use pyo3::prelude::*;
use symrs::units::{self, AnalysisError, DimensionEnv, DimensionFormula, DimensionInference};

use super::dimension::{PyDimension, factor, fraction_map};
use crate::coerce::Scalar;
use crate::core::{PyExpr, latex::inline_math};
use crate::display::html;
use crate::support::symrs_error;

pyo3::import_exception!(symrs.units, DimensionMismatch);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDimensionEnv>()?;
    module.add_class::<PyDimensionFormula>()?;
    module.add_class::<PyDimensionInference>()?;
    module.add_function(wrap_pyfunction!(infer_dimension, module)?)?;
    module.add_function(wrap_pyfunction!(check_equation, module)?)
}

/// Symbol or field name to known dimension or shared unknown parameter.
#[pyclass(name = "DimensionEnv", module = "symrs.units")]
#[derive(Default)]
pub(super) struct PyDimensionEnv {
    env: DimensionEnv,
    // The kernel supports lookup but not enumeration, needed for notebook tables.
    names: BTreeSet<String>,
}

impl PyDimensionEnv {
    pub(super) fn analyze<T: Send>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&DimensionEnv) -> Result<T, AnalysisError> + Send,
    ) -> PyResult<T> {
        py.detach(|| work(&self.env)).map_err(analysis_error)
    }
}

#[pymethods]
impl PyDimensionEnv {
    #[new]
    #[pyo3(signature = (bindings=None))]
    fn new(bindings: Option<BTreeMap<String, PyDimension>>) -> Self {
        let mut env = Self::default();
        for (name, dimension) in bindings.unwrap_or_default() {
            env.insert(name, dimension);
        }
        env
    }

    fn insert(&mut self, name: String, dimension: PyDimension) {
        self.env.insert(&name, dimension.0);
        self.names.insert(name);
    }

    fn insert_unknown(&mut self, name: String, parameter: String) {
        self.env.insert_unknown(&name, parameter);
        self.names.insert(name);
    }

    fn get(&self, name: &str) -> Option<PyDimension> {
        self.env.get(name).map(PyDimension)
    }

    fn _repr_html_(&self) -> String {
        let rows = self
            .names
            .iter()
            .map(|name| {
                let dimension = self
                    .get(name)
                    .map_or_else(|| "unknown".to_owned(), |d| d.render(false));
                vec![name.clone(), dimension]
            })
            .collect::<Vec<_>>();
        html::table(&["Symbol", "SI dimension"], &rows)
    }
}

/// Dimension times any free dimension parameters, each raised to a rational power.
#[pyclass(frozen, eq, name = "DimensionFormula", module = "symrs.units")]
#[derive(Eq, PartialEq)]
struct PyDimensionFormula(DimensionFormula);

#[pymethods]
impl PyDimensionFormula {
    #[getter]
    fn constant(&self) -> PyDimension {
        PyDimension(self.0.constant)
    }

    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<BTreeMap<String, Py<PyAny>>> {
        fraction_map(py, &self.0.parameters)
    }

    fn resolved(&self) -> Option<PyDimension> {
        self.0.resolved().map(PyDimension)
    }

    fn __repr__(&self) -> String {
        render(&self.0, false)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&render(&self.0, true))
    }
}

fn render(formula: &DimensionFormula, tex: bool) -> String {
    let mut terms = vec![PyDimension(formula.constant).render(tex)];
    terms.extend(
        formula
            .parameters
            .iter()
            .map(|(name, exponent)| factor(&format!("?{name}"), exponent, tex)),
    );
    terms.join(if tex { r"\," } else { " " })
}

/// Most general dimension of an expression and inferred substitutions for unknowns.
#[pyclass(frozen, eq, name = "DimensionInference", module = "symrs.units")]
#[derive(Eq, PartialEq)]
struct PyDimensionInference(DimensionInference);

#[pymethods]
impl PyDimensionInference {
    #[getter]
    fn dimension(&self) -> PyDimensionFormula {
        PyDimensionFormula(self.0.dimension.clone())
    }

    #[getter]
    fn inferred(&self) -> BTreeMap<String, PyDimensionFormula> {
        self.0
            .inferred
            .iter()
            .map(|(name, formula)| (name.clone(), PyDimensionFormula(formula.clone())))
            .collect()
    }

    /// Require a unique dimension instead of assigning arbitrary free parameters.
    fn resolved(&self) -> PyResult<PyDimension> {
        self.0.resolved().map(PyDimension).map_err(analysis_error)
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![("Result", render(&self.0.dimension, false))];
        rows.extend(
            self.0
                .inferred
                .iter()
                .map(|(name, formula)| (name.as_str(), render(formula, false))),
        );
        html::card("Dimension inference", "SI units and free parameters", &rows)
    }
}

/// Infer a dimension without rewriting the expression or mutating the environment.
#[pyfunction]
fn infer_dimension(
    py: Python<'_>,
    expr: Scalar,
    env: &PyDimensionEnv,
) -> PyResult<PyDimensionInference> {
    env.analyze(py, |env| units::infer_dimension(&expr.0, env))
        .map(PyDimensionInference)
}

/// Unify both sides in a shared environment, treating literal zero polymorphically.
#[pyfunction]
fn check_equation(
    py: Python<'_>,
    lhs: Scalar,
    rhs: Scalar,
    env: &PyDimensionEnv,
) -> PyResult<PyDimensionInference> {
    env.analyze(py, |env| units::check_equation(&lhs.0, &rhs.0, env))
        .map(PyDimensionInference)
}

pub(super) fn analysis_error(error: AnalysisError) -> PyErr {
    match error {
        AnalysisError::Mismatch(details) => DimensionMismatch::new_err((
            PyExpr::from_expr(details.expression),
            PyDimensionFormula(details.expected),
            PyDimensionFormula(details.actual),
        )),
        other => symrs_error(other),
    }
}
