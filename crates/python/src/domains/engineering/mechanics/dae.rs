//! Structural incidence analysis and Pantelides reduction of differential–algebraic equations.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::math::{RationalInequalityLimits, SymbolicMatrixLimits};
use symrs_mechanics::dae as d;

use crate::coerce::{Rows, Scalar, Variable, expressions, matrix_rows, scalars, variables};
use crate::core::PyExpr;
use crate::core::latex::inline_math;
use crate::display::html;
use crate::math::real_geometry::PyRealAlgebraic;
use crate::numerics::parameter_values;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<IncidenceGraph>()?;
    module.add_class::<BltDecomposition>()?;
    module.add_class::<BltBlock>()?;
    module.add_class::<DaeSystem>()?;
    module.add_class::<IndexOneDae>()?;
    module.add_class::<ReducedDae>()?;
    module.add_function(wrap_pyfunction!(pantelides_reduce, module)?)?;
    Ok(())
}

/// Bipartite graph of (equation index, variable index) edges.
#[pyclass(frozen, module = "symrs.mechanics")]
struct IncidenceGraph(d::IncidenceGraph, usize);

#[pymethods]
impl IncidenceGraph {
    #[new]
    fn new(
        py: Python<'_>,
        equations: usize,
        variables: usize,
        edges: Vec<(usize, usize)>,
    ) -> PyResult<Self> {
        py.detach(|| {
            d::IncidenceGraph::new(equations, variables, edges, d::StructuralLimits::default())
                .map(|graph| Self(graph, equations))
                .map_err(symrs_error)
        })
    }

    /// Returns matched (equation, variable) pairs in equation order.
    fn maximum_matching(&self, py: Python<'_>) -> Vec<(usize, usize)> {
        py.detach(|| {
            let matching = self.0.maximum_matching();
            (0..self.1)
                .filter_map(|equation| {
                    matching
                        .variable_for(equation)
                        .map(|variable| (equation, variable))
                })
                .collect()
        })
    }

    fn blt_decompose(&self, py: Python<'_>) -> BltDecomposition {
        py.detach(|| BltDecomposition(self.0.decompose()))
    }
}

#[pyclass(frozen, module = "symrs.mechanics")]
struct BltDecomposition(d::BltDecomposition);

#[pymethods]
impl BltDecomposition {
    #[getter]
    fn blocks(&self) -> Vec<BltBlock> {
        self.0.blocks().iter().cloned().map(BltBlock).collect()
    }

    #[getter]
    fn underdetermined(&self) -> Vec<(&'static str, usize)> {
        self.0
            .underdetermined()
            .iter()
            .copied()
            .map(incidence_vertex)
            .collect()
    }

    #[getter]
    fn overdetermined(&self) -> Vec<(&'static str, usize)> {
        self.0
            .overdetermined()
            .iter()
            .copied()
            .map(incidence_vertex)
            .collect()
    }
}

#[pyclass(frozen, module = "symrs.mechanics")]
struct BltBlock(d::BltBlock);

#[pymethods]
impl BltBlock {
    #[getter]
    fn evaluation_order(&self) -> Vec<(usize, usize)> {
        self.0.evaluation_order().to_vec()
    }

    #[getter]
    fn tear_residuals(&self) -> Vec<(usize, usize)> {
        self.0.tear_residuals().to_vec()
    }
}

/// Square residual system with a chain of successive time derivatives per variable.
#[pyclass(frozen, module = "symrs.mechanics")]
struct DaeSystem {
    inner: d::DaeSystem,
    equations: usize,
}

#[pymethods]
impl DaeSystem {
    #[new]
    #[pyo3(signature = (residuals, chains, time=None))]
    fn new(
        py: Python<'_>,
        residuals: Vec<Scalar>,
        chains: Vec<Vec<Variable>>,
        time: Option<Variable>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let equations = residuals.len();
            let time = time.map_or_else(|| symrs::Symbol::new("t"), |time| time.0);
            let inner = d::DaeSystem::new(
                scalars(residuals),
                chains.into_iter().map(variables).collect(),
                time,
            )
            .map_err(symrs_error)?;
            Ok(Self { inner, equations })
        })
    }

    fn reduce(&self, py: Python<'_>) -> PyResult<ReducedDae> {
        py.detach(|| d::pantelides_reduce(&self.inner, d::PantelidesLimits::default()))
            .map(ReducedDae)
            .map_err(symrs_error)
    }

    /// Select a regular local chart and compile its nonlinear block solve.
    fn reduce_at(&self, py: Python<'_>, point: &Bound<'_, PyDict>) -> PyResult<IndexOneDae> {
        let point = parameter_values(Some(point))?;
        py.detach(|| self.inner.reduce_at(&point, d::PantelidesLimits::default()))
            .map(IndexOneDae)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "DaeSystem",
            "Differential-algebraic system",
            &[("Residual equations", self.equations.to_string())],
        )
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"F(t, x, \dot x, \ldots) = 0, \quad F \in \mathbb{{R}}^{{{}}}",
            self.equations
        ))
    }
}

/// A locally regular first-order chart with exact alias reconstruction.
#[pyclass(frozen, module = "symrs.mechanics")]
struct IndexOneDae(d::IndexOneDae);

#[pymethods]
impl IndexOneDae {
    #[getter]
    fn structural_index(&self) -> usize {
        self.0.structural_index()
    }
    #[getter]
    fn reduced_index(&self) -> usize {
        self.0.reduced_index()
    }
    #[getter]
    fn state_derivatives(&self) -> Vec<(String, String)> {
        self.0
            .state_derivatives()
            .iter()
            .map(|(x, dx)| (x.name().to_owned(), dx.name().to_owned()))
            .collect()
    }
    #[getter]
    fn dummy_derivatives(&self) -> Vec<String> {
        self.0
            .dummy_derivatives()
            .iter()
            .map(|s| s.name().to_owned())
            .collect()
    }
    #[getter]
    fn unknowns(&self) -> Vec<String> {
        self.0
            .unknowns()
            .iter()
            .map(|s| s.name().to_owned())
            .collect()
    }
    #[getter]
    fn residuals(&self) -> Vec<PyExpr> {
        expressions(self.0.residuals().iter().cloned())
    }
    #[getter]
    fn aliases(&self) -> BTreeMap<String, PyExpr> {
        self.0
            .aliases()
            .iter()
            .map(|(s, e)| (s.name().to_owned(), PyExpr::from_expr(e.clone())))
            .collect()
    }
    #[getter]
    fn blt(&self) -> BltDecomposition {
        BltDecomposition(self.0.blt().clone())
    }

    /// Return a new point including solved rates, algebraic slots, and aliases.
    #[pyo3(signature = (point, tolerance=1e-12))]
    fn solve(
        &self,
        py: Python<'_>,
        point: &Bound<'_, PyDict>,
        tolerance: f64,
    ) -> PyResult<BTreeMap<String, f64>> {
        let mut point = parameter_values(Some(point))?;
        py.detach(|| {
            self.0.solve(&mut point, tolerance).map_err(symrs_error)?;
            Ok(point
                .into_iter()
                .map(|(s, v)| (s.name().to_owned(), v))
                .collect())
        })
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "IndexOneDae",
            "Local dummy-derivative chart",
            &[
                ("Structural index", self.structural_index().to_string()),
                ("Reduced index", self.reduced_index().to_string()),
                (
                    "Independent states",
                    self.0.state_derivatives().len().to_string(),
                ),
                ("Unknowns", self.0.unknowns().len().to_string()),
            ],
        )
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\operatorname{{ind}} F : {} \to {}",
            self.structural_index(),
            self.reduced_index()
        ))
    }
}

/// Reduces residual equations using derivative chains ordered from each base variable upward.
#[pyfunction]
#[pyo3(signature = (residuals, chains, time=None))]
fn pantelides_reduce(
    py: Python<'_>,
    residuals: Vec<Scalar>,
    chains: Vec<Vec<Variable>>,
    time: Option<Variable>,
) -> PyResult<ReducedDae> {
    DaeSystem::new(py, residuals, chains, time)?.reduce(py)
}

#[pyclass(frozen, module = "symrs.mechanics")]
struct ReducedDae(d::ReducedDae);

#[pymethods]
impl ReducedDae {
    #[getter]
    fn structural_index(&self) -> usize {
        self.0.structural_index()
    }

    #[getter]
    fn reduced_index(&self) -> usize {
        self.0.reduced_index()
    }

    #[getter]
    fn residuals(&self) -> Vec<PyExpr> {
        expressions(self.0.residuals().iter().cloned())
    }

    #[getter]
    fn highest_jets(&self) -> Vec<String> {
        self.0
            .highest_jets()
            .map(|name| name.name().to_owned())
            .collect()
    }

    #[getter]
    fn blt(&self) -> BltDecomposition {
        BltDecomposition(self.0.blt().clone())
    }

    fn consistency_residuals(&self, equation: usize) -> Option<Vec<PyExpr>> {
        self.0
            .consistency_residuals(equation)
            .map(|values| expressions(values.iter().cloned()))
    }

    fn solve_affine(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| {
            matrix_rows(
                &self
                    .0
                    .solve_affine(SymbolicMatrixLimits::default())
                    .map_err(symrs_error)?,
            )
        })
    }

    /// Isolate the regular roots of a specialized one-jet rational polynomial residual.
    fn solve_regular_scalar(&self, py: Python<'_>) -> PyResult<Vec<PyRealAlgebraic>> {
        py.detach(|| {
            self.0
                .solve_regular_scalar(RationalInequalityLimits::default())
        })
        .map(|roots| roots.into_iter().map(PyRealAlgebraic::from).collect())
        .map_err(symrs_error)
    }
}

fn incidence_vertex(vertex: d::IncidenceVertex) -> (&'static str, usize) {
    match vertex {
        d::IncidenceVertex::Equation(index) => ("equation", index),
        d::IncidenceVertex::Variable(index) => ("variable", index),
    }
}
