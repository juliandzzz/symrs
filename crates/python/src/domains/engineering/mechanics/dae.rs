//! Structural incidence analysis and Pantelides reduction of differential–algebraic equations.

use pyo3::prelude::*;
use symrs::{RationalInequalityLimits, SymbolicMatrixLimits};
use symrs_mechanics::dae as d;

use crate::coerce::{Rows, Scalar, Variable, expressions, matrix_rows, scalars, variables};
use crate::core::PyExpr;
use crate::math::real_geometry::PyRealAlgebraic;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<IncidenceGraph>()?;
    module.add_class::<BltDecomposition>()?;
    module.add_class::<BltBlock>()?;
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

/// Reduces residual equations using derivative chains ordered from each base variable upward.
#[pyfunction]
#[pyo3(signature = (residuals, chains, time=None))]
fn pantelides_reduce(
    py: Python<'_>,
    residuals: Vec<Scalar>,
    chains: Vec<Vec<Variable>>,
    time: Option<Variable>,
) -> PyResult<ReducedDae> {
    py.detach(|| {
        let time = time.map_or_else(|| symrs::Symbol::new("t"), |time| time.0);
        let system = d::DaeSystem::new(
            scalars(residuals),
            chains.into_iter().map(variables).collect(),
            time,
        )
        .map_err(symrs_error)?;
        d::pantelides_reduce(&system, d::PantelidesLimits::default())
            .map(ReducedDae)
            .map_err(symrs_error)
    })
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
