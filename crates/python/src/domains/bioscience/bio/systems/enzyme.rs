//! Exact rooted-tree weights and stationary rate laws on directed graphs.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_bio::systems::enzyme::{KingAltman, Transition};

use crate::coerce::{Scalar, expressions};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::{html, svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTransition>()?;
    module.add_class::<PyKingAltman>()
}

/// One directed transition between zero-based states.
#[pyclass(
    frozen,
    from_py_object,
    name = "Transition",
    module = "symrs.bio.systems"
)]
#[derive(Clone)]
struct PyTransition {
    from: usize,
    to: usize,
    rate: Expr,
}

#[pymethods]
impl PyTransition {
    #[new]
    fn new(from_: usize, to: usize, rate: Scalar) -> Self {
        Self {
            from: from_,
            to,
            rate: rate.0,
        }
    }
}

/// King–Altman rooted-tree weights and their common normalizer.
#[pyclass(frozen, name = "KingAltman", module = "symrs.bio.systems")]
struct PyKingAltman {
    result: KingAltman,
    endpoints: Vec<(usize, usize)>,
}

#[pymethods]
impl PyKingAltman {
    /// Derives stationary weights by summing arborescences directed into each root.
    #[staticmethod]
    fn derive(
        py: Python<'_>,
        state_count: usize,
        transitions: Vec<PyTransition>,
        max_steps: usize,
    ) -> PyResult<Self> {
        py.detach(|| {
            let native: Vec<_> = transitions
                .iter()
                .map(|edge| Transition::new(edge.from, edge.to, edge.rate.clone()))
                .collect();
            let result =
                KingAltman::derive(state_count, &native, max_steps).map_err(symrs_error)?;
            let endpoints = transitions
                .into_iter()
                .map(|edge| (edge.from, edge.to))
                .collect();
            Ok(Self { result, endpoints })
        })
    }

    #[getter]
    fn tree_weights(&self) -> Vec<PyExpr> {
        expressions(self.result.tree_weights().iter().cloned())
    }

    /// Returns stationary occupancy fractions in state order.
    fn fractions(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| expressions(self.result.fractions()))
    }

    /// Returns the stationary rate for signed yields in transition order.
    fn rate_law(&self, py: Python<'_>, total_enzyme: Scalar, yields: Vec<i32>) -> PyResult<PyExpr> {
        py.detach(|| self.result.rate_law(total_enzyme.0, &yields))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let nodes: Vec<_> = (0..self.result.tree_weights().len())
                .map(|state| format!("E{state}"))
                .collect();
            let edges: Vec<_> = self
                .endpoints
                .iter()
                .enumerate()
                .map(|(index, &(from, to))| (from, to, format!("T{index}"), svg::Arrow::Directed))
                .collect();
            svg::directed_graph_svg("King–Altman input transitions", &nodes, &edges, &[])
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows: Vec<_> = self
                .result
                .tree_weights()
                .iter()
                .zip(self.result.fractions())
                .enumerate()
                .map(|(state, (weight, fraction))| {
                    vec![
                        format!("E{state}"),
                        inline_math(&latex(weight)),
                        inline_math(&latex(&fraction)),
                    ]
                })
                .collect();
            let mut out = html::card(
                "KingAltman",
                "Stationary occupancy from directed spanning trees",
                &[
                    ("States", rows.len().to_string()),
                    ("Input transitions", self.endpoints.len().to_string()),
                ],
            );
            out.push_str(&html::table(
                &["State", "Tree weight", "Occupancy fraction"],
                &rows,
            ));
            out
        })
    }
}
