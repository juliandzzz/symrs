//! Notebook representations of the exact result and individual annotated graphs.

use std::{collections::BTreeSet, sync::Arc};

use pyo3::prelude::*;
use symrs_qft::lattice::wick::{PropagatorFlavor, Vertex, WickResult, WickTerm};

use crate::{
    core::{
        expr::PyExpr,
        latex::{inline_math, latex},
    },
    display::{
        html,
        svg::{self, Arrow},
    },
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyWickTerm>()?;
    module.add_class::<PyWickResult>()
}

/// Canonical tensor network, exact weight, and its annotated hadron graph.
#[pyclass(frozen, name = "WickTerm", module = "symrs.qft.lattice")]
struct PyWickTerm {
    result: Arc<WickResult>,
    index: usize,
}

type Edge = ((&'static str, String), (&'static str, String), String);

#[pymethods]
impl PyWickTerm {
    /// Return the exact Expr coefficient, including permutation and epsilon signs.
    #[getter]
    fn coefficient(&self) -> PyExpr {
        PyExpr::from_expr(self.term().coefficient().clone())
    }

    /// Return the classification string for the labeled graph.
    ///
    /// For two bilinears per side: direct/crossed are factorized with matched/swapped
    /// vertex IDs, box is an alternating connected cycle, rectangle has an edge
    /// within each side in a connected cycle, and vacuum has two within-side loops.
    /// All other graphs are classified as scalar, connected, or disconnected.
    #[getter]
    fn topology(&self) -> &'static str {
        self.term().topology().as_str()
    }

    /// Return whether the nonempty graph is connected, ignoring edge directions.
    #[getter]
    fn connected(&self) -> bool {
        self.term().connected()
    }

    /// Return ((quark side, id), (antiquark side, id), flavor) edges as a list.
    /// Side is "sink" or "source"; parallel edges are retained. The isospin
    /// representative displays as "light"; see as_expr() for its distinct head.
    #[getter]
    fn edges(&self) -> Vec<Edge> {
        let location = |v: &Vertex| (v.side().as_str(), v.label().to_owned());
        self.term()
            .edges()
            .map(|(a, b, flavor)| (location(a), location(b), flavor.label().to_owned()))
            .collect()
    }

    /// Return a list of booleans marking the isospin representative in edges order.
    #[getter]
    fn isospin_edges(&self) -> Vec<bool> {
        self.term()
            .edges()
            .map(|(_, _, f)| matches!(f, PropagatorFlavor::Light))
            .collect()
    }

    /// Return an exact formal Expr independent of graph annotations.
    fn as_expr(&self) -> PyExpr {
        PyExpr::from_expr(self.term().as_expr())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&latex(&self.term().as_expr()))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Wick term",
            self.topology(),
            &[
                ("Coefficient", self.term().coefficient().to_string()),
                ("Propagators", self.term().edges().count().to_string()),
            ],
        )
    }

    fn _repr_svg_(&self) -> String {
        let vertices = self
            .term()
            .edges()
            .flat_map(|(q, bar, _)| [q, bar])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let nodes = vertices
            .iter()
            .map(|v| format!("{}:{}", v.side().as_str(), v.label()))
            .collect::<Vec<_>>();
        let edges = self
            .term()
            .edges()
            .map(|(q, bar, f)| {
                (
                    vertices
                        .binary_search(&q)
                        .expect("graph contains quark vertex"),
                    vertices
                        .binary_search(&bar)
                        .expect("graph contains antiquark vertex"),
                    f.label().to_owned(),
                    Arrow::Directed,
                )
            })
            .collect::<Vec<_>>();
        svg::directed_graph_svg(self.topology(), &nodes, &edges, &[])
    }
}

impl PyWickTerm {
    fn term(&self) -> &WickTerm {
        &self.result.terms()[self.index]
    }
}

/// Canonical exact sum of all complete flavor-diagonal Grassmann pairings.
#[pyclass(frozen, name = "WickResult", module = "symrs.qft.lattice")]
pub(super) struct PyWickResult(pub(super) Arc<WickResult>);

#[pymethods]
impl PyWickResult {
    /// Return the list of nonzero canonical WickTerm objects.
    #[getter]
    fn terms(&self) -> Vec<PyWickTerm> {
        (0..self.0.terms().len())
            .map(|index| PyWickTerm {
                result: self.0.clone(),
                index,
            })
            .collect()
    }

    /// Return the number of complete pairings before consolidation (int).
    /// Zero-weight words and identically zero component tensors are skipped.
    #[getter]
    fn pairings(&self) -> usize {
        self.0.pairings()
    }

    /// Return an exact formal Expr with WickSum binding the typed dummy indices.
    /// Tensor networks and propagators are unevaluated; graph labels are omitted.
    fn as_expr(&self, py: Python<'_>) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.as_expr()))
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        let terms = self.0.terms().len();
        if terms > 32 {
            inline_math(&format!(r"{terms}\text{{ canonical Wick terms}}"))
        } else {
            py.detach(|| inline_math(&latex(&self.0.as_expr())))
        }
    }

    fn _repr_html_(&self) -> String {
        let terms = self.0.terms();
        html::card(
            "Wick contractions",
            "Exact Grassmann expansion",
            &[
                ("Pairings before consolidation", self.pairings().to_string()),
                ("Canonical terms", terms.len().to_string()),
                (
                    "Connected terms",
                    terms
                        .iter()
                        .filter(|term| term.connected())
                        .count()
                        .to_string(),
                ),
            ],
        )
    }
}
