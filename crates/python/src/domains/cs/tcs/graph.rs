//! Exact graph algorithms and independently verifiable certificates.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs_tcs::{
    TcsLimits,
    graph::{self, chordal, flow, isomorphism, matching, planarity, treewidth},
};

use crate::display::{html, svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<UndirectedGraph>()?;
    module.add_class::<TreeDecomposition>()?;
    module.add_class::<ChordalDecomposition>()?;
    module.add_class::<PlanarityCertificate>()?;
    module.add_class::<MatchingCertificate>()?;
    module.add_class::<CanonicalLabeling>()?;
    module.add_class::<FlowCertificate>()?;
    module.add_function(wrap_pyfunction!(exact_treewidth, module)?)?;
    module.add_function(wrap_pyfunction!(chordal_decomposition, module)?)?;
    module.add_function(wrap_pyfunction!(certify_planarity, module)?)?;
    module.add_function(wrap_pyfunction!(maximum_matching, module)?)?;
    module.add_function(wrap_pyfunction!(canonical_labeling, module)?)?;
    module.add_function(wrap_pyfunction!(graph_isomorphism, module)?)?;
    module.add_function(wrap_pyfunction!(max_flow, module)?)?;
    module.add_function(wrap_pyfunction!(tree_decomposition_from_order, module)?)?;
    Ok(())
}

type Edge = (usize, usize);
type Arc = (usize, usize, BigInt);

#[pyclass(frozen, module = "symrs.tcs.graph")]
pub(super) struct UndirectedGraph(pub(super) graph::UndirectedGraph);

#[pymethods]
impl UndirectedGraph {
    #[new]
    fn new(py: Python<'_>, order: usize, edges: Vec<Edge>) -> PyResult<Self> {
        py.detach(|| graph::UndirectedGraph::new(order, &edges, TcsLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }
    #[getter]
    fn edges(&self) -> Vec<Edge> {
        self.0.edges().to_vec()
    }
    fn _repr_svg_(&self) -> Option<String> {
        if self.0.order() > 32 {
            return None;
        }
        Some(undirected_svg(
            "Simple graph",
            (0..self.0.order()).map(|i| i.to_string()).collect(),
            self.0.edges(),
        ))
    }
}

#[pyclass(frozen, module = "symrs.tcs.graph")]
struct TreeDecomposition(treewidth::TreeDecomposition);

#[pymethods]
impl TreeDecomposition {
    #[getter]
    fn bags(&self) -> Vec<Vec<usize>> {
        self.0.bags().to_vec()
    }
    #[getter]
    fn tree_edges(&self) -> Vec<Edge> {
        self.0.tree_edges().to_vec()
    }
    #[getter]
    fn width(&self) -> usize {
        self.0.width()
    }
    fn verify(&self, py: Python<'_>, graph: &UndirectedGraph) -> PyResult<()> {
        py.detach(|| self.0.verify(&graph.0, TcsLimits::default()))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Tree decomposition",
            "Tree-structured cover of a graph",
            &[
                ("Width", self.0.width().to_string()),
                ("Bags", self.0.bags().len().to_string()),
            ],
        )
    }
    fn _repr_svg_(&self) -> Option<String> {
        if self.0.bags().len() > 32 {
            return None;
        }
        let labels = self.0.bags().iter().map(|bag| format!("{bag:?}")).collect();
        Some(undirected_svg(
            "Tree decomposition",
            labels,
            self.0.tree_edges(),
        ))
    }
}

#[pyclass(frozen, module = "symrs.tcs.graph")]
struct ChordalDecomposition(chordal::ChordalDecomposition);

#[pymethods]
impl ChordalDecomposition {
    #[getter]
    fn perfect_elimination_order(&self) -> Vec<usize> {
        self.0.perfect_elimination_order().to_vec()
    }
    #[getter]
    fn clique_tree(&self) -> TreeDecomposition {
        TreeDecomposition(self.0.clique_tree().clone())
    }
    fn verify(&self, py: Python<'_>, graph: &UndirectedGraph) -> PyResult<()> {
        py.detach(|| self.0.verify(&graph.0, TcsLimits::default()))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Chordal decomposition",
            "Perfect elimination and maximal cliques",
            &[("Order", format!("{:?}", self.0.perfect_elimination_order()))],
        )
    }
}

#[pyclass(frozen, module = "symrs.tcs.graph")]
struct PlanarityCertificate(planarity::PlanarityCertificate);

#[pymethods]
impl PlanarityCertificate {
    #[getter]
    fn is_planar(&self) -> bool {
        matches!(self.0, planarity::PlanarityCertificate::Planar(_))
    }
    #[getter]
    fn rotation_system(&self) -> Option<Vec<Vec<usize>>> {
        match &self.0 {
            planarity::PlanarityCertificate::Planar(embedding) => Some(embedding.rotations.clone()),
            planarity::PlanarityCertificate::NonPlanar(_) => None,
        }
    }
    #[getter]
    fn kuratowski_paths(&self) -> Option<Vec<Vec<usize>>> {
        match &self.0 {
            planarity::PlanarityCertificate::NonPlanar(subdivision) => {
                Some(subdivision.paths.clone())
            }
            planarity::PlanarityCertificate::Planar(_) => None,
        }
    }
    fn verify(&self, py: Python<'_>, graph: &UndirectedGraph) -> PyResult<bool> {
        py.detach(|| self.0.verify(&graph.0, TcsLimits::default()))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Planarity certificate",
            "Spherical embedding or forbidden subdivision",
            &[("Planar", self.is_planar().to_string())],
        )
    }
}

#[pyclass(frozen, module = "symrs.tcs.graph")]
struct MatchingCertificate(matching::MatchingCertificate);

#[pymethods]
impl MatchingCertificate {
    #[getter]
    fn edges(&self) -> Vec<Edge> {
        self.0.edges.clone()
    }
    #[getter]
    fn barrier(&self) -> Vec<usize> {
        self.0.barrier.clone()
    }
    fn verify(&self, py: Python<'_>, graph: &UndirectedGraph) -> PyResult<()> {
        py.detach(|| self.0.verify(&graph.0, TcsLimits::default()))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Maximum matching",
            "Tutte–Berge optimality certificate",
            &[
                ("Matching size", self.0.edges.len().to_string()),
                ("Barrier", format!("{:?}", self.0.barrier)),
            ],
        )
    }
}

#[pyclass(frozen, module = "symrs.tcs.graph")]
struct CanonicalLabeling(isomorphism::CanonicalLabeling);

#[pymethods]
impl CanonicalLabeling {
    #[getter]
    fn vertex_order(&self) -> Vec<usize> {
        self.0.vertex_order().to_vec()
    }
    #[getter]
    fn canonical_edges(&self) -> Vec<Edge> {
        self.0.canonical_edges().to_vec()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Canonical graph labeling",
            "Canonical edge list plus realizing vertex order",
            &[("Vertices", format!("{:?}", self.0.vertex_order()))],
        )
    }
}

#[pyclass(frozen, module = "symrs.tcs.graph")]
struct FlowCertificate(flow::FlowCertificate);

#[pymethods]
impl FlowCertificate {
    #[getter]
    fn value(&self) -> BigInt {
        self.0.value.clone()
    }
    #[getter]
    fn arc_flows(&self) -> Vec<BigInt> {
        self.0.arc_flows.clone()
    }
    #[getter]
    fn source_side(&self) -> Vec<bool> {
        self.0.source_side.clone()
    }
    fn verify(
        &self,
        py: Python<'_>,
        order: usize,
        arcs: Vec<Arc>,
        source: usize,
        sink: usize,
    ) -> PyResult<()> {
        let arcs = flow_arcs(arcs);
        py.detach(|| {
            self.0
                .verify(order, &arcs, source, sink, TcsLimits::default())
        })
        .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Maximum flow",
            "Flow and minimum-cut optimality certificate",
            &[
                ("Value", self.0.value.to_string()),
                ("Arc count", self.0.arc_flows.len().to_string()),
            ],
        )
    }
}

#[pyfunction]
fn exact_treewidth(py: Python<'_>, graph: &UndirectedGraph) -> PyResult<TreeDecomposition> {
    py.detach(|| treewidth::exact_treewidth(&graph.0, TcsLimits::default()))
        .map(TreeDecomposition)
        .map_err(symrs_error)
}

#[pyfunction]
fn chordal_decomposition(
    py: Python<'_>,
    graph: &UndirectedGraph,
) -> PyResult<Option<ChordalDecomposition>> {
    py.detach(|| chordal::chordal_decomposition(&graph.0, TcsLimits::default()))
        .map(|result| result.map(ChordalDecomposition))
        .map_err(symrs_error)
}

#[pyfunction]
fn certify_planarity(py: Python<'_>, graph: &UndirectedGraph) -> PyResult<PlanarityCertificate> {
    py.detach(|| planarity::certify_planarity(&graph.0, TcsLimits::default()))
        .map(PlanarityCertificate)
        .map_err(symrs_error)
}

#[pyfunction]
fn maximum_matching(py: Python<'_>, graph: &UndirectedGraph) -> PyResult<MatchingCertificate> {
    py.detach(|| matching::maximum_matching(&graph.0, TcsLimits::default()))
        .map(MatchingCertificate)
        .map_err(symrs_error)
}

#[pyfunction]
fn canonical_labeling(py: Python<'_>, graph: &UndirectedGraph) -> PyResult<CanonicalLabeling> {
    py.detach(|| isomorphism::canonical_labeling(&graph.0, TcsLimits::default()))
        .map(CanonicalLabeling)
        .map_err(symrs_error)
}

#[pyfunction]
fn graph_isomorphism(
    py: Python<'_>,
    left: &UndirectedGraph,
    right: &UndirectedGraph,
) -> PyResult<Option<Vec<usize>>> {
    py.detach(|| isomorphism::graph_isomorphism(&left.0, &right.0, TcsLimits::default()))
        .map_err(symrs_error)
}

#[pyfunction]
fn max_flow(
    py: Python<'_>,
    order: usize,
    arcs: Vec<Arc>,
    source: usize,
    sink: usize,
) -> PyResult<FlowCertificate> {
    let arcs = flow_arcs(arcs);
    py.detach(|| flow::max_flow(order, &arcs, source, sink, TcsLimits::default()))
        .map(FlowCertificate)
        .map_err(symrs_error)
}

#[pyfunction]
fn tree_decomposition_from_order(
    py: Python<'_>,
    graph: &UndirectedGraph,
    order: Vec<usize>,
) -> PyResult<TreeDecomposition> {
    py.detach(|| treewidth::tree_decomposition_from_order(&graph.0, &order, TcsLimits::default()))
        .map(TreeDecomposition)
        .map_err(symrs_error)
}

fn flow_arcs(arcs: Vec<Arc>) -> Vec<flow::FlowArc> {
    arcs.into_iter()
        .map(|(from, to, capacity)| flow::FlowArc::new(from, to, capacity))
        .collect()
}

fn undirected_svg(title: &str, nodes: Vec<String>, edges: &[Edge]) -> String {
    let edges = edges
        .iter()
        .map(|&(u, v)| (u, v, String::new(), svg::Arrow::Undirected))
        .collect::<Vec<_>>();
    svg::directed_graph_svg(title, &nodes, &edges, &[])
}
