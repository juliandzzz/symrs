//! Levin–Wen string-net models, exact lattice operators, and the Ocneanu tube algebra.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;
use symrs::{Expr, SymbolicExprMatrix};
use symrs_condmat::topological_order::TopologicalOrderError;
use symrs_condmat::topological_order::string_net::{
    DrinfeldCenter as NativeDrinfeldCenter, EmergentAnyon as NativeEmergentAnyon,
    ExactOperator as NativeExactOperator, Orientation, StringNetModel as NativeStringNetModel,
    TrivalentGraph as NativeTrivalentGraph, TubeAlgebra as NativeTubeAlgebra,
};

use super::fusion::FusionCategory;
use super::{TopologicalOrderLimits, check_badge, expr_rows};
use crate::coerce::{Rows, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, matrix_latex};
use crate::display::html::{Tone, badge, card, table};
use crate::display::svg::{Arrow, Edge, directed_graph_svg, sparsity_pattern_svg};
use crate::support::symrs_error;

const EXACT_LATEX_DIMENSION_LIMIT: usize = 4;
const TUBE_BASIS_ROWS_SHOWN: usize = 24;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<TrivalentGraph>()?;
    module.add_class::<ExactOperator>()?;
    module.add_class::<StringNetModel>()?;
    module.add_class::<TubeAlgebra>()?;
    module.add_class::<EmergentAnyon>()?;
    module.add_class::<DrinfeldCenter>()
}

/// A finite trivalent ribbon graph with left-hand face cycles.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
#[derive(Clone)]
struct TrivalentGraph(NativeTrivalentGraph);

#[pymethods]
impl TrivalentGraph {
    /// One oriented polygon with a fixed-size loop and one dangling leg at each vertex.
    #[classmethod]
    fn n_gon_plaquette(_cls: &Bound<'_, PyType>, n: usize) -> PyResult<Self> {
        NativeTrivalentGraph::n_gon_plaquette(n)
            .map(Self)
            .map_err(symrs_error)
    }

    /// The spherical theta spine: two vertices, three edges, and three bigon faces.
    #[classmethod]
    fn theta_graph(_cls: &Bound<'_, PyType>) -> Self {
        Self(NativeTrivalentGraph::theta_graph())
    }

    /// The tetrahedral sphere with four triangular faces.
    #[classmethod]
    fn tetrahedron(_cls: &Bound<'_, PyType>) -> Self {
        Self(NativeTrivalentGraph::tetrahedron())
    }

    /// The torus with one hexagonal face incident to both sides of each of its three edges.
    #[classmethod]
    fn torus_minimal(_cls: &Bound<'_, PyType>) -> Self {
        Self(NativeTrivalentGraph::torus_minimal())
    }

    /// The periodic honeycomb with `lx * ly` hexagons and two vertices per cell.
    #[classmethod]
    fn torus_honeycomb(_cls: &Bound<'_, PyType>, lx: usize, ly: usize) -> PyResult<Self> {
        NativeTrivalentGraph::torus_honeycomb(lx, ly)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.0.vertices().len()
    }

    #[getter]
    fn edge_count(&self) -> usize {
        self.0.edge_count()
    }

    #[getter]
    fn plaquette_count(&self) -> usize {
        self.0.plaquettes().len()
    }

    /// Indices of the dangling edges, in ascending order.
    #[getter]
    fn boundary_edges(&self) -> Vec<usize> {
        self.0.boundary_edges().to_vec()
    }

    /// Genus of the cellular surface if the graph is closed and connected.
    #[getter]
    fn genus(&self) -> Option<usize> {
        self.0.genus()
    }

    fn _repr_svg_(&self) -> String {
        trivalent_graph_svg(&self.0)
    }

    fn __repr__(&self) -> String {
        format!(
            "TrivalentGraph(vertices={}, edges={}, plaquettes={})",
            self.0.vertices().len(),
            self.0.edge_count(),
            self.0.plaquettes().len()
        )
    }
}

/// A square exact symbolic operator with only nonzero entries stored.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
#[derive(Clone)]
struct ExactOperator(NativeExactOperator);

#[pymethods]
impl ExactOperator {
    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    /// The entry in `(row, col)`, or `None` when either index is out of range.
    fn entry(&self, row: usize, col: usize) -> Option<PyExpr> {
        self.0.entry(row, col).map(PyExpr::from_expr)
    }

    /// Nonzero entries as `(row, column, value)`, ordered by column then row.
    fn entries(&self) -> Vec<(usize, usize, PyExpr)> {
        self.0
            .entries()
            .map(|(row, column, value)| (row, column, PyExpr::from_expr(value.clone())))
            .collect()
    }

    /// The dense row-major matrix.
    fn to_dense(&self, py: Python<'_>) -> Rows {
        let rows = py.detach(|| self.dense_rows());
        expr_rows(&rows)
    }

    fn trace(&self, py: Python<'_>) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.trace()))
    }

    /// Exact composition, with the right-hand operand acting first.
    fn multiply(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.multiply(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn adjoint(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.adjoint()))
    }

    /// Equality by exact symbolic zero testing rather than expression syntax.
    fn equals(&self, py: Python<'_>, other: &Self) -> bool {
        py.detach(|| self.0.equals(&other.0))
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let dimension = self.0.dimension();
            let stored = self.0.entries().count();
            sparsity_pattern_svg(
                &format!("Exact operator ({dimension} × {dimension}, {stored} stored)"),
                dimension,
                dimension,
                self.0.entries().map(|(row, column, _)| (row, column)),
            )
        })
    }

    /// Dense LaTeX for small operators; large operators fall back to the sparsity SVG.
    fn _repr_latex_(&self) -> PyResult<Option<String>> {
        let dimension = self.0.dimension();
        if dimension == 0 || dimension > EXACT_LATEX_DIMENSION_LIMIT {
            return Ok(None);
        }
        let matrix = SymbolicExprMatrix::from_rows(self.dense_rows()).map_err(symrs_error)?;
        Ok(Some(inline_math(&matrix_latex(&matrix))))
    }

    fn __repr__(&self) -> String {
        format!(
            "ExactOperator(dimension={}, nonzeros={})",
            self.0.dimension(),
            self.0.entries().count()
        )
    }
}

impl ExactOperator {
    fn dense_rows(&self) -> Vec<Vec<Expr>> {
        let dimension = self.0.dimension();
        (0..dimension)
            .map(|row| {
                (0..dimension)
                    .map(|column| self.0.entry(row, column).expect("in-range operator entry"))
                    .collect()
            })
            .collect()
    }
}

/// The exact Levin–Wen lattice Hamiltonian on the vertex-admissible basis.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
struct StringNetModel(NativeStringNetModel);

#[pymethods]
impl StringNetModel {
    #[new]
    #[pyo3(signature = (category, graph, boundary=None, limits=None))]
    fn new(
        py: Python<'_>,
        category: &FusionCategory,
        graph: &TrivalentGraph,
        boundary: Option<Vec<(usize, usize)>>,
        limits: Option<&TopologicalOrderLimits>,
    ) -> PyResult<Self> {
        let graph = graph.0.clone();
        let boundary = boundary.unwrap_or_default();
        let limits = TopologicalOrderLimits::native(limits);
        py.detach(|| {
            NativeStringNetModel::with_boundary(category.as_ref(), graph, &boundary, limits)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn graph(&self) -> TrivalentGraph {
        TrivalentGraph(self.0.graph().clone())
    }

    #[getter]
    fn category(&self) -> FusionCategory {
        FusionCategory::from(self.0.category().clone())
    }

    /// Number of admissible edge labelings spanning the lattice Hilbert space.
    #[getter]
    fn hilbert_dim(&self) -> usize {
        self.0.admissible_states().len()
    }

    /// Labelings in lexicographic edge order after fixed boundary labels are imposed.
    fn admissible_states(&self) -> Vec<Vec<usize>> {
        self.0.admissible_states().to_vec()
    }

    /// Vertex projector restricted to the admissible basis (hence the identity).
    fn vertex_projector(&self, py: Python<'_>, vertex: usize) -> PyResult<ExactOperator> {
        py.detach(|| self.0.vertex_projector(vertex))
            .map(ExactOperator)
            .map_err(symrs_error)
    }

    /// Inserts the simple loop `s` around the given face and recouples it into the lattice.
    fn plaquette_operator_s(
        &self,
        py: Python<'_>,
        plaquette: usize,
        s: usize,
    ) -> PyResult<ExactOperator> {
        py.detach(|| self.0.plaquette_operator_s(plaquette, s))
            .map(ExactOperator)
            .map_err(symrs_error)
    }

    /// Computes `Σ_s d_s B_p^s / Σ_s d_s²` on the admissible basis.
    fn plaquette_projector(&self, py: Python<'_>, plaquette: usize) -> PyResult<ExactOperator> {
        py.detach(|| self.0.plaquette_projector(plaquette))
            .map(ExactOperator)
            .map_err(symrs_error)
    }

    /// Checks the fusion-ring representation at a face, without numerical tolerances.
    fn verify_plaquette_fusion_algebra(&self, py: Python<'_>, plaquette: usize) -> PyResult<bool> {
        py.detach(|| self.0.verify_plaquette_fusion_algebra(plaquette))
            .map_err(symrs_error)
    }

    /// Checks idempotence and self-adjointness, exactly.
    fn verify_projector(&self, py: Python<'_>, plaquette: usize) -> PyResult<bool> {
        py.detach(|| self.0.verify_projector(plaquette))
            .map_err(symrs_error)
    }

    /// Checks that two face projectors commute.
    fn verify_commutation(&self, py: Python<'_>, p1: usize, p2: usize) -> PyResult<bool> {
        py.detach(|| self.0.verify_commutation(p1, p2))
            .map_err(symrs_error)
    }

    /// Checks commutation with a vertex projector on the admissible basis.
    fn verify_vertex_plaquette_commutation(
        &self,
        py: Python<'_>,
        vertex: usize,
        plaquette: usize,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.0
                .verify_vertex_plaquette_commutation(vertex, plaquette)
        })
        .map_err(symrs_error)
    }

    /// Multiplies the face projectors in graph order, on the vertex-admissible sector.
    fn ground_state_projector(&self, py: Python<'_>) -> PyResult<ExactOperator> {
        py.detach(|| self.0.ground_state_projector())
            .map(ExactOperator)
            .map_err(symrs_error)
    }

    /// Converts the exact ground-space projector trace to a nonnegative integer.
    fn ground_state_degeneracy(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.0.ground_state_degeneracy())
            .map_err(symrs_error)
    }

    /// The exact Hamiltonian `−|V| I − Σ_p B_p` on the admissible basis.
    fn hamiltonian(&self, py: Python<'_>) -> PyResult<ExactOperator> {
        py.detach(|| self.0.hamiltonian())
            .map(ExactOperator)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let graph = self.0.graph();
        card(
            "String-net model",
            "Levin–Wen lattice Hamiltonian on the admissible basis",
            &[
                ("Category rank", self.0.category().ring().rank().to_string()),
                ("Vertices", graph.vertices().len().to_string()),
                ("Edges", graph.edge_count().to_string()),
                ("Plaquettes", graph.plaquettes().len().to_string()),
                ("Boundary legs", graph.boundary_edges().len().to_string()),
                (
                    "Genus",
                    graph
                        .genus()
                        .map_or_else(|| "open surface".to_owned(), |genus| genus.to_string()),
                ),
                (
                    "Hilbert dimension",
                    self.0.admissible_states().len().to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "StringNetModel(hilbert_dim={}, vertices={}, plaquettes={})",
            self.0.admissible_states().len(),
            self.0.graph().vertices().len(),
            self.0.graph().plaquettes().len()
        )
    }
}

/// The exact Ocneanu tube algebra in the orthonormal fusion-path basis.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
struct TubeAlgebra(NativeTubeAlgebra);

#[pymethods]
impl TubeAlgebra {
    #[new]
    #[pyo3(signature = (category, limits=None))]
    fn new(
        py: Python<'_>,
        category: &FusionCategory,
        limits: Option<&TopologicalOrderLimits>,
    ) -> PyResult<Self> {
        let limits = TopologicalOrderLimits::native(limits);
        py.detach(|| NativeTubeAlgebra::with_limits(category.as_ref(), limits))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The vector-space dimension of the tube algebra.
    #[getter]
    fn dim(&self) -> usize {
        self.0.dim()
    }

    /// The basis, ordered lexicographically by `(a, b, c, d)`.
    fn basis(&self) -> Vec<(usize, usize, usize, usize)> {
        self.0
            .basis()
            .iter()
            .map(|tube| (tube.a, tube.b, tube.c, tube.d))
            .collect()
    }

    /// Sparse product of basis tubes `i` and `j`, in increasing output index.
    fn multiply(&self, py: Python<'_>, i: usize, j: usize) -> PyResult<Vec<(usize, PyExpr)>> {
        if i >= self.0.dim() || j >= self.0.dim() {
            return Err(PyValueError::new_err(format!(
                "tube indices must lie in 0..{}",
                self.0.dim()
            )));
        }
        Ok(py
            .detach(|| self.0.multiply(i, j))
            .into_iter()
            .map(|(index, coefficient)| (index, PyExpr::from_expr(coefficient)))
            .collect())
    }

    /// Dense coordinates of the algebra unit, the sum of identity tubes.
    fn identity(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.identity())
    }

    /// Certifies associativity on all triples of composable basis tubes.
    fn verify_associativity(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_associativity())
            .map_err(symrs_error)
    }

    /// A deterministic basis of the commutant of all tubes, in dense coordinates.
    fn center_basis(&self, py: Python<'_>) -> PyResult<Rows> {
        let basis = py.detach(|| self.0.center_basis()).map_err(symrs_error)?;
        Ok(expr_rows(&basis))
    }

    /// Row-major matrix of the positive Dehn twist in center-basis order.
    fn dehn_twist_on_center(&self, py: Python<'_>) -> PyResult<Rows> {
        let twist = py
            .detach(|| self.0.dehn_twist_on_center())
            .map_err(symrs_error)?;
        Ok(expr_rows(&twist))
    }

    /// The simple objects and modular data extracted from the exact tube algebra.
    fn drinfeld_center(&self, py: Python<'_>) -> PyResult<DrinfeldCenter> {
        py.detach(|| self.0.drinfeld_center())
            .map(DrinfeldCenter)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let basis = self.0.basis();
        let shown = basis.len().min(TUBE_BASIS_ROWS_SHOWN);
        let mut rows = vec![
            ("Category rank", self.0.category().ring().rank().to_string()),
            ("Tube dimension", basis.len().to_string()),
        ];
        if shown < basis.len() {
            rows.push(("Basis shown", format!("{shown} of {}", basis.len())));
        }
        let card = card(
            "Tube algebra",
            "Exact Ocneanu tube algebra in the fusion-path basis",
            &rows,
        );
        let table_rows = basis
            .iter()
            .take(shown)
            .enumerate()
            .map(|(index, tube)| {
                vec![
                    index.to_string(),
                    tube.a.to_string(),
                    tube.b.to_string(),
                    tube.c.to_string(),
                    tube.d.to_string(),
                ]
            })
            .collect::<Vec<_>>();
        format!(
            "{card}{}",
            table(&["Index", "a", "b", "c", "d"], &table_rows)
        )
    }

    fn __repr__(&self) -> String {
        format!("TubeAlgebra(dim={})", self.0.dim())
    }
}

/// A simple object in the Drinfeld center of the input fusion category.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
#[derive(Clone)]
struct EmergentAnyon(NativeEmergentAnyon);

#[pymethods]
impl EmergentAnyon {
    #[getter]
    fn index(&self) -> usize {
        self.0.index
    }

    /// Deterministic label in this center presentation.
    #[getter]
    fn label(&self) -> &str {
        &self.0.label
    }

    #[getter]
    fn quantum_dimension(&self) -> PyExpr {
        PyExpr::from_expr(self.0.quantum_dimension.clone())
    }

    /// The eigenvalue of positive annular rotation.
    #[getter]
    fn topological_spin(&self) -> PyExpr {
        PyExpr::from_expr(self.0.topological_spin.clone())
    }

    /// Input-category simple labels and their multiplicities under forgetting.
    #[getter]
    fn flux_support(&self) -> Vec<(usize, usize)> {
        self.0.flux_support.clone()
    }

    /// Dense coordinates in the tube algebra basis.
    #[getter]
    fn central_idempotent(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.central_idempotent.iter().cloned())
    }

    fn _repr_html_(&self) -> String {
        card(
            "Emergent anyon",
            "Simple object of the Drinfeld center",
            &[
                ("Index", self.0.index.to_string()),
                ("Label", self.0.label.clone()),
                (
                    "Quantum dimension",
                    inline_math(&latex(&self.0.quantum_dimension)),
                ),
                (
                    "Topological spin",
                    inline_math(&latex(&self.0.topological_spin)),
                ),
                ("Flux support", flux_support_text(&self.0.flux_support)),
                (
                    "Idempotent size",
                    self.0.central_idempotent.len().to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "EmergentAnyon(index={}, label='{}')",
            self.0.index, self.0.label
        )
    }
}

/// The simple objects and modular data extracted from an exact tube algebra.
#[pyclass(frozen, module = "symrs.condmat.topological_order")]
struct DrinfeldCenter(NativeDrinfeldCenter);

#[pymethods]
impl DrinfeldCenter {
    /// Simple center objects in the same order as the modular and fusion data.
    #[getter]
    fn anyons(&self) -> Vec<EmergentAnyon> {
        self.0.anyons().iter().cloned().map(EmergentAnyon).collect()
    }

    /// Number of simple center objects.
    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }

    /// Total quantum dimension of the center, equal to `sum_a d_a²` of the input.
    #[getter]
    fn total_quantum_dimension(&self) -> PyExpr {
        PyExpr::from_expr(self.0.total_quantum_dimension())
    }

    /// The topological entanglement entropy `ln D` of the center.
    #[getter]
    fn topological_entanglement_entropy(&self) -> PyExpr {
        PyExpr::from_expr(self.0.topological_entanglement_entropy())
    }

    /// The normalized conjugate Hopf pairing, in vacuum-first order.
    #[getter]
    fn s_matrix(&self) -> Rows {
        expr_rows(self.0.s_matrix())
    }

    /// The topological twists, in vacuum-first order.
    #[getter]
    fn t_diagonal(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.t_diagonal().iter().cloned())
    }

    /// Verlinde multiplicities indexed as `fusion[a][b][c] = N_ab^c`.
    #[getter]
    fn fusion_rules(&self) -> Vec<Vec<Vec<usize>>> {
        self.0.fusion_rules()
    }

    /// Checks nonzero centrality, pairwise orthogonal idempotency and completeness.
    fn verify_idempotents(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_idempotents())
            .map_err(symrs_error)
    }

    /// Checks symmetry and unitarity, the dimension identities, and `S² = (ST)³ = C`.
    fn verify_modular_relations(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_modular_relations())
            .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        let idempotents = py.detach(|| self.0.verify_idempotents());
        let modular = py.detach(|| self.0.verify_modular_relations());
        let summary = card(
            "Drinfeld center",
            "Exact modular data of the tube algebra",
            &[
                ("Rank", self.0.rank().to_string()),
                (
                    "Total quantum dimension",
                    inline_math(&latex(&self.0.total_quantum_dimension())),
                ),
                (
                    "Topological entanglement entropy",
                    inline_math(&latex(&self.0.topological_entanglement_entropy())),
                ),
            ],
        );
        let checks = format!(
            r#"<div style="margin:.5em 0;display:flex;gap:.5em;flex-wrap:wrap">{}{}</div>"#,
            show_check("Idempotents", idempotents),
            show_check("Modular relations", modular),
        );
        let rows = self
            .0
            .anyons()
            .iter()
            .map(|anyon| {
                vec![
                    anyon.index.to_string(),
                    anyon.label.clone(),
                    inline_math(&latex(&anyon.quantum_dimension)),
                    inline_math(&latex(&anyon.topological_spin)),
                    flux_support_text(&anyon.flux_support),
                ]
            })
            .collect::<Vec<_>>();
        format!(
            "{summary}{checks}{}",
            table(
                &[
                    "Index",
                    "Label",
                    "Quantum dimension",
                    "Topological spin",
                    "Flux support",
                ],
                &rows,
            )
        )
    }

    fn __repr__(&self) -> String {
        format!("DrinfeldCenter(rank={})", self.0.rank())
    }
}

fn trivalent_graph_svg(graph: &NativeTrivalentGraph) -> String {
    let mut nodes = (0..graph.vertices().len())
        .map(|vertex| format!("v{vertex}"))
        .collect::<Vec<_>>();
    let mut edges = Vec::<Edge>::new();
    for edge in 0..graph.edge_count() {
        let mut outgoing = None;
        let mut incoming = None;
        for (vertex, rotation) in graph.vertices().iter().enumerate() {
            for half in rotation {
                if half.edge() != edge {
                    continue;
                }
                match half.orientation() {
                    Orientation::Outgoing => outgoing = Some(vertex),
                    Orientation::Incoming => incoming = Some(vertex),
                }
            }
        }
        match (outgoing, incoming) {
            (Some(from), Some(to)) => {
                edges.push((from, to, format!("e{edge}"), Arrow::Directed));
            }
            (Some(from), None) => {
                let port = nodes.len();
                nodes.push(format!("boundary e{edge}"));
                edges.push((from, port, format!("e{edge}"), Arrow::Directed));
            }
            (None, Some(to)) => {
                let port = nodes.len();
                nodes.push(format!("boundary e{edge}"));
                edges.push((port, to, format!("e{edge}"), Arrow::Directed));
            }
            (None, None) => {}
        }
    }
    directed_graph_svg("Trivalent ribbon graph", &nodes, &edges, &[])
}

fn show_check(label: &str, result: std::result::Result<bool, TopologicalOrderError>) -> String {
    match result {
        Ok(passed) => check_badge(label, passed),
        Err(error) => badge(&format!("{label}: {error}"), Tone::Caution),
    }
}

fn flux_support_text(support: &[(usize, usize)]) -> String {
    if support.is_empty() {
        return "—".to_owned();
    }
    support
        .iter()
        .map(|(label, multiplicity)| {
            if *multiplicity == 1 {
                label.to_string()
            } else {
                format!("{label}×{multiplicity}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}
