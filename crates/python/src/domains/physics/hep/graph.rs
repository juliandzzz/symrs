//! Feynman topology, Symanzik polynomials, and momentum routing.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use crate::core::{Expr, PyExpr, Symbol};
use crate::display::svg::{Arrow, directed_graph_svg};
use num_bigint::BigUint;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs_hep::graph::{
    ExternalLeg, FeynmanGraph, GraphIbpError, InternalEdge, SymanzikPolynomials, VertexId,
};
use symrs_hep::hyperlog::fubini::{
    LinearReducibilityOptions,
    analyze_graph_linear_reducibility as rust_analyze_graph_linear_reducibility,
    analyze_projective_linear_reducibility,
};
use symrs_hep::hyperlog::integrate::{
    GraphPeriodOptions, HyperlogLimits, IntegrationSettings, integrate_graph_period_with,
    integrate_projective_graph_period_with,
};
use symrs_hep::ibp::{IntegralFamily, Propagator, SeedBounds};

use crate::support::symrs_error;

use super::hyperlog::linear_reducibility_report;

type InternalEdgeSpec<'py> = (usize, usize, Bound<'py, PyAny>);
type ExternalLegSpec<'py> = (usize, String, Bound<'py, PyAny>);
type RoutedPropagator = (Vec<i32>, Vec<i32>, PyExpr);

pub(super) fn gram_matrix(value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Expr>>> {
    let mut rows = Vec::new();
    for row in value.try_iter()? {
        let mut entries = Vec::new();
        for entry in row?.try_iter()? {
            entries.push(PyExpr::coerce_expr(&entry?)?);
        }
        rows.push(entries);
    }
    Ok(rows)
}

/// A half-edge Feynman graph with exact masses and external kinematics.
#[pyclass(frozen, name = "FeynmanGraph", module = "symrs.hep")]
pub struct PyFeynmanGraph {
    graph: FeynmanGraph,
    cut_invariants: BTreeMap<Vec<String>, Expr>,
}

#[pymethods]
impl PyFeynmanGraph {
    #[new]
    fn create() -> Self {
        Self::new(FeynmanGraph::new())
    }

    /// Import a Graphviz DOT graph. Edge `id` attributes fix denominator order.
    #[staticmethod]
    fn from_dot(dot: &str) -> PyResult<Self> {
        FeynmanGraph::from_dot(dot)
            .map(Self::new)
            .map_err(symrs_error)
    }

    #[staticmethod]
    #[pyo3(signature = (s=None, t=None))]
    fn crossed_double_box(
        s: Option<&Bound<'_, PyAny>>,
        t: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let graph = FeynmanGraph::crossed_double_box();
        match (s, t) {
            (Some(s), Some(t)) => Self::four_point(graph, s, t),
            (None, None) => Ok(Self::new(graph)),
            _ => Err(PyValueError::new_err(
                "crossed_double_box requires both s and t when kinematics are provided",
            )),
        }
    }

    #[staticmethod]
    fn massless_planar_triangle(off_shell: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::new(FeynmanGraph::massless_planar_triangle(
            PyExpr::coerce_expr(off_shell)?,
        )))
    }

    #[staticmethod]
    #[pyo3(signature = (mass_sq, s=None, t=None))]
    fn massive_box(
        mass_sq: &Bound<'_, PyAny>,
        s: Option<&Bound<'_, PyAny>>,
        t: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let graph = FeynmanGraph::massive_box(PyExpr::coerce_expr(mass_sq)?);
        match (s, t) {
            (Some(s), Some(t)) => Self::four_point(graph, s, t),
            (None, None) => Ok(Self::new(graph)),
            _ => Err(PyValueError::new_err(
                "massive_box requires both s and t when kinematics are provided",
            )),
        }
    }
    #[staticmethod]
    fn tadpole(mass_sq: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::new(FeynmanGraph::tadpole(PyExpr::coerce_expr(
            mass_sq,
        )?)))
    }

    #[staticmethod]
    fn massless_bubble(s: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::new(FeynmanGraph::massless_bubble(
            PyExpr::coerce_expr(s)?,
        )))
    }

    #[staticmethod]
    fn equal_mass_bubble(s: &Bound<'_, PyAny>, mass_sq: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::new(FeynmanGraph::equal_mass_bubble(
            PyExpr::coerce_expr(mass_sq)?,
            PyExpr::coerce_expr(s)?,
        )))
    }

    #[staticmethod]
    fn massless_triangle(s: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::new(FeynmanGraph::massless_triangle(
            PyExpr::coerce_expr(s)?,
        )))
    }

    #[staticmethod]
    fn massless_box(s: &Bound<'_, PyAny>, t: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::four_point(FeynmanGraph::massless_box(), s, t)
    }

    #[staticmethod]
    fn massless_sunrise(s: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::new(FeynmanGraph::massless_sunrise(
            PyExpr::coerce_expr(s)?,
        )))
    }

    #[staticmethod]
    fn massive_sunrise(s: &Bound<'_, PyAny>, mass_sq: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::new(FeynmanGraph::massive_sunrise(
            PyExpr::coerce_expr(mass_sq)?,
            PyExpr::coerce_expr(s)?,
        )))
    }

    #[staticmethod]
    fn massive_kite(s: &Bound<'_, PyAny>, mass_sq: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::new(FeynmanGraph::massive_kite(
            PyExpr::coerce_expr(mass_sq)?,
            PyExpr::coerce_expr(s)?,
        )))
    }

    #[staticmethod]
    fn planar_double_box(s: &Bound<'_, PyAny>, t: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::four_point(FeynmanGraph::planar_double_box(), s, t)
    }

    /// Build with zero-based vertices: edges are (source, target, mass_sq), and
    /// legs are (vertex, incoming_momentum_label, momentum_sq). For multi-leg
    /// cuts, map a tuple of labels on either side to their total momentum squared.
    #[staticmethod]
    #[pyo3(signature = (vertex_count, internal_edges, external_legs, cut_invariants=None))]
    fn from_edges(
        vertex_count: usize,
        internal_edges: Vec<InternalEdgeSpec<'_>>,
        external_legs: Vec<ExternalLegSpec<'_>>,
        cut_invariants: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut graph = FeynmanGraph::new();
        let vertices: Vec<_> = (0..vertex_count).map(|_| graph.add_vertex()).collect();
        let vertex = |index: usize| -> PyResult<VertexId> {
            vertices.get(index).copied().ok_or_else(|| {
                PyValueError::new_err(format!("vertex {index} does not exist in this graph"))
            })
        };
        for (from, to, mass) in internal_edges {
            graph
                .add_internal_edge(InternalEdge::new(
                    vertex(from)?,
                    vertex(to)?,
                    PyExpr::coerce_expr(&mass)?,
                ))
                .map_err(symrs_error)?;
        }
        for (at, label, square) in external_legs {
            graph
                .attach_external_leg(ExternalLeg::new(
                    vertex(at)?,
                    label,
                    PyExpr::coerce_expr(&square)?,
                ))
                .map_err(symrs_error)?;
        }
        let mut graph = Self::new(graph);
        if let Some(invariants) = cut_invariants {
            graph.set_cut_invariants(invariants)?;
        }
        Ok(graph)
    }

    fn _repr_svg_(&self) -> String {
        let mut nodes: Vec<_> = self
            .graph
            .vertices()
            .map(|vertex| format!("v{}", vertex.index()))
            .collect();
        let mut edges =
            Vec::with_capacity(self.graph.internal_edge_count() + self.graph.external_leg_count());
        for (id, edge) in self.graph.internal_edges() {
            let (from, to) = edge.endpoints();
            let label = match edge.particle() {
                Some(particle) => format!("e{}: {particle}", id.index()),
                None => format!("e{}", id.index()),
            };
            let arrow = if edge.is_directed() {
                Arrow::Directed
            } else {
                Arrow::Undirected
            };
            edges.push((from.index(), to.index(), label, arrow));
        }
        for leg in self.graph.external_legs() {
            let port = nodes.len();
            let vertex = leg.vertex().index();
            let (from, to, direction) = if leg.is_outgoing() {
                (vertex, port, "out")
            } else {
                (port, vertex, "in")
            };
            nodes.push(format!("{direction}: {}", leg.momentum_name()));
            edges.push((
                from,
                to,
                leg.particle().unwrap_or_default().into(),
                Arrow::Directed,
            ));
        }
        directed_graph_svg("FeynmanGraph", &nodes, &edges, &[])
    }

    fn loop_number(&self) -> usize {
        self.graph.loop_number()
    }

    fn vertex_count(&self) -> usize {
        self.graph.vertex_count()
    }

    fn internal_edge_count(&self) -> usize {
        self.graph.internal_edge_count()
    }

    fn external_leg_count(&self) -> usize {
        self.graph.external_leg_count()
    }

    fn is_connected(&self) -> bool {
        self.graph.is_connected()
    }

    fn is_one_particle_irreducible(&self) -> bool {
        self.graph.is_one_particle_irreducible()
    }

    fn has_tadpole(&self) -> bool {
        self.graph.has_tadpole()
    }

    /// Exact order of the automorphism group fixing each external leg.
    fn symmetry_factor(&self) -> BigUint {
        self.graph.automorphism_count()
    }

    /// Compare topologies, preserving external labels and internal mass labels.
    fn is_isomorphic(&self, other: &Self) -> bool {
        self.graph.is_isomorphic(&other.graph)
    }

    /// Compute the Symanzik polynomials in the +--- metric.
    fn symanzik(&self) -> PyResult<PySymanzikPolynomials> {
        self.configured_symanzik().map(PySymanzikPolynomials)
    }

    /// Search the Cheng–Wu charts of the graph's Symanzik polynomials.
    ///
    /// The order omits the parameter fixed to one. Multi-leg cuts are formal
    /// symbols if no cut invariants were configured; a configured map must
    /// supply each required cut.
    fn linear_reducibility(
        &self,
        py: Python<'_>,
    ) -> PyResult<super::hyperlog::PyLinearReducibilityReport> {
        let options = LinearReducibilityOptions::default();
        let report = py.detach(|| {
            if self.cut_invariants.is_empty() {
                rust_analyze_graph_linear_reducibility(&self.graph, &options).map_err(symrs_error)
            } else {
                analyze_projective_linear_reducibility(&self.configured_symanzik()?, &options)
                    .map_err(symrs_error)
            }
        })?;
        Ok(linear_reducibility_report(report))
    }

    /// Integrate this scalar graph with unit propagator powers.
    ///
    /// Uses the measure `d^Dk / pi^(D/2)` per loop, with a positive even `dimension`.
    /// Returns the projective residue if the overall Schwinger scale is logarithmically
    /// divergent. Multi-leg cuts follow `linear_reducibility` conventions.
    /// The optional proof budgets bound Schwinger parameters before gauge fixing
    /// (default 16) and subset ranks or monomial tuples (default 500,000).
    #[pyo3(signature = (dimension = 4, check_divergences = true, *, max_convergence_parameters = None, max_convergence_states = None))]
    fn integrate_period(
        &self,
        py: Python<'_>,
        dimension: u32,
        check_divergences: bool,
        max_convergence_parameters: Option<usize>,
        max_convergence_states: Option<usize>,
    ) -> PyResult<PyExpr> {
        let mut limits = HyperlogLimits::default();
        if let Some(count) = max_convergence_parameters {
            limits = limits.with_max_convergence_parameters(count);
        }
        if let Some(count) = max_convergence_states {
            limits = limits.with_max_convergence_states(count);
        }
        let options = GraphPeriodOptions {
            dimension,
            integration: IntegrationSettings {
                check_divergences,
                ..IntegrationSettings::default()
            },
            limits,
            ..GraphPeriodOptions::default()
        };
        py.detach(|| {
            if self.cut_invariants.is_empty() {
                integrate_graph_period_with(&self.graph, &options).map_err(symrs_error)
            } else {
                integrate_projective_graph_period_with(
                    &self.graph,
                    &self.configured_symanzik()?,
                    &options,
                )
                .map_err(symrs_error)
            }
        })
        .map(PyExpr::from_expr)
    }

    /// In internal-edge order, return (loop_coefficients, external_coefficients,
    /// mass_sq) for each denominator q^2 - mass_sq. The external basis uses the
    /// incoming legs in insertion order, omitting the last by conservation.
    fn route_propagators(&self) -> PyResult<Vec<RoutedPropagator>> {
        let routing = self.graph.route_momenta().map_err(symrs_error)?;
        Ok(routing
            .edges()
            .map(|edge| {
                (
                    edge.loop_coefficients().to_vec(),
                    edge.external_coefficients().to_vec(),
                    PyExpr::from_expr(edge.mass_squared().clone()),
                )
            })
            .collect())
    }

    /// Gram matrix of all but the last incoming momentum in attachment order.
    /// For four legs pass `[s, t]`; for fewer legs omit the argument.
    #[pyo3(signature = (mandelstam = None))]
    fn external_gram(&self, mandelstam: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Vec<PyExpr>>> {
        let mandelstam = match mandelstam {
            Some(value) => {
                let mut entries = Vec::new();
                for entry in value.try_iter()? {
                    entries.push(PyExpr::coerce_expr(&entry?)?);
                }
                let pair: [Expr; 2] = entries.try_into().map_err(|_| {
                    PyValueError::new_err("mandelstam must contain exactly two values (s, t)")
                })?;
                Some(pair)
            }
            None => None,
        };
        let gram = self.graph.external_gram(mandelstam).map_err(symrs_error)?;
        Ok(gram
            .into_iter()
            .map(|row| row.into_iter().map(PyExpr::from_expr).collect())
            .collect())
    }

    /// Build the IBP family of this graph; returns None when it is scaleless.
    #[pyo3(signature = (gram, completion = None, dimension = "d"))]
    fn to_ibp_family(
        &self,
        gram: &Bound<'_, PyAny>,
        completion: Option<&Bound<'_, PyAny>>,
        dimension: &str,
    ) -> PyResult<Option<super::ibp::PyIntegralFamily>> {
        let gram_data = gram_matrix(gram)?;
        let completion = super::ibp::propagators(completion)?;
        let dimension = Symbol::new(dimension);
        let family = gram
            .py()
            .detach(|| self.routed_ibp_family(gram_data, completion, dimension))
            .map_err(symrs_error)?;
        Ok(family.map(|inner| super::ibp::PyIntegralFamily { inner }))
    }

    /// Reduce one graph integral to master integrals.
    #[expect(
        clippy::too_many_arguments,
        reason = "Python signature mirrors the graph IBP arguments"
    )]
    #[pyo3(signature = (gram, powers, completion = None, dimension = "d", r_max = 3, s_max = 1))]
    fn reduce_graph_integral(
        &self,
        py: Python<'_>,
        gram: &Bound<'_, PyAny>,
        powers: &Bound<'_, PyAny>,
        completion: Option<&Bound<'_, PyAny>>,
        dimension: &str,
        r_max: u32,
        s_max: u32,
    ) -> PyResult<Py<PyAny>> {
        let result = self
            .graph
            .reduce_graph_integral(
                gram_matrix(gram)?,
                super::ibp::propagators(completion)?,
                Symbol::new(dimension),
                &super::ibp::integral_id(powers)?,
                SeedBounds::new(r_max, s_max),
            )
            .map_err(symrs_error)?;
        super::ibp::reduction_output(py, &result)
    }
}

/// Search the graph's Cheng–Wu charts; see `FeynmanGraph.linear_reducibility`.
#[pyfunction]
pub(super) fn analyze_graph_linear_reducibility(
    py: Python<'_>,
    graph: &PyFeynmanGraph,
) -> PyResult<super::hyperlog::PyLinearReducibilityReport> {
    graph.linear_reducibility(py)
}

/// Integrate a scalar Feynman graph; see `FeynmanGraph.integrate_period`.
#[pyfunction]
#[pyo3(signature = (graph, dimension = 4, check_divergences = true, *, max_convergence_parameters = None, max_convergence_states = None))]
pub(super) fn integrate_graph_period(
    py: Python<'_>,
    graph: &PyFeynmanGraph,
    dimension: u32,
    check_divergences: bool,
    max_convergence_parameters: Option<usize>,
    max_convergence_states: Option<usize>,
) -> PyResult<PyExpr> {
    graph.integrate_period(
        py,
        dimension,
        check_divergences,
        max_convergence_parameters,
        max_convergence_states,
    )
}

impl PyFeynmanGraph {
    fn new(graph: FeynmanGraph) -> Self {
        Self {
            graph,
            cut_invariants: BTreeMap::new(),
        }
    }

    pub(crate) fn from_inner(graph: FeynmanGraph) -> Self {
        Self::new(graph)
    }

    pub(super) fn as_inner(&self) -> &FeynmanGraph {
        &self.graph
    }

    pub(super) fn routed_ibp_family(
        &self,
        gram: Vec<Vec<Expr>>,
        completion: Vec<Propagator>,
        dimension: Symbol,
    ) -> Result<Option<IntegralFamily>, GraphIbpError> {
        self.graph.to_ibp_family(gram, completion, dimension)
    }

    fn configured_symanzik(&self) -> PyResult<SymanzikPolynomials> {
        let missing = RefCell::new(None);
        let polynomials = self.graph.symanzik(|side| {
            let labels: Vec<_> = side
                .iter()
                .map(|leg| leg.momentum_name().to_owned())
                .collect();
            match self.cut_invariants.get(&labels) {
                Some(value) => value.clone(),
                None => {
                    missing.borrow_mut().get_or_insert(labels);
                    Expr::integer(0)
                }
            }
        });
        if let Some(labels) = missing.into_inner() {
            return Err(PyValueError::new_err(format!(
                "missing cut invariant for {}",
                labels.join(", ")
            )));
        }
        polynomials.map_err(symrs_error)
    }

    fn four_point(
        graph: FeynmanGraph,
        s: &Bound<'_, PyAny>,
        t: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let s = PyExpr::coerce_expr(s)?;
        let t = PyExpr::coerce_expr(t)?;
        let u = Expr::mul([Expr::integer(-1), Expr::add([s.clone(), t.clone()])]);
        Ok(Self {
            graph,
            cut_invariants: [s, t, u]
                .into_iter()
                .zip(["p2", "p3", "p4"])
                .map(|(value, other)| (vec!["p1".to_owned(), other.to_owned()], value))
                .collect(),
        })
    }

    fn set_cut_invariants(&mut self, invariants: &Bound<'_, PyDict>) -> PyResult<()> {
        let all: BTreeSet<_> = self
            .graph
            .external_legs()
            .map(|leg| leg.momentum_name().to_owned())
            .collect();
        for (side, value) in invariants {
            let labels: Vec<String> = side.extract()?;
            let side: BTreeSet<_> = labels.iter().cloned().collect();
            if labels.len() != side.len()
                || !side.is_subset(&all)
                || side.len() < 2
                || all.len() - side.len() < 2
            {
                return Err(PyValueError::new_err(
                    "a cut must give distinct, known external labels with at least two on each side",
                ));
            }
            let complement: BTreeSet<_> = all.difference(&side).cloned().collect();
            let canonical = if (side.len(), side.first()) < (complement.len(), complement.first()) {
                side
            } else {
                complement
            };
            let value = PyExpr::coerce_expr(&value)?;
            let entry = self.cut_invariants.entry(canonical.into_iter().collect());
            use std::collections::btree_map::Entry;
            match entry {
                Entry::Vacant(slot) => {
                    slot.insert(value);
                }
                Entry::Occupied(slot) if slot.get() == &value => {}
                Entry::Occupied(_) => {
                    return Err(PyValueError::new_err(
                        "conflicting invariants for the same cut",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Exact graph polynomials and the ordered Schwinger parameters.
#[pyclass(frozen, name = "SymanzikPolynomials", module = "symrs.hep")]
pub struct PySymanzikPolynomials(SymanzikPolynomials);

#[pymethods]
impl PySymanzikPolynomials {
    #[getter]
    fn u(&self) -> PyExpr {
        PyExpr::from_expr(self.0.u().to_expr())
    }

    #[getter]
    fn f(&self) -> PyExpr {
        PyExpr::from_expr(self.0.f().to_expr())
    }

    #[getter]
    fn parameters(&self) -> Vec<PyExpr> {
        self.0
            .parameters()
            .map(|name| PyExpr::from_expr(Expr::symbol(name.name())))
            .collect()
    }

    /// Test for a nonzero Lee–Pomeransky homogeneity weight.
    fn is_scaleless(&self) -> bool {
        self.0.is_scaleless()
    }
}

impl PySymanzikPolynomials {
    pub(super) fn as_inner(&self) -> &SymanzikPolynomials {
        &self.0
    }
}
