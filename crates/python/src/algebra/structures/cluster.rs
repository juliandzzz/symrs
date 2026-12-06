//! Exact cluster mutation, principal coefficients, and exchange graphs.

use num_bigint::{BigInt, BigUint};
use pyo3::{
    exceptions::{PyIndexError, PyValueError},
    prelude::*,
};
use symrs::{
    Expr,
    math::combinatorics::cluster::{
        Associahedron, ClusterLimits, ClusterSeed, ExchangeGraph, ExchangeMatrix,
        LaurentPolynomial, MutationEdge,
    },
};

use crate::coerce::Variable;
use crate::core::{
    PyExpr,
    latex::{bmatrix, inline_math, latex},
};
use crate::display::html;
use crate::display::svg::{Arrow, directed_graph_svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyExchangeMatrix>()?;
    module.add_class::<PyClusterSeed>()?;
    module.add_class::<PyClusterLaurentPolynomial>()?;
    module.add_class::<PyExchangeGraph>()?;
    module.add_class::<PyAssociahedron>()?;
    Ok(())
}

/// An integer, skew-symmetrizable exchange matrix.
#[pyclass(frozen, eq, name = "ExchangeMatrix", module = "symrs.algebra")]
#[derive(PartialEq)]
struct PyExchangeMatrix(ExchangeMatrix);

#[pymethods]
impl PyExchangeMatrix {
    #[new]
    fn new(py: Python<'_>, rows: Vec<Vec<i32>>) -> PyResult<Self> {
        py.detach(|| ExchangeMatrix::new(rows))
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn type_a(rank: usize) -> PyResult<Self> {
        ExchangeMatrix::type_a(rank).map(Self).map_err(symrs_error)
    }

    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }

    #[getter]
    fn rows(&self) -> Vec<Vec<i32>> {
        self.0.rows().to_vec()
    }

    fn mutate(&self, py: Python<'_>, direction: usize) -> PyResult<Self> {
        py.detach(|| self.0.mutate(direction))
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&matrix_latex(&self.0))
    }
}

/// A cluster seed expressed in fixed initial indeterminates.
#[pyclass(frozen, eq, name = "ClusterSeed", module = "symrs.algebra")]
#[derive(PartialEq)]
struct PyClusterSeed(ClusterSeed);

#[pymethods]
impl PyClusterSeed {
    /// Construct a seed using the supplied matrix; principal appends frozen coefficients.
    #[new]
    #[pyo3(signature = (exchange_matrix, *, principal=false))]
    fn new(py: Python<'_>, exchange_matrix: &PyExchangeMatrix, principal: bool) -> Self {
        py.detach(|| {
            let exchange = exchange_matrix.0.clone();
            Self(if principal {
                ClusterSeed::principal(exchange)
            } else {
                ClusterSeed::new(exchange)
            })
        })
    }

    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }

    #[getter]
    fn exchange_matrix(&self) -> PyExchangeMatrix {
        PyExchangeMatrix(self.0.exchange_matrix().clone())
    }

    #[getter]
    fn variables(&self, py: Python<'_>) -> Vec<PyClusterLaurentPolynomial> {
        py.detach(|| {
            self.0
                .variables()
                .iter()
                .cloned()
                .map(PyClusterLaurentPolynomial)
                .collect()
        })
    }

    /// The c-vector at a mutable index, or None without principal coefficients or for an absent index.
    fn c_vector(&self, direction: usize) -> Option<Vec<i32>> {
        self.0.c_vector(direction)
    }

    /// The g-vector at a mutable index, or None without principal coefficients or for an absent index.
    fn g_vector(&self, direction: usize) -> Option<Vec<i32>> {
        self.0.g_vector(direction).map(<[i32]>::to_vec)
    }

    /// The F-polynomial in the frozen variables, or None without principal coefficients or for an absent index.
    fn f_polynomial(&self, py: Python<'_>, direction: usize) -> Option<PyClusterLaurentPolynomial> {
        py.detach(|| {
            self.0
                .f_polynomial(direction)
                .map(PyClusterLaurentPolynomial)
        })
    }

    /// Mutate in a zero-based direction without modifying this seed.
    #[pyo3(signature = (direction, *, max_terms=None, max_coefficient_bits=None, max_work=None))]
    fn mutate(
        &self,
        py: Python<'_>,
        direction: usize,
        max_terms: Option<usize>,
        max_coefficient_bits: Option<u64>,
        max_work: Option<usize>,
    ) -> PyResult<Self> {
        let limits = mutation_limits(max_terms, max_coefficient_bits, max_work);
        py.detach(|| self.0.mutate(direction, limits))
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let matrix = matrix_latex(self.0.exchange_matrix());
            let variables = self
                .0
                .variables()
                .iter()
                .map(laurent_latex)
                .collect::<PyResult<Vec<_>>>()?
                .join(", ");
            Ok(inline_math(&format!(
                r"\left({matrix},\left({variables}\right)\right)"
            )))
        })
    }
}

/// A nonzero sparse Laurent polynomial with positive integer coefficients.
#[pyclass(
    frozen,
    eq,
    name = "ClusterLaurentPolynomial",
    module = "symrs.algebra"
)]
#[derive(PartialEq)]
struct PyClusterLaurentPolynomial(LaurentPolynomial);

#[pymethods]
impl PyClusterLaurentPolynomial {
    /// Return (exponent vector, coefficient) pairs in lexicographic exponent order.
    #[getter]
    fn terms(&self, py: Python<'_>) -> Vec<(Vec<i32>, BigUint)> {
        py.detach(|| {
            self.0
                .terms()
                .map(|(powers, coefficient)| (powers.to_vec(), coefficient.clone()))
                .collect()
        })
    }

    /// The supplied symbols must be in exponent order: mutable, then frozen if present.
    fn to_expression(&self, py: Python<'_>, variables: Vec<Variable>) -> PyResult<PyExpr> {
        let arity = laurent_arity(&self.0);
        if variables.len() != arity {
            return Err(PyValueError::new_err(format!(
                "expected {arity} Laurent variables, got {}",
                variables.len()
            )));
        }
        py.detach(|| {
            let variables: Vec<_> = variables
                .into_iter()
                .map(|value| Expr::from(value.0))
                .collect();
            laurent_expression(&self.0, &variables).map(PyExpr::from_expr)
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| laurent_latex(&self.0).map(|body| inline_math(&body)))
    }
}

/// The complete exchange graph, with vertices identified up to relabeling the seed directions.
#[pyclass(frozen, name = "ExchangeGraph", module = "symrs.algebra")]
struct PyExchangeGraph(ExchangeGraph);

#[pymethods]
impl PyExchangeGraph {
    /// Enumerate a mutation class, or raise if a limit is exceeded instead of returning a partial graph.
    #[staticmethod]
    #[pyo3(signature = (seed, *, max_terms=None, max_coefficient_bits=None, max_work=None, max_vertices=None))]
    fn enumerate(
        py: Python<'_>,
        seed: &PyClusterSeed,
        max_terms: Option<usize>,
        max_coefficient_bits: Option<u64>,
        max_work: Option<usize>,
        max_vertices: Option<usize>,
    ) -> PyResult<Self> {
        let limits = graph_limits(
            mutation_limits(max_terms, max_coefficient_bits, max_work),
            max_vertices,
        );
        py.detach(|| ExchangeGraph::enumerate(seed.0.clone(), limits))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.0.seeds().len()
    }

    fn seed(&self, py: Python<'_>, vertex: usize) -> PyResult<PyClusterSeed> {
        py.detach(|| self.0.seeds().nth(vertex).cloned().map(PyClusterSeed))
            .ok_or_else(|| vertex_error(vertex))
    }

    /// The (target vertex, reverse direction) pairs in source mutation direction order.
    fn mutations(&self, vertex: usize) -> PyResult<Vec<(usize, usize)>> {
        edge_pairs(self.0.mutations(vertex), vertex)
    }

    fn _repr_html_(&self) -> String {
        let rank = self
            .0
            .seeds()
            .next()
            .expect("exchange graph has a root")
            .rank();
        html::card(
            "Cluster exchange graph",
            "Seeds modulo permutation of mutable directions",
            &[
                ("Seeds", self.vertex_count().to_string()),
                ("Rank", rank.to_string()),
            ],
        )
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            exchange_svg("Cluster exchange graph", self.vertex_count(), |v| {
                self.0.mutations(v).expect("exchange vertex exists")
            })
        })
    }
}

/// The type A associahedron as a graph of polygon triangulations and flips.
#[pyclass(frozen, name = "Associahedron", module = "symrs.algebra")]
struct PyAssociahedron(Associahedron);

#[pymethods]
impl PyAssociahedron {
    #[staticmethod]
    #[pyo3(signature = (rank, *, max_vertices=None))]
    fn type_a(py: Python<'_>, rank: usize, max_vertices: Option<usize>) -> PyResult<Self> {
        let limits = graph_limits(ClusterLimits::default(), max_vertices);
        py.detach(|| Associahedron::type_a(rank, limits))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn polygon_vertices(&self) -> usize {
        self.0.polygon_vertices()
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.0.triangulations().len()
    }

    /// Internal diagonals sorted lexicographically by their two polygon endpoints.
    fn triangulation(&self, vertex: usize) -> PyResult<Vec<(usize, usize)>> {
        self.0
            .triangulations()
            .nth(vertex)
            .map(|value| value.diagonals().to_vec())
            .ok_or_else(|| vertex_error(vertex))
    }

    /// The (target vertex, reverse direction) pairs in source diagonal order.
    fn flips(&self, vertex: usize) -> PyResult<Vec<(usize, usize)>> {
        edge_pairs(self.0.flips(vertex), vertex)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Type A associahedron",
            "Polygon triangulations and diagonal flips",
            &[
                ("Triangulations", self.vertex_count().to_string()),
                ("Polygon vertices", self.polygon_vertices().to_string()),
            ],
        )
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            exchange_svg("Type A associahedron", self.vertex_count(), |v| {
                self.0.flips(v).expect("triangulation vertex exists")
            })
        })
    }
}

fn mutation_limits(
    max_terms: Option<usize>,
    max_coefficient_bits: Option<u64>,
    max_work: Option<usize>,
) -> ClusterLimits {
    let mut limits = ClusterLimits::default();
    if let Some(maximum) = max_terms {
        limits = limits.with_max_terms(maximum);
    }
    if let Some(maximum) = max_coefficient_bits {
        limits = limits.with_max_coefficient_bits(maximum);
    }
    if let Some(maximum) = max_work {
        limits = limits.with_max_work(maximum);
    }
    limits
}

fn graph_limits(limits: ClusterLimits, max_vertices: Option<usize>) -> ClusterLimits {
    match max_vertices {
        Some(maximum) => limits.with_max_vertices(maximum),
        None => limits,
    }
}

fn vertex_error(vertex: usize) -> PyErr {
    PyIndexError::new_err(format!("no graph vertex at index {vertex}"))
}

fn edge_pairs(edges: Option<&[MutationEdge]>, vertex: usize) -> PyResult<Vec<(usize, usize)>> {
    edges.ok_or_else(|| vertex_error(vertex)).map(|edges| {
        edges
            .iter()
            .map(|edge| (edge.target(), edge.reverse_direction()))
            .collect()
    })
}

fn matrix_latex(matrix: &ExchangeMatrix) -> String {
    bmatrix(
        matrix
            .rows()
            .iter()
            .map(|row| row.iter().map(i32::to_string)),
    )
}

fn laurent_arity(polynomial: &LaurentPolynomial) -> usize {
    polynomial
        .terms()
        .next()
        .expect("cluster Laurent polynomial is nonzero")
        .0
        .len()
}

fn laurent_latex(polynomial: &LaurentPolynomial) -> PyResult<String> {
    let variables: Vec<_> = (0..laurent_arity(polynomial))
        .map(|i| Expr::symbol(format!("z_{i}")))
        .collect();
    Ok(latex(&laurent_expression(polynomial, &variables)?))
}

fn laurent_expression(polynomial: &LaurentPolynomial, variables: &[Expr]) -> PyResult<Expr> {
    let terms = polynomial
        .terms()
        .map(|(exponents, coefficient)| {
            let factors = variables
                .iter()
                .zip(exponents)
                .filter(|(_, power)| **power != 0)
                .map(|(variable, power)| Expr::pow(variable.clone(), *power))
                .collect::<Result<Vec<_>, _>>()
                .map_err(symrs_error)?;
            let coefficient = Expr::integer(BigInt::from(coefficient.clone()));
            Ok(Expr::mul(std::iter::once(coefficient).chain(factors)))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Expr::add(terms))
}

fn exchange_svg<'a>(
    title: &str,
    count: usize,
    neighbors: impl Fn(usize) -> &'a [MutationEdge],
) -> String {
    let nodes: Vec<_> = (0..count).map(|i| i.to_string()).collect();
    let mut edges = Vec::new();
    for source in 0..count {
        for (direction, edge) in neighbors(source).iter().enumerate() {
            let target = edge.target();
            if (source, direction) <= (target, edge.reverse_direction()) {
                edges.push((source, target, String::new(), Arrow::Undirected));
            }
        }
    }
    directed_graph_svg(title, &nodes, &edges, &[])
}
