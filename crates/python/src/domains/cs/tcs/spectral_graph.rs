//! Exact graph matrices, electrical certificates, zeta functions, and Ramanujan tests.

use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeSet;
use symrs::{PolynomialConversionError, Symbol, UniPolynomial};
use symrs_tcs::spectral_graph as native;

use crate::algebra::poly::PyPolynomial;
use crate::coerce::{fraction, items, rational};
use crate::core::latex::{inline_math, latex};
use crate::display::html;
use crate::display::svg::{self, Arrow};

use super::{PyTcsLimits, limits_or_default, tcs_error};

/// Caps densification of a certificate polynomial: no default-budget computation
/// can produce a witness of this degree.
const MAX_CERTIFICATE_DEGREE: usize = 1 << 16;

const MAX_SVG_VERTICES: usize = 64;
const MAX_SVG_EDGES: usize = 256;
const GRAPH_EDGE_PREVIEW: usize = 12;
const CERTIFICATE_PREVIEW_ROWS: usize = 12;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<WeightedGraph>()?;
    module.add_class::<ResistanceCertificate>()?;
    module.add_class::<RamanujanCertificate>()
}

/// An undirected multigraph with exact rational edge weights.
///
/// The order retains isolated vertices and the edge list retains input order,
/// including parallel edges, loops, zero weights, and signed weights.
#[pyclass(frozen, module = "symrs.tcs.spectral_graph")]
struct WeightedGraph(native::WeightedGraph);

#[pymethods]
impl WeightedGraph {
    /// Construct from a vertex count and (source, target, weight) triples.
    #[new]
    #[pyo3(signature = (order, edges))]
    fn new(py: Python<'_>, order: usize, edges: &Bound<'_, PyAny>) -> PyResult<Self> {
        let edges = graph_edges(edges)?;
        py.detach(|| native::WeightedGraph::new(order, edges))
            .map(Self)
            .map_err(tcs_error)
    }

    /// Construct from edge triples, inferring the vertex count from the largest endpoint.
    ///
    /// An empty edge list yields the empty graph. Supply `order` explicitly to
    /// retain isolated vertices beyond the largest endpoint.
    #[staticmethod]
    #[pyo3(signature = (edges, *, order = None))]
    fn from_edges(
        py: Python<'_>,
        edges: &Bound<'_, PyAny>,
        order: Option<usize>,
    ) -> PyResult<Self> {
        let edges = graph_edges(edges)?;
        let order = match order {
            Some(order) => order,
            None => inferred_order(&edges)?,
        };
        py.detach(|| native::WeightedGraph::new(order, edges))
            .map(Self)
            .map_err(tcs_error)
    }

    /// Number of vertices, including isolates.
    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }

    /// The input edge triples in order, with normalized exact weights.
    #[getter]
    fn edges(&self, py: Python<'_>) -> PyResult<Vec<(usize, usize, Py<PyAny>)>> {
        self.0
            .edges()
            .iter()
            .map(|(source, target, weight)| Ok((*source, *target, fraction(py, weight)?)))
            .collect()
    }

    /// Weighted adjacency matrix; a loop of weight `w` contributes `2w` on the diagonal.
    #[pyo3(signature = (*, limits=None))]
    fn adjacency(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        let limits = limits_or_default(limits);
        let matrix = py.detach(|| self.0.adjacency(limits)).map_err(tcs_error)?;
        fraction_rows(py, &matrix)
    }

    /// Weighted degrees (adjacency row sums), counting each loop twice.
    #[pyo3(signature = (*, limits=None))]
    fn degrees(&self, py: Python<'_>, limits: Option<&PyTcsLimits>) -> PyResult<Vec<Py<PyAny>>> {
        let limits = limits_or_default(limits);
        let degrees = py.detach(|| self.0.degrees(limits)).map_err(tcs_error)?;
        fractions(py, &degrees)
    }

    /// Diagonal matrix of the weighted degrees, counting each loop twice.
    #[pyo3(signature = (*, limits=None))]
    fn degree_matrix(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        let limits = limits_or_default(limits);
        let matrix = py
            .detach(|| self.0.degree_matrix(limits))
            .map_err(tcs_error)?;
        fraction_rows(py, &matrix)
    }

    /// Combinatorial Laplacian `D - A`; loop contributions cancel.
    #[pyo3(signature = (*, limits=None))]
    fn laplacian(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        let limits = limits_or_default(limits);
        let matrix = py.detach(|| self.0.laplacian(limits)).map_err(tcs_error)?;
        fraction_rows(py, &matrix)
    }

    /// Sum over spanning trees of the product of their edge weights.
    ///
    /// The empty graph has zero spanning trees. The one-vertex graph has one,
    /// given by the empty product; loops never enter a spanning tree.
    #[pyo3(signature = (*, limits=None))]
    fn spanning_tree_weight(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Py<PyAny>> {
        let limits = limits_or_default(limits);
        let weight = py
            .detach(|| self.0.spanning_tree_weight(limits))
            .map_err(tcs_error)?;
        fraction(py, &weight)
    }

    /// Effective resistance for nonnegative edge conductances.
    ///
    /// Zero-weight edges and loops carry no current. The two-terminal resistance
    /// at one vertex is zero.
    #[pyo3(signature = (source, sink, *, limits=None))]
    fn effective_resistance(
        &self,
        py: Python<'_>,
        source: usize,
        sink: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Py<PyAny>> {
        let limits = limits_or_default(limits);
        let resistance = py
            .detach(|| self.0.effective_resistance(source, sink, limits))
            .map_err(tcs_error)?;
        fraction(py, &resistance)
    }

    /// Expected round-trip time in the walk with transition matrix `D^-1 A`.
    ///
    /// The hitting time from a vertex to itself is zero, including at isolated vertices.
    #[pyo3(signature = (source, sink, *, limits=None))]
    fn commute_time(
        &self,
        py: Python<'_>,
        source: usize,
        sink: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Py<PyAny>> {
        let limits = limits_or_default(limits);
        let time = py
            .detach(|| self.0.commute_time(source, sink, limits))
            .map_err(tcs_error)?;
        fraction(py, &time)
    }

    /// Return the exact resistance and a potential vector grounded at `sink`.
    ///
    /// Potentials are zero on components that do not contain `source`.
    #[pyo3(signature = (source, sink, *, limits=None))]
    fn resistance_certificate(
        &self,
        py: Python<'_>,
        source: usize,
        sink: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<ResistanceCertificate> {
        let limits = limits_or_default(limits);
        py.detach(|| self.0.resistance_certificate(source, sink, limits))
            .map(ResistanceCertificate)
            .map_err(tcs_error)
    }

    /// Check the voltage drop and Kirchhoff equations without solving a system.
    ///
    /// Constant potential shifts on any component are immaterial. Invalid
    /// certificate data is rejected with `False`.
    #[pyo3(signature = (source, sink, certificate, *, limits=None))]
    fn verify_resistance_certificate(
        &self,
        py: Python<'_>,
        source: usize,
        sink: usize,
        certificate: &ResistanceCertificate,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let limits = limits_or_default(limits);
        py.detach(|| {
            self.0
                .verify_resistance_certificate(source, sink, &certificate.0, limits)
        })
        .map_err(tcs_error)
    }

    /// Nonbacktracking matrix on two arcs per edge.
    ///
    /// Arc `2e` follows edge `e` as supplied and arc `2e + 1` is its reverse.
    /// For loops these are distinct arcs; for parallel edges only the reverse
    /// arc of the same edge is forbidden.
    #[pyo3(signature = (*, limits=None))]
    fn hashimoto_matrix(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Vec<Vec<u32>>> {
        let limits = limits_or_default(limits);
        let matrix = py
            .detach(|| self.0.hashimoto_matrix(limits))
            .map_err(tcs_error)?;
        Ok(matrix
            .into_iter()
            .map(|row| row.into_iter().map(u32::from).collect())
            .collect())
    }

    /// Reciprocal Ihara zeta polynomial `det(I - uB)` for a unit-weight graph.
    ///
    /// Uses the Ihara-Bass identity on the vertex matrix; when `m < n`, the
    /// factor `(1 - u^2)^(n - m)` is divided out exactly.
    #[pyo3(signature = (*, limits=None))]
    fn ihara_zeta_inverse(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<PyPolynomial> {
        let limits = limits_or_default(limits);
        let polynomial = py
            .detach(|| self.0.ihara_zeta_inverse(limits))
            .map_err(tcs_error)?;
        univariate_polynomial(&polynomial, "u")
    }

    /// Test the Ramanujan bound for a connected, unit-weight, regular graph.
    ///
    /// The eigenvalue `d` is trivial, as is `-d` when the graph is bipartite.
    /// Equality at the bound is allowed.
    #[pyo3(signature = (*, limits=None))]
    fn is_ramanujan(&self, py: Python<'_>, limits: Option<&PyTcsLimits>) -> PyResult<bool> {
        let limits = limits_or_default(limits);
        py.detach(|| self.0.is_ramanujan(limits)).map_err(tcs_error)
    }

    /// Compute the exact nontrivial characteristic polynomial and the decision.
    #[pyo3(signature = (*, limits=None))]
    fn ramanujan_certificate(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<RamanujanCertificate> {
        let limits = limits_or_default(limits);
        py.detach(|| self.0.ramanujan_certificate(limits))
            .map(RamanujanCertificate)
            .map_err(tcs_error)
    }

    /// Verify a Ramanujan certificate by exact determinant evaluations.
    ///
    /// The polynomial and decision are checked without rerunning the
    /// characteristic-polynomial recurrence. Invalid data is rejected with `False`.
    #[pyo3(signature = (certificate, *, limits=None))]
    fn verify_ramanujan_certificate(
        &self,
        py: Python<'_>,
        certificate: &RamanujanCertificate,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let limits = limits_or_default(limits);
        py.detach(|| self.0.verify_ramanujan_certificate(&certificate.0, limits))
            .map_err(tcs_error)
    }

    /// Tutte polynomial in the ordered ambient ring `Q[x, y]`.
    ///
    /// Uses memoized deletion-contraction, with an `x` factor for a bridge, a `y`
    /// factor for a loop, and a product over connected components.
    #[pyo3(signature = (*, limits=None))]
    fn tutte_polynomial(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<PyPolynomial> {
        let limits = limits_or_default(limits);
        let polynomial = py
            .detach(|| native::tutte_polynomial(&self.0, limits))
            .map_err(tcs_error)?;
        PyPolynomial::from_polynomial(polynomial, vec![Symbol::new("x"), Symbol::new("y")])
    }

    /// Polynomial counting proper vertex colorings with `q` colors.
    #[pyo3(signature = (*, limits=None))]
    fn chromatic_polynomial(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<PyPolynomial> {
        let limits = limits_or_default(limits);
        let polynomial = py
            .detach(|| native::chromatic_polynomial(&self.0, limits))
            .map_err(tcs_error)?;
        univariate_polynomial(&polynomial, "q")
    }

    /// Polynomial counting nowhere-zero flows over an abelian group of order `q`.
    #[pyo3(signature = (*, limits=None))]
    fn flow_polynomial(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<PyPolynomial> {
        let limits = limits_or_default(limits);
        let polynomial = py
            .detach(|| native::flow_polynomial(&self.0, limits))
            .map_err(tcs_error)?;
        univariate_polynomial(&polynomial, "q")
    }

    /// All-terminal reliability polynomial in the retention probability `p`.
    #[pyo3(signature = (*, limits=None))]
    fn all_terminal_reliability_polynomial(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<PyPolynomial> {
        let limits = limits_or_default(limits);
        let polynomial = py
            .detach(|| native::all_terminal_reliability_polynomial(&self.0, limits))
            .map_err(tcs_error)?;
        univariate_polynomial(&polynomial, "p")
    }

    /// Matching polynomial `sum_k (-1)^k m_k x^(|V| - 2k)` in `x`.
    #[pyo3(signature = (*, limits=None))]
    fn matching_polynomial(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<PyPolynomial> {
        let limits = limits_or_default(limits);
        let polynomial = py
            .detach(|| native::matching_polynomial(&self.0, limits))
            .map_err(tcs_error)?;
        univariate_polynomial(&polynomial, "x")
    }
    /// Render the exact weighted multigraph when it fits the inline SVG limit.
    ///
    /// Vertex labels are integer indices and edge labels are exact rational
    /// weights. Above the limit this returns `None` and `_repr_html_` supplies a
    /// summary, so a formatted graph is never presented as the complete graph.
    fn _repr_svg_(&self) -> Option<String> {
        let order = self.0.order();
        let edges = self.0.edges();
        if order > MAX_SVG_VERTICES || edges.len() > MAX_SVG_EDGES {
            return None;
        }
        let nodes = (0..order)
            .map(|vertex| vertex.to_string())
            .collect::<Vec<_>>();
        let edges = edges
            .iter()
            .map(|(source, target, weight)| {
                (*source, *target, weight.to_string(), Arrow::Undirected)
            })
            .collect::<Vec<_>>();
        Some(svg::directed_graph_svg(
            "WeightedGraph",
            &nodes,
            &edges,
            &[],
        ))
    }

    /// Summarize an oversized graph without drawing a partial or induced graph.
    ///
    /// Returns `None` while `_repr_svg_` can render the complete graph, so HTML
    /// output cannot take MIME precedence over the SVG rendering.
    fn _repr_html_(&self) -> Option<String> {
        let order = self.0.order();
        let edges = self.0.edges();
        if order <= MAX_SVG_VERTICES && edges.len() <= MAX_SVG_EDGES {
            return None;
        }
        Some(graph_summary_html(order, edges))
    }
}

/// A claimed effective resistance and a potential at every vertex.
#[pyclass(frozen, module = "symrs.tcs.spectral_graph")]
struct ResistanceCertificate(native::ResistanceCertificate);

#[pymethods]
impl ResistanceCertificate {
    /// Construct a claimed resistance and vertex potentials.
    #[new]
    #[pyo3(signature = (resistance, potentials))]
    fn new(resistance: &Bound<'_, PyAny>, potentials: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::ResistanceCertificate {
            resistance: rational(resistance)?,
            potentials: rational_values(potentials)?,
        }))
    }

    /// Claimed effective resistance between the terminals.
    #[getter]
    fn resistance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.resistance)
    }

    /// Potentials in vertex order, for unit current injected at the source.
    #[getter]
    fn potentials(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.potentials)
    }
    /// Render the claimed resistance and a bounded potential preview.
    fn _repr_html_(&self) -> String {
        let potentials = &self.0.potentials;
        let mut out = html::card(
            "ResistanceCertificate",
            "Claimed effective resistance and vertex potentials",
            &[
                ("Resistance", self.0.resistance.to_string()),
                ("Potentials", potentials.len().to_string()),
            ],
        );
        let shown = potentials.len().min(CERTIFICATE_PREVIEW_ROWS);
        let rows = potentials
            .iter()
            .take(shown)
            .enumerate()
            .map(|(vertex, value)| vec![vertex.to_string(), value.to_string()])
            .collect::<Vec<_>>();
        let summary = if shown == potentials.len() {
            format!("Potentials ({shown} vertices)")
        } else {
            format!(
                "Potentials (first {shown} of {} vertices)",
                potentials.len()
            )
        };
        out.push_str(&html::details(
            &summary,
            &html::table(&["Vertex", "Potential"], &rows),
        ));
        out
    }
}

/// An exact characteristic-polynomial witness for the Ramanujan decision.
#[pyclass(frozen, module = "symrs.tcs.spectral_graph")]
struct RamanujanCertificate(native::RamanujanCertificate);

#[pymethods]
impl RamanujanCertificate {
    /// Construct from a univariate polynomial, expression, or expression source.
    ///
    /// The polynomial is the monic characteristic polynomial of `A^2 - 4(d - 1)I`
    /// with the factors from the trivial adjacency eigenvalues removed.
    #[new]
    #[pyo3(signature = (nontrivial_characteristic, is_ramanujan))]
    fn new(nontrivial_characteristic: &Bound<'_, PyAny>, is_ramanujan: bool) -> PyResult<Self> {
        Ok(Self(native::RamanujanCertificate {
            nontrivial_characteristic: certificate_polynomial(nontrivial_characteristic)?,
            is_ramanujan,
        }))
    }

    /// Construct from dense coefficients in increasing degree order.
    #[staticmethod]
    #[pyo3(signature = (coefficients, is_ramanujan))]
    fn from_coefficients(coefficients: &Bound<'_, PyAny>, is_ramanujan: bool) -> PyResult<Self> {
        Ok(Self(native::RamanujanCertificate {
            nontrivial_characteristic: UniPolynomial::from_coefficients(rational_values(
                coefficients,
            )?),
            is_ramanujan,
        }))
    }

    /// Monic nontrivial characteristic polynomial in `x`.
    #[getter]
    fn nontrivial_characteristic(&self) -> PyResult<PyPolynomial> {
        univariate_polynomial(&self.0.nontrivial_characteristic, "x")
    }

    /// Nontrivial characteristic coefficients in increasing degree order.
    #[getter]
    fn nontrivial_coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.nontrivial_characteristic.coefficients())
    }

    /// Claimed Ramanujan decision.
    #[getter]
    fn is_ramanujan(&self) -> bool {
        self.0.is_ramanujan
    }
    /// Render the decision and a bounded characteristic-polynomial preview.
    fn _repr_html_(&self) -> String {
        let coefficients = self.0.nontrivial_characteristic.coefficients();
        let bounded = coefficients.len() <= CERTIFICATE_PREVIEW_ROWS;
        let degree = self.0.nontrivial_characteristic.degree();
        let mut rows = vec![
            (
                "Claimed Ramanujan decision",
                self.0.is_ramanujan.to_string(),
            ),
            (
                "Degree",
                degree.map_or_else(
                    || "undefined (zero polynomial)".to_owned(),
                    |degree| degree.to_string(),
                ),
            ),
            ("Coefficient count", coefficients.len().to_string()),
        ];
        if bounded {
            let polynomial = self
                .0
                .nontrivial_characteristic
                .to_polynomial(&Symbol::new("x"));
            rows.push(("Polynomial", inline_math(&latex(&polynomial.to_expr()))));
        } else {
            rows.push((
                "Polynomial",
                format!("omitted above {CERTIFICATE_PREVIEW_ROWS} coefficients"),
            ));
        }
        let mut out = html::card(
            "RamanujanCertificate",
            "Claimed nontrivial characteristic polynomial witness",
            &rows,
        );
        let shown = coefficients.len().min(CERTIFICATE_PREVIEW_ROWS);
        let rows = coefficients
            .iter()
            .take(shown)
            .enumerate()
            .map(|(degree, coefficient)| vec![degree.to_string(), coefficient.to_string()])
            .collect::<Vec<_>>();
        let summary = if shown == coefficients.len() {
            format!("Coefficients in increasing degree order ({shown})")
        } else {
            format!(
                "First {shown} coefficients of {} in increasing degree order",
                coefficients.len()
            )
        };
        out.push_str(&html::details(
            &summary,
            &html::table(&["Degree", "Coefficient"], &rows),
        ));
        out
    }
}

fn graph_edges(value: &Bound<'_, PyAny>) -> PyResult<Vec<(usize, usize, BigRational)>> {
    items(value)?
        .map(|edge| {
            let (source, target, weight): (usize, usize, Bound<'_, PyAny>) = edge?.extract()?;
            Ok((source, target, rational(&weight)?))
        })
        .collect()
}

fn inferred_order(edges: &[(usize, usize, BigRational)]) -> PyResult<usize> {
    edges
        .iter()
        .map(|(source, target, _)| (*source).max(*target))
        .max()
        .map_or(Ok(0), |endpoint| {
            endpoint.checked_add(1).ok_or_else(|| {
                PyValueError::new_err("edge endpoint is too large to infer a vertex count")
            })
        })
}

fn rational_values(values: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    items(values)?.map(|value| rational(&value?)).collect()
}

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|value| fraction(py, value)).collect()
}

fn fraction_rows(py: Python<'_>, rows: &[Vec<BigRational>]) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    rows.iter().map(|row| fractions(py, row)).collect()
}

fn univariate_polynomial(value: &UniPolynomial, variable: &str) -> PyResult<PyPolynomial> {
    let variable = Symbol::new(variable);
    PyPolynomial::from_polynomial(value.to_polynomial(&variable), vec![variable])
}

fn certificate_polynomial(value: &Bound<'_, PyAny>) -> PyResult<UniPolynomial> {
    let polynomial = match value.cast::<PyPolynomial>() {
        Ok(polynomial) => polynomial.borrow().inner.clone(),
        Err(_) => crate::coerce::polynomial(value)?,
    };
    UniPolynomial::from_polynomial(&polynomial, &Symbol::new("x"), MAX_CERTIFICATE_DEGREE)
        .map_err(certificate_conversion_error)
}

fn certificate_conversion_error(error: PolynomialConversionError) -> PyErr {
    match error {
        PolynomialConversionError::VariableMismatch(variable) => PyValueError::new_err(format!(
            "Ramanujan characteristic polynomial must be univariate in x, found {}",
            variable.0
        )),
        PolynomialConversionError::DegreeLimit { degree, maximum } => {
            PyValueError::new_err(format!(
                "Ramanujan characteristic polynomial degree {degree} exceeds the limit {maximum}"
            ))
        }
    }
}
fn graph_summary_html(order: usize, edges: &[(usize, usize, BigRational)]) -> String {
    let used_vertices = edges
        .iter()
        .flat_map(|(source, target, _)| [*source, *target])
        .collect::<BTreeSet<_>>();
    let loops = edges
        .iter()
        .filter(|(source, target, _)| source == target)
        .count();
    let isolates = order.saturating_sub(used_vertices.len());
    let rows = vec![
        ("Vertices", order.to_string()),
        ("Edges", edges.len().to_string()),
        ("Loops", loops.to_string()),
        ("Vertices with edges", used_vertices.len().to_string()),
        ("Isolates", isolates.to_string()),
        (
            "Inline SVG limit",
            format!("{MAX_SVG_VERTICES} vertices / {MAX_SVG_EDGES} edges"),
        ),
        (
            "Edge convention",
            "undirected; exact input weights".to_owned(),
        ),
    ];
    let mut out = html::card(
        "WeightedGraph",
        "Exact weighted multigraph display summary",
        &rows,
    );
    let shown = edges.len().min(GRAPH_EDGE_PREVIEW);
    let table_rows = edges
        .iter()
        .take(shown)
        .map(|(source, target, weight)| {
            vec![source.to_string(), target.to_string(), weight.to_string()]
        })
        .collect::<Vec<_>>();
    let summary = if shown == edges.len() {
        format!("Edge list ({} edges)", edges.len())
    } else {
        format!(
            "Edge list (first {shown} of {} edges; SVG omitted at the display limit)",
            edges.len()
        )
    };
    out.push_str(&html::details(
        &summary,
        &html::table(&["Source", "Target", "Weight"], &table_rows),
    ));
    out
}
