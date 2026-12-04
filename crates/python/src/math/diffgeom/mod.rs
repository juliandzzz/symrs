//! Exact coordinate geometry, exterior calculus, and general relativity.

mod adm;
mod forms;
mod petrov;
mod symmetry;
mod variation;

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_diffgeom::{
    Chart, Connection, CoordinateTensor, Curvature, GeometryError, MetricTensor, Signature,
};

use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyChart>()?;
    module.add_class::<PyCoordinateTensor>()?;
    module.add_class::<PyMetricTensor>()?;
    module.add_class::<PyConnection>()?;
    module.add_class::<PyCurvature>()?;
    adm::register(module)?;
    forms::register(module)?;
    petrov::register(module)?;
    symmetry::register(module)?;
    variation::register(module)
}

fn chart_latex(chart: &Chart) -> String {
    chart
        .coordinates()
        .iter()
        .map(|symbol| symbol_latex(symbol.name()))
        .collect::<Vec<_>>()
        .join(", ")
}

fn metric_entry(metric: &MetricTensor, row: usize, column: usize) -> Expr {
    metric
        .component(row, column)
        .expect("indices are within the metric dimension")
}

fn differential_term(coefficient: &Expr, differential: &str) -> String {
    if coefficient
        .as_rational()
        .is_some_and(num_traits::One::is_one)
    {
        differential.to_owned()
    } else {
        format!(r"\left({}\right)\,{differential}", latex(coefficient))
    }
}

fn coordinate_tensor_metadata(tensor: &CoordinateTensor) -> Vec<(&'static str, String)> {
    let (upper, lower) = tensor.variance();
    vec![
        (
            "Chart",
            tensor
                .chart()
                .coordinates()
                .iter()
                .map(|symbol| symbol.name())
                .collect::<Vec<_>>()
                .join(", "),
        ),
        ("Variance", format!("{upper} upper, {lower} lower")),
        (
            "Zero",
            if tensor.is_zero() { "Yes" } else { "No" }.to_owned(),
        ),
    ]
}

/// Ordered independent coordinates. This order also defines the chart orientation.
#[pyclass(frozen, eq, name = "Chart", module = "symrs.diffgeom")]
#[derive(PartialEq, Eq)]
struct PyChart(Chart);

#[pymethods]
impl PyChart {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"\left({}\right)", chart_latex(&self.0)))
    }

    #[new]
    fn new(coordinates: &Bound<'_, PyAny>) -> PyResult<Self> {
        Chart::new(exact::symbols(coordinates)?)
            .map(Self)
            .map_err(geometry_error)
    }

    /// The number of independent coordinates.
    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    /// Coordinates as symbol expressions, in chart order.
    #[getter]
    fn coordinates(&self) -> Vec<PyExpr> {
        exact::wrap_exprs(
            self.0
                .coordinates()
                .iter()
                .map(|symbol| Expr::symbol(symbol.name())),
        )
    }
}

/// Dense coordinate components, with upper slots first and the final slot varying fastest.
#[pyclass(frozen, eq, name = "CoordinateTensor", module = "symrs.diffgeom")]
#[derive(PartialEq, Eq)]
struct PyCoordinateTensor(CoordinateTensor);

#[pymethods]
impl PyCoordinateTensor {
    fn _repr_latex_(&self) -> Option<String> {
        let (upper, lower) = self.0.variance();
        let dim = self.0.chart().dimension();
        let entry = |indices: &[usize]| {
            latex(
                self.0
                    .component(indices)
                    .expect("indices are within the tensor shape"),
            )
        };
        let body = match upper + lower {
            0 => entry(&[]),
            1 => bmatrix((0..dim).map(|row| [entry(&[row])])),
            2 => bmatrix((0..dim).map(|row| (0..dim).map(move |column| entry(&[row, column])))),
            _ => return None,
        };
        Some(inline_math(&body))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Coordinate tensor",
            "Components in a coordinate chart",
            &coordinate_tensor_metadata(&self.0),
        )
    }

    #[new]
    fn new(
        py: Python<'_>,
        chart: &PyChart,
        upper: usize,
        lower: usize,
        components: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let components = exact::exprs(components)?;
        py.detach(|| CoordinateTensor::from_components(chart.0.clone(), upper, lower, components))
            .map(Self)
            .map_err(geometry_error)
    }

    /// Construct a contravariant vector from components given in chart order.
    #[staticmethod]
    fn vector(py: Python<'_>, chart: &PyChart, components: &Bound<'_, PyAny>) -> PyResult<Self> {
        let components = exact::exprs(components)?;
        py.detach(|| CoordinateTensor::vector(chart.0.clone(), components))
            .map(Self)
            .map_err(geometry_error)
    }

    #[getter]
    fn chart(&self) -> PyChart {
        PyChart(self.0.chart().clone())
    }

    /// The number of upper and lower indices, as a pair.
    #[getter]
    fn variance(&self) -> (usize, usize) {
        self.0.variance()
    }

    /// Return the exact component at the given zero-based slot indices.
    fn component(&self, indices: Vec<usize>) -> PyResult<PyExpr> {
        self.0
            .component(&indices)
            .cloned()
            .map(PyExpr::from_expr)
            .map_err(geometry_error)
    }

    /// Test whether every component normalizes to exact zero on its domain.
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Compute the Lie derivative along a contravariant vector on the same chart.
    fn lie_derivative(&self, py: Python<'_>, vector: &Self) -> PyResult<Self> {
        py.detach(|| self.0.lie_derivative(&vector.0))
            .map(Self)
            .map_err(geometry_error)
    }
}

/// A symmetric nondegenerate metric on its regular locus, with exact component expressions.
///
/// The optional signature (positive, negative) declares inertia on the chosen
/// connected regular domain; it is checked against any exactly decidable inertia.
#[pyclass(frozen, name = "MetricTensor", module = "symrs.diffgeom")]
struct PyMetricTensor(MetricTensor);

#[pymethods]
impl PyMetricTensor {
    fn _repr_latex_(&self) -> String {
        let dimension = self.0.dimension();
        let matrix = bmatrix((0..dimension).map(|row| {
            (0..dimension).map(move |column| latex(&metric_entry(&self.0, row, column)))
        }));
        let differentials = self
            .0
            .chart()
            .coordinates()
            .iter()
            .map(|symbol| format!(r"\mathrm{{d}}{}", symbol_latex(symbol.name())))
            .collect::<Vec<_>>();
        let mut terms = Vec::new();
        for (row, left) in differentials.iter().enumerate() {
            for (column, right) in differentials.iter().enumerate().skip(row) {
                let mut coefficient = metric_entry(&self.0, row, column);
                if coefficient.is_zero() {
                    continue;
                }
                if row != column {
                    coefficient = Expr::mul([Expr::integer(2), coefficient]);
                }
                let differential = if row == column {
                    format!("{left}^2")
                } else {
                    format!(r"{left}\,{right}")
                };
                terms.push(differential_term(&coefficient, &differential));
            }
        }
        inline_math(&format!(
            r"g = {matrix} \qquad \mathrm{{d}}s^2 = {}",
            terms.join(" + ")
        ))
    }

    fn _repr_html_(&self) -> String {
        let chart = self.0.chart();
        let mut rows = vec![vec![String::new(); chart.dimension() + 1]; chart.dimension()];
        for (row, values) in rows.iter_mut().enumerate() {
            values[0] = chart.coordinates()[row].name().to_owned();
            for (column, value) in values[1..].iter_mut().enumerate() {
                *value = metric_entry(&self.0, row, column).to_string();
            }
        }
        let headers = std::iter::once("Coordinate")
            .chain(chart.coordinates().iter().map(|symbol| symbol.name()))
            .collect::<Vec<_>>();
        let summary = html::card(
            "Metric tensor",
            "Covariant components",
            &[
                ("Dimension", chart.dimension().to_string()),
                ("Determinant", self.0.determinant().to_string()),
            ],
        );
        format!(
            "{summary}{}",
            html::details("Component matrix", &html::table(&headers, &rows))
        )
    }

    #[new]
    #[pyo3(signature = (chart, rows, *, signature=None))]
    fn new(
        py: Python<'_>,
        chart: &PyChart,
        rows: &Bound<'_, PyAny>,
        signature: Option<(usize, usize)>,
    ) -> PyResult<Self> {
        let rows = exact::items(rows)?
            .map(|row| exact::exprs(&row?))
            .collect::<PyResult<_>>()?;
        py.detach(|| match signature {
            Some((positive, negative)) => MetricTensor::with_signature(
                chart.0.clone(),
                rows,
                Signature::new(positive, negative),
            ),
            None => MetricTensor::new(chart.0.clone(), rows),
        })
        .map(Self)
        .map_err(geometry_error)
    }

    /// Flat spacetime of the given dimension and signature (dimension - 1, 1).
    #[staticmethod]
    #[pyo3(signature = (dimension=4))]
    fn minkowski(py: Python<'_>, dimension: usize) -> PyResult<Self> {
        py.detach(|| MetricTensor::minkowski(dimension))
            .map(Self)
            .map_err(geometry_error)
    }

    /// Round two-sphere in (theta, phi), away from the polar axes (unit radius by default).
    #[staticmethod]
    #[pyo3(signature = (radius=None))]
    fn sphere2(py: Python<'_>, radius: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let radius = radius
            .map(exact::expr)
            .transpose()?
            .unwrap_or_else(|| Expr::integer(1));
        py.detach(|| MetricTensor::sphere2(radius))
            .map(Self)
            .map_err(geometry_error)
    }

    /// Schwarzschild spacetime in (t, r, theta, phi) and geometrized units.
    #[staticmethod]
    fn schwarzschild(py: Python<'_>, mass: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mass = exact::expr(mass)?;
        py.detach(|| MetricTensor::schwarzschild(mass))
            .map(Self)
            .map_err(geometry_error)
    }

    /// FLRW spacetime with a formal smooth scale-factor family named by a string or symbol.
    #[staticmethod]
    #[pyo3(signature = (scale_factor, spatial_curvature=0))]
    fn flrw(
        py: Python<'_>,
        scale_factor: &Bound<'_, PyAny>,
        spatial_curvature: i8,
    ) -> PyResult<Self> {
        let scale_factor = PyExpr::coerce_symbol(scale_factor)?;
        py.detach(|| MetricTensor::flrw(&scale_factor, spatial_curvature))
            .map(Self)
            .map_err(geometry_error)
    }

    /// FLRW spacetime with an explicit scale-factor expression in cosmic time t.
    #[staticmethod]
    #[pyo3(signature = (scale_factor, spatial_curvature=0))]
    fn flrw_with_scale_factor(
        py: Python<'_>,
        scale_factor: &Bound<'_, PyAny>,
        spatial_curvature: i8,
    ) -> PyResult<Self> {
        let scale_factor = exact::expr(scale_factor)?;
        py.detach(|| MetricTensor::flrw_with_scale_factor(scale_factor, spatial_curvature))
            .map(Self)
            .map_err(geometry_error)
    }

    /// Kerr spacetime in Boyer-Lindquist coordinates; spin is J/M in geometrized units.
    #[staticmethod]
    fn kerr(py: Python<'_>, mass: &Bound<'_, PyAny>, spin: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (mass, spin) = (exact::expr(mass)?, exact::expr(spin)?);
        py.detach(|| MetricTensor::kerr(mass, spin))
            .map(Self)
            .map_err(geometry_error)
    }

    /// Four-dimensional anti-de Sitter spacetime on a static spherical chart.
    #[staticmethod]
    fn ads(py: Python<'_>, radius: &Bound<'_, PyAny>) -> PyResult<Self> {
        let radius = exact::expr(radius)?;
        py.detach(|| MetricTensor::anti_de_sitter(radius))
            .map(Self)
            .map_err(geometry_error)
    }

    /// Four-dimensional de Sitter spacetime on a static spherical chart.
    #[staticmethod]
    fn ds(py: Python<'_>, radius: &Bound<'_, PyAny>) -> PyResult<Self> {
        let radius = exact::expr(radius)?;
        py.detach(|| MetricTensor::de_sitter(radius))
            .map(Self)
            .map_err(geometry_error)
    }

    #[getter]
    fn chart(&self) -> PyChart {
        PyChart(self.0.chart().clone())
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    /// The exact determinant, carrying regular-locus restrictions.
    #[getter]
    fn determinant(&self) -> PyExpr {
        PyExpr::from_expr(self.0.determinant().clone())
    }

    /// Return a covariant metric component.
    fn component(&self, row: usize, column: usize) -> PyResult<PyExpr> {
        self.0
            .component(row, column)
            .map(PyExpr::from_expr)
            .map_err(geometry_error)
    }

    /// Return an inverse metric component.
    fn inverse_component(&self, row: usize, column: usize) -> PyResult<PyExpr> {
        self.0
            .inverse_component(row, column)
            .map(PyExpr::from_expr)
            .map_err(geometry_error)
    }

    /// Return the (positive, negative) inertia, inferred exactly when not declared.
    fn signature(&self, py: Python<'_>) -> PyResult<(usize, usize)> {
        py.detach(|| self.0.signature())
            .map(signature_pair)
            .map_err(geometry_error)
    }

    /// Compute the inertia at an exact point in chart order, ignoring the declared signature.
    /// Unproved metric domain restrictions remain the caller's responsibility.
    fn signature_at(
        &self,
        py: Python<'_>,
        coordinates: &Bound<'_, PyAny>,
    ) -> PyResult<(usize, usize)> {
        let coordinates = exact::exprs(coordinates)?;
        py.detach(|| self.0.signature_at(&coordinates))
            .map(signature_pair)
            .map_err(geometry_error)
    }

    /// Compute the positive coordinate volume density √|det g|.
    fn volume_density(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.volume_density())
            .map(PyExpr::from_expr)
            .map_err(geometry_error)
    }

    /// Return the metric as a covariant rank-two tensor.
    fn covariant_tensor(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.covariant_tensor())
            .map(PyCoordinateTensor)
            .map_err(geometry_error)
    }

    /// Compute the torsion-free metric-compatible connection.
    fn connection(&self, py: Python<'_>) -> PyResult<PyConnection> {
        py.detach(|| self.0.connection())
            .map(PyConnection)
            .map_err(geometry_error)
    }

    /// Compute curvature. Reuse the result when computing several invariants.
    fn curvature(&self, py: Python<'_>) -> PyResult<PyCurvature> {
        py.detach(|| self.0.curvature())
            .map(PyCurvature)
            .map_err(geometry_error)
    }

    /// Compute the covariant Ricci tensor.
    fn ricci_tensor(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.ricci_tensor())
            .map(PyCoordinateTensor)
            .map_err(geometry_error)
    }

    /// Compute the Ricci scalar.
    fn ricci_scalar(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.ricci_scalar())
            .map(PyExpr::from_expr)
            .map_err(geometry_error)
    }

    /// Compute the covariant Einstein tensor.
    fn einstein_tensor(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.einstein_tensor())
            .map(PyCoordinateTensor)
            .map_err(geometry_error)
    }

    /// Compute the contraction Rᵢⱼₖₗ Rⁱʲᵏˡ.
    fn kretschmann_scalar(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.kretschmann_scalar())
            .map(PyExpr::from_expr)
            .map_err(geometry_error)
    }

    /// Return affine geodesic residuals in chart order, to be set equal to zero.
    /// Coordinate jets are represented as Derivative(order, coordinate, parameter).
    fn geodesic_equations(
        &self,
        py: Python<'_>,
        parameter: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyExpr>> {
        let parameter = PyExpr::coerce_symbol(parameter)?;
        py.detach(|| self.0.geodesic_equations(&parameter))
            .map(exact::wrap_exprs)
            .map_err(geometry_error)
    }

    /// Compute the Lie derivative of the metric, whose vanishing is Killing's equation.
    fn killing_equations(
        &self,
        py: Python<'_>,
        vector: &PyCoordinateTensor,
    ) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.killing_equations(&vector.0))
            .map(PyCoordinateTensor)
            .map_err(geometry_error)
    }

    /// Test exact vanishing of the Killing equations, not unknown identities.
    fn is_killing(&self, py: Python<'_>, vector: &PyCoordinateTensor) -> PyResult<bool> {
        py.detach(|| self.0.is_killing(&vector.0))
            .map_err(geometry_error)
    }
}

/// The torsion-free metric-compatible (Levi-Civita) connection of a coordinate metric.
#[pyclass(frozen, name = "Connection", module = "symrs.diffgeom")]
struct PyConnection(Connection);

#[pymethods]
impl PyConnection {
    fn _repr_html_(&self) -> String {
        html::card(
            "Levi-Civita connection",
            "Torsion-free, metric-compatible",
            &coordinate_tensor_metadata(self.0.christoffel_second()),
        )
    }

    #[new]
    fn new(py: Python<'_>, metric: &PyMetricTensor) -> PyResult<Self> {
        py.detach(|| Connection::new(&metric.0))
            .map(Self)
            .map_err(geometry_error)
    }

    #[getter]
    fn metric(&self) -> PyMetricTensor {
        PyMetricTensor(self.0.metric().clone())
    }

    /// First-kind Christoffel symbols Γ_{ρμν}, not a tensor under chart changes.
    #[getter]
    fn christoffel_first(&self) -> PyCoordinateTensor {
        PyCoordinateTensor(self.0.christoffel_first().clone())
    }

    /// Second-kind Christoffel symbols Γ^ρ_{μν}, not a tensor under chart changes.
    #[getter]
    fn christoffel_second(&self) -> PyCoordinateTensor {
        PyCoordinateTensor(self.0.christoffel_second().clone())
    }

    /// Compute ∇T, placing the derivative index last among the covariant slots.
    fn covariant_derivative(
        &self,
        py: Python<'_>,
        tensor: &PyCoordinateTensor,
    ) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.covariant_derivative(&tensor.0))
            .map(PyCoordinateTensor)
            .map_err(geometry_error)
    }

    /// Return the residuals of the affine geodesic equations, to be set equal to zero.
    /// The velocity and acceleration are in chart order.
    fn geodesic_equations(
        &self,
        py: Python<'_>,
        velocity: &Bound<'_, PyAny>,
        acceleration: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyExpr>> {
        let (velocity, acceleration) = (exact::exprs(velocity)?, exact::exprs(acceleration)?);
        py.detach(|| self.0.geodesic_equations(&velocity, &acceleration))
            .map(exact::wrap_exprs)
            .map_err(geometry_error)
    }

    /// Compute the curvature from these already constructed Christoffel symbols.
    fn curvature(&self, py: Python<'_>) -> PyResult<PyCurvature> {
        py.detach(|| self.0.curvature())
            .map(PyCurvature)
            .map_err(geometry_error)
    }
}

/// Riemann curvature and its contractions. Construct from a metric or reuse a Connection.
#[pyclass(frozen, name = "Curvature", module = "symrs.diffgeom")]
struct PyCurvature(Curvature);

#[pymethods]
impl PyCurvature {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!("R = {}", latex(self.0.ricci_scalar())))
    }

    fn _repr_html_(&self) -> String {
        let mut rows = coordinate_tensor_metadata(self.0.riemann());
        rows.push(("Ricci scalar", self.0.ricci_scalar().to_string()));
        html::card("Curvature", "Mixed Riemann tensor", &rows)
    }

    #[new]
    fn new(py: Python<'_>, metric: &PyMetricTensor) -> PyResult<Self> {
        py.detach(|| Curvature::new(&metric.0))
            .map(Self)
            .map_err(geometry_error)
    }

    /// The mixed Riemann tensor R^ρ_{σμν}, in that slot order.
    #[getter]
    fn riemann(&self) -> PyCoordinateTensor {
        PyCoordinateTensor(self.0.riemann().clone())
    }

    /// Compute the fully covariant Riemann tensor R_{ρσμν}.
    fn riemann_covariant(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.riemann_covariant())
            .map(PyCoordinateTensor)
            .map_err(geometry_error)
    }

    /// The covariant Ricci tensor.
    #[getter]
    fn ricci(&self) -> PyCoordinateTensor {
        PyCoordinateTensor(self.0.ricci().clone())
    }

    #[getter]
    fn ricci_scalar(&self) -> PyExpr {
        PyExpr::from_expr(self.0.ricci_scalar().clone())
    }

    /// Compute the covariant Einstein tensor.
    fn einstein(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.einstein())
            .map(PyCoordinateTensor)
            .map_err(geometry_error)
    }

    /// Compute the fully covariant Weyl tensor, defined from dimension three.
    fn weyl(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.weyl())
            .map(PyCoordinateTensor)
            .map_err(geometry_error)
    }

    /// Compute the Kretschmann scalar R_{ρσμν} R^{ρσμν}.
    fn kretschmann(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.kretschmann())
            .map(PyExpr::from_expr)
            .map_err(geometry_error)
    }
}

fn geometry_error(error: GeometryError) -> PyErr {
    match error {
        GeometryError::Index { .. } => PyIndexError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}

fn signature_pair(signature: Signature) -> (usize, usize) {
    (signature.positive(), signature.negative())
}
