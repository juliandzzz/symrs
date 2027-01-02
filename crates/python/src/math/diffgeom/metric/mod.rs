//! Exact coordinate metrics and their geometric operators.

mod display;

use pyo3::prelude::*;
use symrs::Expr;
use symrs_diffgeom::{
    Connection, CoordinateTensor, Curvature, DiffgeomLimits, MetricTensor, Signature,
};

use super::{PyChart, coordinate_tensor_metadata};
use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::display::html;
use crate::support::PyErrorMapping;

/// Dense coordinate components, with upper slots first and the final slot varying fastest.
#[pyclass(frozen, eq, name = "CoordinateTensor", module = "symrs.diffgeom")]
#[derive(PartialEq, Eq)]
pub(super) struct PyCoordinateTensor(pub(super) CoordinateTensor);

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
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Construct a contravariant vector from components given in chart order.
    #[staticmethod]
    fn vector(py: Python<'_>, chart: &PyChart, components: &Bound<'_, PyAny>) -> PyResult<Self> {
        let components = exact::exprs(components)?;
        py.detach(|| CoordinateTensor::vector(chart.0.clone(), components))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Test whether every component normalizes to exact zero on its domain.
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Sum over two opposite-variance slots. For a scalar result use component([]).
    fn contract(&self, py: Python<'_>, slot_a: usize, slot_b: usize) -> PyResult<Self> {
        py.detach(|| self.0.contract(slot_a, slot_b))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Contract distinct zero-based (self_slot, other_slot) pairs of opposite variance.
    /// Free slots keep self before other within each variance. Empty pairs give the tensor product.
    fn contract_with(
        &self,
        py: Python<'_>,
        other: &Self,
        pairs: Vec<(usize, usize)>,
    ) -> PyResult<Self> {
        py.detach(|| self.0.contract_with(&other.0, &pairs))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Raise a lower slot with the inverse metric, placing it last among upper slots.
    fn raise_index(&self, py: Python<'_>, slot: usize, metric: &PyMetricTensor) -> PyResult<Self> {
        py.detach(|| self.0.raise_index(slot, &metric.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Lower an upper slot with the metric, placing it first among lower slots.
    fn lower_index(&self, py: Python<'_>, slot: usize, metric: &PyMetricTensor) -> PyResult<Self> {
        py.detach(|| self.0.lower_index(slot, &metric.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the Lie derivative along a contravariant vector on the same chart.
    fn lie_derivative(&self, py: Python<'_>, vector: &Self) -> PyResult<Self> {
        py.detach(|| self.0.lie_derivative(&vector.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }
}

/// A symmetric nondegenerate metric on its regular locus, with exact component expressions.
///
/// The optional signature (positive, negative) declares inertia on the chosen
/// connected regular domain; it is checked against any exactly decidable inertia.
#[pyclass(frozen, name = "MetricTensor", module = "symrs.diffgeom")]
pub(super) struct PyMetricTensor(pub(super) MetricTensor);

#[pymethods]
impl PyMetricTensor {
    fn _repr_latex_(&self) -> String {
        display::latex_repr(&self.0)
    }

    fn _repr_html_(&self) -> String {
        display::html_repr(&self.0)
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
        .map_err(PyErrorMapping::into_py_err)
    }

    /// Flat spacetime of the given dimension and signature (dimension - 1, 1).
    #[staticmethod]
    #[pyo3(signature = (dimension=4))]
    fn minkowski(py: Python<'_>, dimension: usize) -> PyResult<Self> {
        py.detach(|| MetricTensor::minkowski(dimension))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Schwarzschild spacetime in (t, r, theta, phi) and geometrized units.
    #[staticmethod]
    fn schwarzschild(py: Python<'_>, mass: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mass = exact::expr(mass)?;
        py.detach(|| MetricTensor::schwarzschild(mass))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Kerr spacetime in Boyer-Lindquist coordinates; spin is J/M in geometrized units.
    #[staticmethod]
    fn kerr(py: Python<'_>, mass: &Bound<'_, PyAny>, spin: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (mass, spin) = (exact::expr(mass)?, exact::expr(spin)?);
        py.detach(|| MetricTensor::kerr(mass, spin))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Four-dimensional anti-de Sitter spacetime on a static spherical chart.
    #[staticmethod]
    fn ads(py: Python<'_>, radius: &Bound<'_, PyAny>) -> PyResult<Self> {
        let radius = exact::expr(radius)?;
        py.detach(|| MetricTensor::anti_de_sitter(radius))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Four-dimensional de Sitter spacetime on a static spherical chart.
    #[staticmethod]
    fn ds(py: Python<'_>, radius: &Bound<'_, PyAny>) -> PyResult<Self> {
        let radius = exact::expr(radius)?;
        py.detach(|| MetricTensor::de_sitter(radius))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Return an inverse metric component.
    fn inverse_component(&self, row: usize, column: usize) -> PyResult<PyExpr> {
        self.0
            .inverse_component(row, column)
            .map(PyExpr::from_expr)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Return the (positive, negative) inertia, inferred exactly when not declared.
    fn signature(&self, py: Python<'_>) -> PyResult<(usize, usize)> {
        py.detach(|| self.0.signature())
            .map(signature_pair)
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the positive coordinate volume density √|det g|.
    fn volume_density(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.volume_density())
            .map(PyExpr::from_expr)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Return the metric as a covariant rank-two tensor.
    fn covariant_tensor(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.covariant_tensor())
            .map(PyCoordinateTensor)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Set the scalar node budget for subsequent connection and curvature calculations,
    /// including covariant derivatives and curvature invariants.
    #[pyo3(signature = (*, max_scalar_nodes))]
    fn with_limits(&self, max_scalar_nodes: usize) -> Self {
        let limits = DiffgeomLimits::default().with_max_scalar_nodes(max_scalar_nodes);
        Self(self.0.clone().with_limits(limits))
    }

    /// Compute the torsion-free metric-compatible connection.
    fn connection(&self, py: Python<'_>) -> PyResult<PyConnection> {
        py.detach(|| self.0.connection())
            .map(PyConnection)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute curvature. Reuse the result when computing several invariants.
    fn curvature(&self, py: Python<'_>) -> PyResult<PyCurvature> {
        py.detach(|| self.0.curvature())
            .map(PyCurvature)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the covariant Ricci tensor.
    fn ricci_tensor(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.ricci_tensor())
            .map(PyCoordinateTensor)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the Ricci scalar.
    fn ricci_scalar(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.ricci_scalar())
            .map(PyExpr::from_expr)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the covariant Einstein tensor.
    fn einstein_tensor(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.einstein_tensor())
            .map(PyCoordinateTensor)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the contraction Rᵢⱼₖₗ Rⁱʲᵏˡ.
    fn kretschmann_scalar(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.kretschmann_scalar())
            .map(PyExpr::from_expr)
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the Lie derivative of the metric, whose vanishing is Killing's equation.
    fn killing_equations(
        &self,
        py: Python<'_>,
        vector: &PyCoordinateTensor,
    ) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.killing_equations(&vector.0))
            .map(PyCoordinateTensor)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Test exact vanishing of the Killing equations, not unknown identities.
    fn is_killing(&self, py: Python<'_>, vector: &PyCoordinateTensor) -> PyResult<bool> {
        py.detach(|| self.0.is_killing(&vector.0))
            .map_err(PyErrorMapping::into_py_err)
    }
}

fn signature_pair(signature: Signature) -> (usize, usize) {
    (signature.positive(), signature.negative())
}

/// The torsion-free metric-compatible (Levi-Civita) connection of a coordinate metric.
#[pyclass(frozen, name = "Connection", module = "symrs.diffgeom")]
pub(super) struct PyConnection(pub(super) Connection);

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
            .map_err(PyErrorMapping::into_py_err)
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

    /// Append the covariant derivative slot last: for a vector V, component([i, j])
    /// of the result is ∇_j V^i.
    fn covariant_derivative(
        &self,
        py: Python<'_>,
        tensor: &PyCoordinateTensor,
    ) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.covariant_derivative(&tensor.0))
            .map(PyCoordinateTensor)
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the curvature from these already constructed Christoffel symbols.
    fn curvature(&self, py: Python<'_>) -> PyResult<PyCurvature> {
        py.detach(|| self.0.curvature())
            .map(PyCurvature)
            .map_err(PyErrorMapping::into_py_err)
    }
}

/// Riemann curvature and its contractions. Construct from a metric or reuse a Connection.
#[pyclass(frozen, name = "Curvature", module = "symrs.diffgeom")]
pub(super) struct PyCurvature(pub(super) Curvature);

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
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the fully covariant Weyl tensor, defined from dimension three.
    fn weyl(&self, py: Python<'_>) -> PyResult<PyCoordinateTensor> {
        py.detach(|| self.0.weyl())
            .map(PyCoordinateTensor)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the Kretschmann scalar R_{ρσμν} R^{ρσμν}.
    fn kretschmann(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.kretschmann())
            .map(PyExpr::from_expr)
            .map_err(PyErrorMapping::into_py_err)
    }
}
