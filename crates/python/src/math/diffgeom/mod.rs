//! Exact coordinate geometry, exterior calculus, and general relativity.

mod adm;
mod forms;
mod gauge;
mod metric;
mod petrov;
mod symmetry;
mod symplectic;
mod variation;

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_diffgeom::{Chart, CoordinateTensor, GeometryError};

use self::metric::{PyConnection, PyCurvature, PyMetricTensor};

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
    gauge::register(module)?;
    symplectic::register(module)?;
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

fn geometry_error(error: GeometryError) -> PyErr {
    match error {
        GeometryError::Index { .. } => PyIndexError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}
