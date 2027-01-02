//! Exact coordinate geometry, exterior calculus, and general relativity.

mod adm;
mod forms;
mod gauge;
mod metric;
mod petrov;
mod symmetry;
mod symplectic;
mod variation;

use pyo3::prelude::*;
use symrs::Expr;
use symrs_diffgeom::{Chart, CoordinateTensor};

use self::metric::{PyConnection, PyCoordinateTensor, PyCurvature, PyMetricTensor};

use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::support::PyErrorMapping;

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
            .map_err(PyErrorMapping::into_py_err)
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
