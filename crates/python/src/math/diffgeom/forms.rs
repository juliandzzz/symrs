use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::Expr;
use symrs_diffgeom::{DifferentialForm, FrameSign, Orientation, OrthonormalFrame};

use super::{PyChart, PyMetricTensor, differential_term};
use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::support::PyErrorMapping;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDifferentialForm>()?;
    module.add_class::<PyOrthonormalFrame>()
}

pub(super) fn form_latex(form: &DifferentialForm) -> String {
    if form.is_zero() {
        return "0".to_owned();
    }
    let coordinates = form.chart().coordinates();
    form.terms()
        .map(|(axes, coefficient)| {
            let wedge = axes
                .iter()
                .map(|&axis| format!(r"\mathrm{{d}}{}", symbol_latex(coordinates[axis].name())))
                .collect::<Vec<_>>()
                .join(r" \wedge ");
            if wedge.is_empty() {
                latex(coefficient)
            } else {
                differential_term(coefficient, &wedge)
            }
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

/// A homogeneous coordinate differential form.
///
/// Terms may be a dict from zero-based basis tuples to exact scalars, or an
/// iterable of (axes, coefficient) pairs. The order of axes supplies the
/// sign, and repeated axes vanish. No terms gives the zero form of that degree.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "DifferentialForm",
    module = "symrs.diffgeom"
)]
#[derive(Clone, PartialEq, Eq)]
pub(super) struct PyDifferentialForm(pub(super) DifferentialForm);

#[pymethods]
impl PyDifferentialForm {
    fn _repr_latex_(&self) -> String {
        inline_math(&form_latex(&self.0))
    }

    #[new]
    #[pyo3(signature = (chart, degree, terms=None))]
    fn new(
        py: Python<'_>,
        chart: &PyChart,
        degree: isize,
        terms: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let terms = terms.map(form_terms).transpose()?.unwrap_or_default();
        py.detach(|| DifferentialForm::new(chart.0.clone(), degree, terms))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    #[getter]
    fn chart(&self) -> PyChart {
        PyChart(self.0.chart().clone())
    }

    /// Exterior degree, which may be formal (for example -1 for a contracted scalar).
    #[getter]
    fn degree(&self) -> isize {
        self.0.degree()
    }

    /// Test whether all coefficients normalize to zero on the form's domain.
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Return the coefficient of the ordered wedge of coordinate differentials.
    fn coefficient(&self, axes: Vec<usize>) -> PyResult<PyExpr> {
        self.0
            .coefficient(&axes)
            .map(PyExpr::from_expr)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add(&other.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the alternating wedge product on the same chart.
    fn wedge(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.wedge(&other.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Apply the exterior derivative d.
    fn exterior_derivative(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.exterior_derivative())
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Contract with a vector given by its contravariant components in chart order.
    fn interior_product(&self, py: Python<'_>, vector: &Bound<'_, PyAny>) -> PyResult<Self> {
        let vector = exact::exprs(vector)?;
        py.detach(|| self.0.interior_product(&vector))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the Cartan Lie derivative along a vector given in chart order.
    fn lie_derivative(&self, py: Python<'_>, vector: &Bound<'_, PyAny>) -> PyResult<Self> {
        let vector = exact::exprs(vector)?;
        py.detach(|| self.0.lie_derivative(&vector))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Apply the metric Hodge star, with chart orientation unless reversed is true.
    #[pyo3(signature = (metric, *, reversed=false))]
    fn hodge_star(
        &self,
        py: Python<'_>,
        metric: &PyMetricTensor,
        reversed: bool,
    ) -> PyResult<Self> {
        let orientation = if reversed {
            Orientation::Reversed
        } else {
            Orientation::ChartOrder
        };
        py.detach(|| self.0.hodge_star(&metric.0, orientation))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the metric formal adjoint of the exterior derivative.
    fn codifferential(&self, py: Python<'_>, metric: &PyMetricTensor) -> PyResult<Self> {
        py.detach(|| self.0.codifferential(&metric.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the Laplace-de Rham operator dδ + δd.
    fn laplace_de_rham(&self, py: Python<'_>, metric: &PyMetricTensor) -> PyResult<Self> {
        py.detach(|| self.0.laplace_de_rham(&metric.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }
}

/// A pseudo-orthonormal coframe, with its torsion-free metric connection.
///
/// Pass an ordered sequence of (sign, one_form) pairs, with signs +1 or -1.
/// The signed coframe must reproduce the metric exactly.
#[pyclass(frozen, name = "OrthonormalFrame", module = "symrs.diffgeom")]
struct PyOrthonormalFrame(OrthonormalFrame);

#[pymethods]
impl PyOrthonormalFrame {
    fn _repr_latex_(&self) -> String {
        let equations = self
            .0
            .signed_coframe()
            .iter()
            .enumerate()
            .map(|(i, (sign, form))| {
                let sign = match sign {
                    FrameSign::Positive => "+1",
                    FrameSign::Negative => "-1",
                };
                format!(
                    r"\theta^{{{i}}} &= {} \qquad \varepsilon_{{{i}}} = {sign}",
                    form_latex(form)
                )
            })
            .collect::<Vec<_>>()
            .join(r" \\ ");
        inline_math(&format!(r"\begin{{aligned}} {equations} \end{{aligned}}"))
    }

    #[new]
    fn new(
        py: Python<'_>,
        metric: &PyMetricTensor,
        coframe: Vec<(i8, PyDifferentialForm)>,
    ) -> PyResult<Self> {
        let coframe = coframe
            .into_iter()
            .map(|(sign, form)| {
                let sign = match sign {
                    1 => FrameSign::Positive,
                    -1 => FrameSign::Negative,
                    _ => return Err(PyValueError::new_err("coframe sign must be +1 or -1")),
                };
                Ok((sign, form.0))
            })
            .collect::<PyResult<_>>()?;
        py.detach(|| OrthonormalFrame::new(&metric.0, coframe))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Return the indexed orthonormal one-form.
    fn coframe(&self, index: usize) -> PyResult<PyDifferentialForm> {
        self.0
            .coframe(index)
            .cloned()
            .map(PyDifferentialForm)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Return the connection one-form ω^a_b.
    fn spin_connection(&self, a: usize, b: usize) -> PyResult<PyDifferentialForm> {
        self.0
            .spin_connection(a, b)
            .cloned()
            .map(PyDifferentialForm)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute the curvature two-form Ω^a_b.
    fn curvature_form(&self, py: Python<'_>, a: usize, b: usize) -> PyResult<PyDifferentialForm> {
        py.detach(|| self.0.curvature_form(a, b))
            .map(PyDifferentialForm)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Compute Gaussian curvature in two dimensions.
    fn gaussian_curvature(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.gaussian_curvature())
            .map(PyExpr::from_expr)
            .map_err(PyErrorMapping::into_py_err)
    }
}

type FormTerm = (Vec<usize>, Expr);

fn form_terms(terms: &Bound<'_, PyAny>) -> PyResult<Vec<FormTerm>> {
    if let Ok(terms) = terms.cast::<PyDict>() {
        terms
            .iter()
            .map(|(axes, value)| Ok((axes.extract()?, exact::expr(&value)?)))
            .collect()
    } else {
        exact::items(terms)?
            .map(|term| {
                let (axes, value): (Vec<usize>, Bound<'_, PyAny>) = term?.extract()?;
                Ok((axes, exact::expr(&value)?))
            })
            .collect()
    }
}
