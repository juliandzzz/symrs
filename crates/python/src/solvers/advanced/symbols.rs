//! Exact pseudodifferential composition and elliptic formal parametrices.
use crate::coerce::{Scalar, Variable};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::html;
use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs::math::{
    diffeq::pseudodiff::{ClassicalSymbol, PhaseSpace, PseudodiffLimits, Quantization},
    solving::real_geometry::formula::RealFormula,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPhaseSpace>()?;
    module.add_class::<PyClassicalSymbol>()?;
    Ok(())
}

#[pyclass(frozen, name = "PhaseSpace", module = "symrs.solvers")]
struct PyPhaseSpace(PhaseSpace);

#[pymethods]
impl PyPhaseSpace {
    #[new]
    fn new(pairs: Vec<(Variable, Variable)>) -> PyResult<Self> {
        PhaseSpace::new(pairs.into_iter().map(|(x, xi)| (x.0, xi.0)).collect())
            .map(Self)
            .map_err(symrs_error)
    }
    #[pyo3(signature = (left, right, order, *, weyl=false))]
    fn compose(
        &self,
        py: Python<'_>,
        left: Scalar,
        right: Scalar,
        order: usize,
        weyl: bool,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0.compose(
                &left.0,
                &right.0,
                quantization(weyl),
                order,
                PseudodiffLimits::default(),
            )
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Phase space",
            "Paired position and frequency coordinates",
            &[("Dimension", self.0.pairs().len().to_string())],
        )
    }
}

#[pyclass(frozen, name = "ClassicalSymbol", module = "symrs.solvers")]
struct PyClassicalSymbol(ClassicalSymbol);

#[pymethods]
impl PyClassicalSymbol {
    #[new]
    fn new(py: Python<'_>, phase: &PyPhaseSpace, expression: Scalar) -> PyResult<Self> {
        py.detach(|| ClassicalSymbol::new(&phase.0, &expression.0, PseudodiffLimits::default()))
            .map(Self)
            .map_err(symrs_error)
    }
    fn as_expr(&self) -> PyExpr {
        PyExpr::from_expr(self.0.as_expr())
    }
    #[getter]
    fn principal_symbol(&self) -> Option<(i64, PyExpr)> {
        self.0
            .principal_symbol()
            .map(|(degree, value)| (degree, PyExpr::from_expr(value.clone())))
    }
    #[pyo3(signature = (order, *, weyl=false))]
    fn left_parametrix(&self, py: Python<'_>, order: usize, weyl: bool) -> PyResult<Self> {
        py.detach(|| {
            self.0.left_parametrix(
                quantization(weyl),
                order,
                &RealFormula::True,
                PseudodiffLimits::default(),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&latex(&self.0.as_expr()))
    }
}

fn quantization(weyl: bool) -> Quantization {
    if weyl {
        Quantization::Weyl
    } else {
        Quantization::KohnNirenberg
    }
}
