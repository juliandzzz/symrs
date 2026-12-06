//! Local symplectic, Poisson, contact, and momentum-map certificates.

use pyo3::prelude::*;
use symrs_diffgeom::forms::symplectic as sp;

use super::PyChart;
use super::forms::{PyDifferentialForm, form_latex};
use crate::coerce::{Scalar, scalars, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySymplecticForm>()?;
    module.add_class::<PyPoissonBivector>()?;
    module.add_class::<PyContactForm>()?;
    module.add_class::<PyChartMap>()?;
    module.add_class::<PyMomentMap>()?;
    module.add_class::<PyLocalReduction>()?;
    Ok(())
}

#[pyclass(frozen, name = "SymplecticForm", module = "symrs.diffgeom")]
struct PySymplecticForm(sp::SymplecticForm);

#[pymethods]
impl PySymplecticForm {
    #[new]
    fn new(py: Python<'_>, form: &PyDifferentialForm) -> PyResult<Self> {
        py.detach(|| sp::SymplecticForm::new(form.0.clone()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn canonical(py: Python<'_>, chart: &PyChart) -> PyResult<Self> {
        py.detach(|| sp::SymplecticForm::canonical(chart.0.clone()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn form(&self) -> PyDifferentialForm {
        PyDifferentialForm(self.0.form().clone())
    }
    #[getter]
    fn poisson_bivector(&self) -> PyPoissonBivector {
        PyPoissonBivector(self.0.poisson_bivector().clone())
    }
    fn hamiltonian_vector_field(
        &self,
        py: Python<'_>,
        hamiltonian: Scalar,
    ) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.hamiltonian_vector_field(&hamiltonian.0))
            .map(wrap_exprs)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"\omega={}", form_latex(self.0.form())))
    }
}

#[pyclass(frozen, name = "PoissonBivector", module = "symrs.diffgeom")]
struct PyPoissonBivector(sp::PoissonBivector);

#[pymethods]
impl PyPoissonBivector {
    #[new]
    fn new(py: Python<'_>, chart: &PyChart, terms: Vec<([usize; 2], Scalar)>) -> PyResult<Self> {
        py.detach(|| {
            sp::PoissonBivector::new(
                chart.0.clone(),
                terms.into_iter().map(|(axes, c)| (axes, c.0)),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }
    #[staticmethod]
    fn canonical(py: Python<'_>, chart: &PyChart) -> PyResult<Self> {
        py.detach(|| sp::PoissonBivector::canonical(chart.0.clone()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn so3(py: Python<'_>, chart: &PyChart) -> PyResult<Self> {
        py.detach(|| sp::PoissonBivector::so3(chart.0.clone()))
            .map(Self)
            .map_err(symrs_error)
    }
    fn component(&self, i: usize, j: usize) -> PyResult<PyExpr> {
        self.0
            .component(i, j)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn bracket(&self, py: Python<'_>, f: Scalar, g: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.bracket(&f.0, &g.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> PyResult<String> {
        let n = self.0.chart().dimension();
        let entries = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| self.0.component(i, j).map(|value| latex(&value)))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(symrs_error)?;
        Ok(inline_math(&format!(r"\Pi={}", bmatrix(entries))))
    }
}

#[pyclass(frozen, name = "ContactForm", module = "symrs.diffgeom")]
struct PyContactForm(sp::ContactForm);

#[pymethods]
impl PyContactForm {
    #[new]
    fn new(py: Python<'_>, form: &PyDifferentialForm) -> PyResult<Self> {
        py.detach(|| sp::ContactForm::new(form.0.clone()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn form(&self) -> PyDifferentialForm {
        PyDifferentialForm(self.0.form().clone())
    }
    fn reeb_vector_field(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.reeb_vector_field().iter().cloned())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"\alpha={}", form_latex(self.0.form())))
    }
}

#[pyclass(frozen, name = "ChartMap", module = "symrs.diffgeom")]
struct PyChartMap(sp::ChartMap);

#[pymethods]
impl PyChartMap {
    #[new]
    fn new(
        py: Python<'_>,
        source: &PyChart,
        target: &PyChart,
        coordinates: Vec<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| sp::ChartMap::new(source.0.clone(), target.0.clone(), scalars(coordinates)))
            .map(Self)
            .map_err(symrs_error)
    }
    fn pullback(&self, py: Python<'_>, form: &PyDifferentialForm) -> PyResult<PyDifferentialForm> {
        py.detach(|| self.0.pullback(&form.0))
            .map(PyDifferentialForm)
            .map_err(symrs_error)
    }
    fn pullback_scalar(&self, py: Python<'_>, value: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.pullback_scalar(&value.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn certify_darboux(
        &self,
        py: Python<'_>,
        target: &PySymplecticForm,
    ) -> PyResult<PyDifferentialForm> {
        py.detach(|| self.0.certify_darboux(&target.0))
            .map(PyDifferentialForm)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Chart map",
            "Coordinate pullback",
            &[
                ("Source dimension", self.0.source().dimension().to_string()),
                ("Target dimension", self.0.target().dimension().to_string()),
            ],
        )
    }
}

#[pyclass(frozen, name = "MomentMap", module = "symrs.diffgeom")]
struct PyMomentMap(sp::MomentMap);

#[pymethods]
impl PyMomentMap {
    #[new]
    fn new(
        py: Python<'_>,
        symplectic: &PySymplecticForm,
        target: &PyPoissonBivector,
        components: Vec<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| sp::MomentMap::new(symplectic.0.clone(), &target.0, scalars(components)))
            .map(Self)
            .map_err(symrs_error)
    }
    fn reduce_to_point(
        &self,
        py: Python<'_>,
        value: Vec<Scalar>,
        inclusion: &PyChartMap,
    ) -> PyResult<PyLocalReduction> {
        py.detach(|| {
            self.0
                .reduce_local(&scalars(value), &inclusion.0, sp::LocalQuotient::Point)
        })
        .map(PyLocalReduction)
        .map_err(symrs_error)
    }
    fn reduce_local(
        &self,
        py: Python<'_>,
        value: Vec<Scalar>,
        inclusion: &PyChartMap,
        projection: &PyChartMap,
        reduced_form: &PySymplecticForm,
    ) -> PyResult<PyLocalReduction> {
        py.detach(|| {
            self.0.reduce_local(
                &scalars(value),
                &inclusion.0,
                sp::LocalQuotient::Chart {
                    projection: &projection.0,
                    reduced_form: &reduced_form.0,
                },
            )
        })
        .map(PyLocalReduction)
        .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Moment map",
            "Infinitesimal equivariance certified",
            &[(
                "Domain conditions",
                self.0.domain_conditions().len().to_string(),
            )],
        )
    }
}

#[pyclass(frozen, name = "LocalReduction", module = "symrs.diffgeom")]
struct PyLocalReduction(sp::LocalReduction);

#[pymethods]
impl PyLocalReduction {
    #[getter]
    fn level_form(&self) -> PyDifferentialForm {
        PyDifferentialForm(self.0.level_form().clone())
    }
    #[getter]
    fn regular_minor(&self) -> PyExpr {
        PyExpr::from_expr(self.0.regular_minor().clone())
    }
    #[getter]
    fn immersion_minor(&self) -> PyExpr {
        PyExpr::from_expr(self.0.immersion_minor().clone())
    }
    #[getter]
    fn projection_minor(&self) -> Option<PyExpr> {
        self.0.projection_minor().cloned().map(PyExpr::from_expr)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Local reduction",
            "Marsden–Weinstein descent certificate",
            &[
                ("Regular minor", self.0.regular_minor().to_string()),
                ("Immersion minor", self.0.immersion_minor().to_string()),
            ],
        )
    }
}
