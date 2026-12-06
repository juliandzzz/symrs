//! Exact differential forms and discrete exterior calculus.
use crate::coerce::{Scalar, expr_rational, fraction};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::{html, svg};
use crate::support::symrs_error;
use num_rational::BigRational;
use pyo3::prelude::*;
use symrs::{
    Expr,
    discretize::feec::{
        CircumcentricMesh, FeecElement, ReferenceForm, whitney_form as build_whitney,
    },
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyReferenceForm>()?;
    module.add_class::<PyFeecElement>()?;
    module.add_class::<PyCircumcentricMesh>()?;
    module.add_function(wrap_pyfunction!(whitney_form, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "ReferenceForm", module = "symrs.pde")]
struct PyReferenceForm(ReferenceForm);

#[pymethods]
impl PyReferenceForm {
    #[new]
    fn new(dimension: usize, degree: usize, coefficients: Vec<(u8, Scalar)>) -> PyResult<Self> {
        ReferenceForm::from_coefficients(
            dimension,
            degree,
            coefficients
                .into_iter()
                .map(|(mask, value)| (mask, value.0)),
        )
        .map(Self)
        .map_err(symrs_error)
    }
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.0.shape()
    }
    fn coefficient(&self, wedge_mask: u8) -> PyExpr {
        PyExpr::from_expr(self.0.coefficient(wedge_mask))
    }
    fn exterior_derivative(&self) -> PyResult<Self> {
        self.0.exterior_derivative().map(Self).map_err(symrs_error)
    }
    fn wedge(&self, other: &Self) -> PyResult<Self> {
        self.0.wedge(&other.0).map(Self).map_err(symrs_error)
    }
    fn trace(&self, vertices: Vec<usize>) -> PyResult<Self> {
        self.0.trace(&vertices).map(Self).map_err(symrs_error)
    }
    fn integrate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.integrate()).map_err(symrs_error)?)
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.0.equivalent(&other.0)
    }
    fn _repr_latex_(&self) -> String {
        let (dimension, degree) = self.0.shape();
        let terms: Vec<_> = (0_u8..1 << dimension)
            .filter(|mask| mask.count_ones() as usize == degree)
            .filter_map(|mask| {
                let coefficient = self.0.coefficient(mask);
                (coefficient != Expr::integer(0)).then(|| {
                    let factors: Vec<_> = ["dx_1", "dx_2", "dx_3"]
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, label)| (mask & (1 << i) != 0).then_some(label))
                        .collect();
                    format!(
                        r"\left({}\right) {}",
                        latex(&coefficient),
                        factors.join(r" \wedge ")
                    )
                })
            })
            .collect();
        if terms.is_empty() {
            inline_math("0")
        } else {
            inline_math(&terms.join(" + "))
        }
    }
}
#[pyfunction]
fn whitney_form(dimension: usize, vertices: Vec<usize>) -> PyResult<PyReferenceForm> {
    build_whitney(dimension, &vertices)
        .map(PyReferenceForm)
        .map_err(symrs_error)
}

#[pyclass(frozen, name = "FeecElement", module = "symrs.pde")]
struct PyFeecElement(FeecElement);

#[pymethods]
impl PyFeecElement {
    #[staticmethod]
    fn nedelec(py: Python<'_>, dimension: usize, order: u32) -> PyResult<Self> {
        py.detach(|| FeecElement::nedelec(dimension, order))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn raviart_thomas(py: Python<'_>, dimension: usize, order: u32) -> PyResult<Self> {
        py.detach(|| FeecElement::raviart_thomas(dimension, order))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn bdm(py: Python<'_>, dimension: usize, order: u32) -> PyResult<Self> {
        py.detach(|| FeecElement::bdm(dimension, order))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn shape_functions(&self) -> Vec<PyReferenceForm> {
        self.0
            .shape_functions()
            .iter()
            .cloned()
            .map(PyReferenceForm)
            .collect()
    }
    fn degrees_of_freedom(
        &self,
        py: Python<'_>,
        form: &PyReferenceForm,
    ) -> PyResult<Vec<Py<PyAny>>> {
        fractions(
            py,
            &py.detach(|| self.0.degrees_of_freedom(&form.0))
                .map_err(symrs_error)?,
        )
    }
    fn interpolate(&self, py: Python<'_>, form: &PyReferenceForm) -> PyResult<PyReferenceForm> {
        py.detach(|| self.0.interpolate(&form.0))
            .map(PyReferenceForm)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "FEEC element",
            "Reference simplex",
            &[("Basis size", self.0.shape_functions().len().to_string())],
        )
    }
}

#[pyclass(frozen, name = "CircumcentricMesh", module = "symrs.pde")]
struct PyCircumcentricMesh {
    mesh: CircumcentricMesh,
    vertex_count: usize,
}

#[pymethods]
impl PyCircumcentricMesh {
    #[new]
    fn new(
        py: Python<'_>,
        vertices: Vec<(Scalar, Scalar)>,
        triangles: Vec<[usize; 3]>,
    ) -> PyResult<Self> {
        let vertices: Vec<_> = vertices
            .into_iter()
            .map(|(x, y)| Ok([expr_rational(&x.0)?, expr_rational(&y.0)?]))
            .collect::<PyResult<_>>()?;
        let mesh = py
            .detach(|| CircumcentricMesh::from_triangles(&vertices, &triangles))
            .map_err(symrs_error)?;
        Ok(Self {
            mesh,
            vertex_count: vertices.len(),
        })
    }
    #[getter]
    fn edges(&self) -> Vec<(usize, usize)> {
        self.mesh.edges().iter().map(|&[a, b]| (a, b)).collect()
    }
    fn coboundary(&self, degree: usize) -> Option<Vec<Vec<i8>>> {
        self.mesh.coboundary(degree).map(<[_]>::to_vec)
    }
    fn hodge_star(&self, py: Python<'_>, degree: usize) -> PyResult<Option<Vec<Py<PyAny>>>> {
        self.mesh
            .hodge_star(degree)
            .map(|values| fractions(py, values))
            .transpose()
    }
    fn codifferential(
        &self,
        py: Python<'_>,
        degree: usize,
        cochain: Vec<Scalar>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let values = rationals(cochain)?;
        fractions(
            py,
            &py.detach(|| self.mesh.codifferential(degree, &values))
                .map_err(symrs_error)?,
        )
    }
    fn laplacian(
        &self,
        py: Python<'_>,
        degree: usize,
        cochain: Vec<Scalar>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let values = rationals(cochain)?;
        fractions(
            py,
            &py.detach(|| self.mesh.laplacian(degree, &values))
                .map_err(symrs_error)?,
        )
    }
    fn _repr_svg_(&self) -> String {
        let nodes = (0..self.vertex_count)
            .map(|i| i.to_string())
            .collect::<Vec<_>>();
        let edges = self
            .edges()
            .into_iter()
            .map(|(a, b)| (a, b, String::new(), svg::Arrow::Undirected))
            .collect::<Vec<_>>();
        svg::directed_graph_svg("Circumcentric mesh incidence", &nodes, &edges, &[])
    }
}

pub(super) fn rationals(values: Vec<Scalar>) -> PyResult<Vec<BigRational>> {
    values.into_iter().map(|v| expr_rational(&v.0)).collect()
}
pub(super) fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|v| fraction(py, v)).collect()
}
