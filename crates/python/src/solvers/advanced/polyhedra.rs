//! Exact H/V polyhedra, faces, and lattice-point counting.

use crate::coerce::{
    Scalar, expr_rational, expr_rational_rows, expr_rationals, fraction, fraction_rows, fractions,
};
use crate::display::{html, svg};
use crate::support::symrs_error;
use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs::math::solving::polyhedra::{
    EhrhartQuasiPolynomial, FaceLattice, HPolyhedron, Halfspace, PolyhedronLimits, VPolyhedron,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPolyhedron>()?;
    module.add_class::<PyFaceLattice>()?;
    module.add_class::<PyEhrhartQuasiPolynomial>()?;
    Ok(())
}

#[pyclass(frozen, name = "Polyhedron", module = "symrs.solvers")]
struct PyPolyhedron(VPolyhedron);

#[pymethods]
impl PyPolyhedron {
    fn dual_cone(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| {
            let limits = PolyhedronLimits::default();
            self.0.dual_cone(limits).and_then(|h| h.to_v(limits))
        })
        .map(Self)
        .map_err(symrs_error)
    }
    #[staticmethod]
    fn from_halfspaces(
        py: Python<'_>,
        dimension: usize,
        inequalities: Vec<(Vec<Scalar>, Scalar)>,
    ) -> PyResult<Self> {
        let inequalities = inequalities
            .into_iter()
            .map(|(a, b)| Ok(Halfspace::new(expr_rationals(a)?, expr_rational(&b.0)?)))
            .collect::<PyResult<_>>()?;
        let limits = PolyhedronLimits::default();
        py.detach(|| HPolyhedron::new(dimension, inequalities, limits).and_then(|h| h.to_v(limits)))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    #[pyo3(signature = (dimension, vertices, *, rays=Vec::new(), lineality=Vec::new(), max_coefficient_bits=None, max_operations=None))]
    fn from_generators(
        py: Python<'_>,
        dimension: usize,
        vertices: Vec<Vec<Scalar>>,
        rays: Vec<Vec<Scalar>>,
        lineality: Vec<Vec<Scalar>>,
        max_coefficient_bits: Option<u64>,
        max_operations: Option<usize>,
    ) -> PyResult<Self> {
        let (vertices, rays, lineality) = (
            expr_rational_rows(vertices)?,
            expr_rational_rows(rays)?,
            expr_rational_rows(lineality)?,
        );
        let mut limits = PolyhedronLimits::default();
        if let Some(bits) = max_coefficient_bits {
            limits = limits.with_max_coefficient_bits(bits);
        }
        if let Some(operations) = max_operations {
            limits = limits.with_max_operations(operations);
        }
        py.detach(|| VPolyhedron::new(dimension, vertices, rays, lineality, limits))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn is_bounded(&self) -> bool {
        self.0.is_bounded()
    }
    #[getter]
    fn vertices(&self, py: Python<'_>) -> PyResult<FractionRows> {
        fraction_rows(py, self.0.points())
    }
    #[getter]
    fn rays(&self, py: Python<'_>) -> PyResult<FractionRows> {
        fraction_rows(py, self.0.rays())
    }
    #[getter]
    fn lineality(&self, py: Python<'_>) -> PyResult<FractionRows> {
        fraction_rows(py, self.0.lineality())
    }
    fn halfspaces(&self, py: Python<'_>) -> PyResult<Vec<HalfspaceRow>> {
        let result = py
            .detach(|| self.0.to_h(PolyhedronLimits::default()))
            .map_err(symrs_error)?;
        result
            .inequalities()
            .iter()
            .map(|h| Ok((fractions(py, h.normal())?, fraction(py, h.bound())?)))
            .collect()
    }
    fn face_lattice(&self, py: Python<'_>) -> PyResult<PyFaceLattice> {
        py.detach(|| self.0.face_lattice(PolyhedronLimits::default()))
            .map(PyFaceLattice)
            .map_err(symrs_error)
    }
    fn ehrhart(&self, py: Python<'_>) -> PyResult<PyEhrhartQuasiPolynomial> {
        py.detach(|| self.0.ehrhart(PolyhedronLimits::default()))
            .map(PyEhrhartQuasiPolynomial)
            .map_err(symrs_error)
    }
    fn volume(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(
            py,
            &py.detach(|| self.0.volume(PolyhedronLimits::default()))
                .map_err(symrs_error)?,
        )
    }
    fn lattice_point_count(&self, py: Python<'_>, dilation: u64) -> PyResult<BigInt> {
        let dilation = i64::try_from(dilation).map_err(symrs_error)?;
        py.detach(|| self.0.ehrhart(PolyhedronLimits::default()))
            .map(|p| p.evaluate(dilation))
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Rational polyhedron",
            "Generator description",
            &[
                ("Dimension", self.0.dimension().to_string()),
                ("Vertices", self.0.points().len().to_string()),
                ("Rays", self.0.rays().len().to_string()),
            ],
        )
    }
}

#[pyclass(frozen, name = "FaceLattice", module = "symrs.solvers")]
struct PyFaceLattice(FaceLattice);

#[pymethods]
impl PyFaceLattice {
    #[getter]
    fn faces(&self) -> Vec<(Option<usize>, Vec<usize>)> {
        self.0
            .faces()
            .iter()
            .map(|f| (f.dimension(), f.vertex_indices().to_vec()))
            .collect()
    }
    #[getter]
    fn covers(&self) -> Vec<(usize, usize)> {
        self.0.covers().to_vec()
    }
    fn _repr_svg_(&self) -> String {
        let nodes = self
            .0
            .faces()
            .iter()
            .map(|f| format!("{:?}", f.vertex_indices()))
            .collect::<Vec<_>>();
        let edges = self
            .0
            .covers()
            .iter()
            .map(|&(a, b)| (a, b, String::new(), svg::Arrow::Directed))
            .collect::<Vec<_>>();
        svg::directed_graph_svg("Polyhedral face lattice", &nodes, &edges, &[])
    }
}

#[pyclass(frozen, name = "EhrhartQuasiPolynomial", module = "symrs.solvers")]
struct PyEhrhartQuasiPolynomial(EhrhartQuasiPolynomial);

#[pymethods]
impl PyEhrhartQuasiPolynomial {
    #[getter]
    fn period(&self) -> usize {
        self.0.period()
    }
    fn evaluate(&self, dilation: i64) -> BigInt {
        self.0.evaluate(dilation)
    }
    fn relative_interior(&self, dilation: i64) -> PyResult<BigInt> {
        self.0.relative_interior(dilation).map_err(symrs_error)
    }
    fn coefficients(&self, py: Python<'_>, residue: usize) -> PyResult<Option<Vec<Py<PyAny>>>> {
        self.0
            .coefficients(residue)
            .map(|values| fractions(py, values))
            .transpose()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Ehrhart quasi-polynomial",
            "Exact lattice-point counts",
            &[("Period", self.0.period().to_string())],
        )
    }
}

type FractionRows = Vec<Vec<Py<PyAny>>>;
type HalfspaceRow = (Vec<Py<PyAny>>, Py<PyAny>);
