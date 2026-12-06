//! Exact Grassmannian and canonical form bindings for positive geometry.

mod gauss_manin;
mod twisted;

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_algebra::RationalFunction;
use symrs_hep::amplitude::positive_geometry as pg;

use crate::coerce::{Scalar, expr_rational, fraction};
use crate::core::PyExpr;
use crate::core::latex::inline_math;
use crate::display::{html, svg};
use crate::support::symrs_error;

pub(in crate::domains::physics::hep) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<GrassmannianPoint>()?;
    module.add_class::<PositroidCell>()?;
    module.add_class::<PluckerRelation>()?;
    module.add_class::<ProjectiveSimplex>()?;
    module.add_class::<ProjectivePolygon>()?;
    module.add_function(wrap_pyfunction!(plucker_relations, module)?)?;
    module.add_function(wrap_pyfunction!(three_term_plucker_relations, module)?)?;
    module.add_function(wrap_pyfunction!(triangulated_canonical_form, module)?)?;
    module.add_function(wrap_pyfunction!(polar_volume_canonical_form, module)?)?;
    gauss_manin::register(module)?;
    twisted::register(module)
}

#[pyclass(frozen, module = "symrs.hep")]
struct GrassmannianPoint(pg::GrassmannianPoint);

#[pymethods]
impl GrassmannianPoint {
    #[new]
    fn new(py: Python<'_>, rows: Vec<Vec<Scalar>>) -> PyResult<Self> {
        let rows = rational_rows(rows)?;
        py.detach(|| pg::GrassmannianPoint::from_matrix(&rows))
            .map(Self)
            .map_err(symrs_error)
    }
    fn plucker_minor(
        &self,
        py: Python<'_>,
        ordered_columns: Vec<usize>,
    ) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .plucker_minor(&ordered_columns)
            .as_ref()
            .map(|value| fraction(py, value))
            .transpose()
    }
    fn is_totally_positive(&self) -> bool {
        self.0.is_totally_positive()
    }
    fn positroid_cell(&self, py: Python<'_>) -> PyResult<PositroidCell> {
        py.detach(|| self.0.positroid_cell())
            .map(PositroidCell)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Grassmannian point",
            "Oriented maximal minors of a rational matrix",
            &[("Totally positive", self.0.is_totally_positive().to_string())],
        )
    }
}

#[pyclass(frozen, module = "symrs.hep")]
struct PositroidCell(pg::PositroidCell);

#[pymethods]
impl PositroidCell {
    #[getter]
    fn grassmann_necklace(&self) -> Vec<Vec<usize>> {
        self.0.grassmann_necklace().to_vec()
    }
    #[getter]
    fn decorated_permutation(&self) -> Vec<(usize, &'static str)> {
        self.0
            .decorated_permutation()
            .iter()
            .enumerate()
            .map(|(i, value)| match value {
                pg::DecoratedImage::Index(j) => (*j, "ordinary"),
                pg::DecoratedImage::Loop => (i, "loop"),
                pg::DecoratedImage::Coloop => (i, "coloop"),
            })
            .collect()
    }
    fn is_in_closure_of(&self, upper: &Self) -> bool {
        self.0.is_in_closure_of(&upper.0)
    }
    fn checks_plabic_labels(&self, py: Python<'_>, labels: Vec<Vec<usize>>) -> bool {
        py.detach(|| self.0.checks_plabic_labels(&labels))
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Positroid cell",
            "Grassmann necklace and decorated permutation",
            &[("Columns", self.0.grassmann_necklace().len().to_string())],
        )
    }
    fn _repr_svg_(&self) -> Option<String> {
        let permutation = self.decorated_permutation();
        if permutation.len() > 24 {
            return None;
        }
        let nodes = (0..permutation.len())
            .map(|i| i.to_string())
            .collect::<Vec<_>>();
        let edges = permutation
            .iter()
            .enumerate()
            .map(|(i, &(j, decoration))| {
                (
                    i,
                    j,
                    if i == j {
                        decoration.to_owned()
                    } else {
                        String::new()
                    },
                    svg::Arrow::Directed,
                )
            })
            .collect::<Vec<_>>();
        Some(svg::directed_graph_svg(
            "Decorated permutation",
            &nodes,
            &edges,
            &[],
        ))
    }
}

#[pyclass(frozen, module = "symrs.hep")]
struct PluckerRelation(pg::PluckerRelation);

#[pymethods]
impl PluckerRelation {
    #[getter]
    fn terms(&self) -> Vec<(i8, Vec<usize>, Vec<usize>)> {
        self.0.terms().to_vec()
    }
    fn evaluate(&self, py: Python<'_>, point: &GrassmannianPoint) -> PyResult<Option<Py<PyAny>>> {
        let result = py.detach(|| self.0.evaluate(&point.0));
        result.as_ref().map(|value| fraction(py, value)).transpose()
    }
    fn _repr_latex_(&self) -> String {
        let terms = self
            .0
            .terms()
            .iter()
            .map(|(sign, a, b)| {
                let a = a.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
                let b = b.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
                let sign = if *sign > 0 { "+" } else { "-" };
                format!(r"{sign}\Delta_{{{a}}}\Delta_{{{b}}}")
            })
            .collect::<Vec<_>>()
            .join(" ");
        inline_math(&format!("{} = 0", terms.trim_start_matches('+')))
    }
}

#[pyclass(frozen, module = "symrs.hep")]
struct ProjectiveSimplex(pg::ProjectiveSimplex);

#[pymethods]
impl ProjectiveSimplex {
    #[new]
    fn new(py: Python<'_>, vertices: Vec<Vec<Scalar>>) -> PyResult<Self> {
        let vertices = rational_rows(vertices)?;
        py.detach(|| pg::ProjectiveSimplex::from_affine_vertices(&vertices))
            .map(Self)
            .map_err(symrs_error)
    }
    fn canonical_form(&self, py: Python<'_>, coordinates: Vec<Scalar>) -> PyResult<PyExpr> {
        let coordinates = rational_functions(coordinates)?;
        let result = py
            .detach(|| self.0.canonical_form(&coordinates))
            .map_err(symrs_error)?;
        result.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Projective simplex",
            "Affine vertices orient the canonical differential form",
            &[],
        )
    }
}

#[pyclass(frozen, module = "symrs.hep")]
struct ProjectivePolygon(pg::ProjectivePolygon);

#[pymethods]
impl ProjectivePolygon {
    #[new]
    fn new(py: Python<'_>, vertices: Vec<[Scalar; 2]>) -> PyResult<Self> {
        let vertices = vertices
            .into_iter()
            .map(rational_pair)
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| pg::ProjectivePolygon::new(vertices))
            .map(Self)
            .map_err(symrs_error)
    }
    fn canonical_form_by_fan(
        &self,
        py: Python<'_>,
        anchor: usize,
        coordinates: [Scalar; 3],
    ) -> PyResult<PyExpr> {
        let coordinates = coordinate_triple(coordinates)?;
        let result = py
            .detach(|| self.0.canonical_form_by_fan(anchor, &coordinates))
            .map_err(symrs_error)?;
        result.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
    }
    fn canonical_form_by_dual(&self, py: Python<'_>, coordinates: [Scalar; 3]) -> PyResult<PyExpr> {
        let coordinates = coordinate_triple(coordinates)?;
        let result = py
            .detach(|| self.0.canonical_form_by_dual(&coordinates))
            .map_err(symrs_error)?;
        result.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
    }
    fn edge_residue(&self, py: Python<'_>, edge: usize, u: Scalar) -> PyResult<PyExpr> {
        let u = rational_function(&u)?;
        let result = py
            .detach(|| self.0.edge_residue(edge, &u))
            .map_err(symrs_error)?;
        result.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Projective polygon",
            "Oriented boundary with fan and polar-dual canonical forms",
            &[],
        )
    }
}

#[pyfunction]
fn plucker_relations(
    py: Python<'_>,
    rank: usize,
    columns: usize,
) -> PyResult<Vec<PluckerRelation>> {
    Ok(py.detach(|| {
        pg::plucker_relations(rank, columns)
            .into_iter()
            .map(PluckerRelation)
            .collect()
    }))
}

#[pyfunction]
fn three_term_plucker_relations(
    py: Python<'_>,
    rank: usize,
    columns: usize,
) -> PyResult<Vec<PluckerRelation>> {
    Ok(py.detach(|| {
        pg::three_term_plucker_relations(rank, columns)
            .into_iter()
            .map(PluckerRelation)
            .collect()
    }))
}

#[pyfunction]
fn triangulated_canonical_form(
    py: Python<'_>,
    simplices: Vec<PyRef<'_, ProjectiveSimplex>>,
    coordinates: Vec<Scalar>,
) -> PyResult<PyExpr> {
    let simplices = simplices
        .iter()
        .map(|simplex| simplex.0.clone())
        .collect::<Vec<_>>();
    let coordinates = rational_functions(coordinates)?;
    let result = py
        .detach(|| pg::triangulated_canonical_form(&simplices, &coordinates))
        .map_err(symrs_error)?;
    result.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

#[pyfunction]
fn polar_volume_canonical_form(
    py: Python<'_>,
    inward_facets: Vec<Vec<Scalar>>,
    dual_boundary_simplices: Vec<Vec<usize>>,
    coordinates: Vec<Scalar>,
) -> PyResult<PyExpr> {
    let facets = rational_rows(inward_facets)?;
    let coordinates = rational_functions(coordinates)?;
    let result = py
        .detach(|| pg::polar_volume_canonical_form(&facets, &dual_boundary_simplices, &coordinates))
        .map_err(symrs_error)?;
    result.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

fn rational_rows(rows: Vec<Vec<Scalar>>) -> PyResult<Vec<Vec<BigRational>>> {
    rows.into_iter()
        .map(|row| row.iter().map(|value| expr_rational(&value.0)).collect())
        .collect()
}

fn rational_pair([x, y]: [Scalar; 2]) -> PyResult<[BigRational; 2]> {
    Ok([expr_rational(&x.0)?, expr_rational(&y.0)?])
}

fn rational_function(value: &Scalar) -> PyResult<RationalFunction> {
    RationalFunction::from_expr_algebraic(&value.0).map_err(symrs_error)
}

fn rational_functions(coordinates: Vec<Scalar>) -> PyResult<Vec<RationalFunction>> {
    coordinates.iter().map(rational_function).collect()
}

fn coordinate_triple([y0, y1, y2]: [Scalar; 3]) -> PyResult<[RationalFunction; 3]> {
    Ok([
        rational_function(&y0)?,
        rational_function(&y1)?,
        rational_function(&y2)?,
    ])
}
