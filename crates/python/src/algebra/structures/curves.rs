//! Exact plane curves and local branch certificates.
use crate::coerce::{Scalar, Variable, expr_rational};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::html;
use crate::support::symrs_error;
use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs::{Expr, Polynomial, Symbol};
use symrs_algebra::{
    UniPolynomial,
    curves::{
        genus::{self, PlaneSingularity},
        projective::{self, ProjectiveIntersection},
        puiseux::{self, PuiseuxBranch},
    },
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPlaneCurve>()?;
    module.add_class::<PyPuiseuxBranch>()?;
    module.add_class::<PyPlaneSingularity>()?;
    module.add_class::<PyProjectiveIntersection>()?;
    module.add_function(wrap_pyfunction!(projective_plane_genus, module)?)?;
    module.add_function(wrap_pyfunction!(projective_curve_intersection, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "PlaneCurve", module = "symrs.algebra")]
struct PyPlaneCurve {
    polynomial: Polynomial,
    axes: [Symbol; 2],
}

#[pymethods]
impl PyPlaneCurve {
    #[new]
    fn new(py: Python<'_>, equation: Scalar, x: Variable, y: Variable) -> PyResult<Self> {
        let polynomial = py
            .detach(|| Polynomial::from_expr(&equation.0))
            .map_err(symrs_error)?;
        Ok(Self {
            polynomial,
            axes: [x.0, y.0],
        })
    }
    fn singularities(&self, py: Python<'_>) -> PyResult<Vec<PyPlaneSingularity>> {
        py.detach(|| genus::affine_singularities(&self.polynomial, [&self.axes[0], &self.axes[1]]))
            .map(|v| v.into_iter().map(PyPlaneSingularity).collect())
            .map_err(symrs_error)
    }
    fn puiseux_branches(
        &self,
        py: Python<'_>,
        point: (Scalar, Scalar),
        order: u32,
    ) -> PyResult<Vec<PyPuiseuxBranch>> {
        let x = expr_rational(&point.0.0)?;
        let y = expr_rational(&point.1.0)?;
        py.detach(|| {
            puiseux::puiseux_branches(
                &self.polynomial,
                &self.axes[0],
                &self.axes[1],
                [&x, &y],
                order,
            )
        })
        .map(|v| v.into_iter().map(PyPuiseuxBranch).collect())
        .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!("{} = 0", latex(&self.polynomial.to_expr())))
    }
}

#[pyclass(frozen, name = "PuiseuxBranch", module = "symrs.algebra")]
struct PyPuiseuxBranch(PuiseuxBranch);

#[pymethods]
impl PyPuiseuxBranch {
    #[getter]
    fn order(&self) -> u32 {
        self.0.order()
    }
    #[getter]
    fn ramification_index(&self) -> u32 {
        self.0.ramification_index()
    }
    #[getter]
    fn x_terms(&self) -> Vec<(u32, PyExpr)> {
        self.0
            .x_terms()
            .map(|(power, coefficient)| (power, PyExpr::from_expr(coefficient.to_expr())))
            .collect()
    }
    #[getter]
    fn y_terms(&self) -> Vec<(u32, PyExpr)> {
        self.0
            .y_terms()
            .map(|(power, coefficient)| (power, PyExpr::from_expr(coefficient.to_expr())))
            .collect()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Puiseux branch",
            "Truncated local parametrization",
            &[
                ("Order", self.0.order().to_string()),
                (
                    "Ramification index",
                    self.0.ramification_index().to_string(),
                ),
            ],
        )
    }
}

#[pyclass(frozen, name = "PlaneSingularity", module = "symrs.algebra")]
struct PyPlaneSingularity(PlaneSingularity<2>);

#[pymethods]
impl PyPlaneSingularity {
    #[getter]
    fn multiplicity(&self) -> u32 {
        self.0.multiplicity()
    }
    #[getter]
    fn delta(&self) -> usize {
        self.0.delta()
    }
    #[getter]
    fn geometric_branches(&self) -> usize {
        self.0.geometric_branches()
    }
    #[getter]
    fn is_ordinary(&self) -> bool {
        self.0.is_ordinary()
    }
    fn residue_representation(&self, variable: Variable) -> (PyExpr, Vec<PyExpr>) {
        let point = self.0.point();
        (
            poly_expr(point.modulus(), &variable.0),
            point
                .coordinates()
                .iter()
                .map(|p| poly_expr(p, &variable.0))
                .collect(),
        )
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Plane curve singularity",
            "Closed affine point",
            &[
                ("Multiplicity", self.0.multiplicity().to_string()),
                ("Delta", self.0.delta().to_string()),
                (
                    "Geometric branches",
                    self.0.geometric_branches().to_string(),
                ),
            ],
        )
    }
}

#[pyclass(frozen, name = "ProjectiveIntersection", module = "symrs.algebra")]
struct PyProjectiveIntersection(ProjectiveIntersection);

#[pymethods]
impl PyProjectiveIntersection {
    #[getter]
    fn bezout_number(&self) -> BigInt {
        self.0.bezout_number().clone()
    }
    #[getter]
    fn point_lengths(&self) -> Vec<(usize, BigInt, BigInt)> {
        self.0
            .points()
            .iter()
            .map(|p| {
                (
                    p.chart(),
                    p.residue_degree().clone(),
                    p.multiplicity().clone(),
                )
            })
            .collect()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Projective intersection",
            "Bézout cycle",
            &[
                ("Degree", self.0.bezout_number().to_string()),
                ("Closed points", self.0.points().len().to_string()),
            ],
        )
    }
}

#[pyfunction]
fn projective_plane_genus(
    py: Python<'_>,
    equation: Scalar,
    axes: [Variable; 3],
) -> PyResult<usize> {
    py.detach(|| {
        let polynomial = Polynomial::from_expr(&equation.0).map_err(symrs_error)?;
        genus::geometric_genus(&polynomial, axes.each_ref().map(|v| &v.0)).map_err(symrs_error)
    })
}

#[pyfunction]
fn projective_curve_intersection(
    py: Python<'_>,
    first: Scalar,
    second: Scalar,
    axes: [Variable; 3],
) -> PyResult<PyProjectiveIntersection> {
    py.detach(|| {
        let first = Polynomial::from_expr(&first.0).map_err(symrs_error)?;
        let second = Polynomial::from_expr(&second.0).map_err(symrs_error)?;
        projective::projective_intersection([&first, &second], &axes.map(|v| v.0))
            .map(PyProjectiveIntersection)
            .map_err(symrs_error)
    })
}

fn poly_expr(poly: &UniPolynomial, variable: &Symbol) -> PyExpr {
    let x = Expr::symbol(variable.name());
    PyExpr::from_expr(
        poly.coefficients()
            .iter()
            .rev()
            .fold(Expr::integer(0), |value, c| {
                value * x.clone() + Expr::from_normalized_rational(c.clone())
            }),
    )
}
