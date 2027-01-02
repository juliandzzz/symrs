//! Exact complex coordinates, fractional-linear maps and zero counts.
use crate::coerce::{Scalar, Variable, expr_rational};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::html;
use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs::math::GaussianRational;
use symrs::math::complex::{self, Contour, FixedPoints, Mobius, MobiusKind, RiemannPoint};
use symrs::{ExactConstant, Expr};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMobius>()?;
    module.add_class::<PyContour>()?;
    module.add_function(wrap_pyfunction!(schwarz_christoffel_integrand, module)?)?;
    module.add_function(wrap_pyfunction!(joukowski, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "Mobius", module = "symrs.calculus")]
struct PyMobius(Mobius);

#[pymethods]
impl PyMobius {
    #[new]
    fn new(a: ComplexPair, b: ComplexPair, c: ComplexPair, d: ComplexPair) -> PyResult<Self> {
        Mobius::new(point(a)?, point(b)?, point(c)?, point(d)?)
            .map(Self)
            .map_err(symrs_error)
    }
    fn apply(&self, z: Option<ComplexPair>) -> PyResult<Option<PyExpr>> {
        let z = z
            .map(point)
            .transpose()?
            .map_or(RiemannPoint::Infinity, RiemannPoint::Finite);
        Ok(match self.0.apply(&z) {
            RiemannPoint::Infinity => None,
            RiemannPoint::Finite(value) => Some(PyExpr::from_expr(as_expr(&value))),
        })
    }
    fn compose(&self, inner: &Self) -> Self {
        Self(self.0.compose(&inner.0))
    }
    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0.classify() {
            MobiusKind::Identity => "identity",
            MobiusKind::Parabolic => "parabolic",
            MobiusKind::Elliptic => "elliptic",
            MobiusKind::Hyperbolic => "hyperbolic",
            MobiusKind::Loxodromic => "loxodromic",
        }
    }
    fn fixed_points(&self) -> Option<Vec<Option<PyExpr>>> {
        let wrap = |value| match value {
            RiemannPoint::Finite(e) => Some(PyExpr::from_expr(e)),
            RiemannPoint::Infinity => None,
        };
        match self.0.fixed_points() {
            FixedPoints::All => None,
            FixedPoints::One(p) => Some(vec![wrap(p)]),
            FixedPoints::Two(points) => Some(points.into_iter().map(wrap).collect()),
        }
    }
    fn _repr_latex_(&self) -> String {
        let [a, b, c, d] = self
            .0
            .coefficients()
            .each_ref()
            .map(|value| latex(&as_expr(value)));
        inline_math(&format!(r"z\mapsto\frac{{({a})z+({b})}}{{({c})z+({d})}}"))
    }
}

#[pyclass(frozen, name = "Contour", module = "symrs.calculus")]
struct PyContour(Contour);

#[pymethods]
impl PyContour {
    #[staticmethod]
    fn rectangle(lower_left: ComplexPair, upper_right: ComplexPair) -> PyResult<Self> {
        Contour::rectangle(point(lower_left)?, point(upper_right)?)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn polygon(py: Python<'_>, vertices: Vec<ComplexPair>) -> PyResult<Self> {
        py.detach(|| {
            Contour::polygon(points(vertices)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }
    #[staticmethod]
    fn left_half_plane(origin: ComplexPair, direction: ComplexPair) -> PyResult<Self> {
        Contour::left_half_plane(point(origin)?, point(direction)?)
            .map(Self)
            .map_err(symrs_error)
    }
    fn zero_count(&self, py: Python<'_>, polynomial: Vec<ComplexPair>) -> PyResult<usize> {
        py.detach(|| self.0.zero_count(&points(polynomial)?).map_err(symrs_error))
    }
    fn argument_principle(
        &self,
        py: Python<'_>,
        numerator: Vec<ComplexPair>,
        denominator: Vec<ComplexPair>,
    ) -> PyResult<isize> {
        py.detach(|| {
            self.0
                .argument_principle(&points(numerator)?, &points(denominator)?)
                .map_err(symrs_error)
        })
    }
    fn rouche_count(
        &self,
        py: Python<'_>,
        base: Vec<ComplexPair>,
        perturbation: Vec<ComplexPair>,
    ) -> PyResult<usize> {
        py.detach(|| {
            self.0
                .rouche_count(&points(base)?, &points(perturbation)?)
                .map_err(symrs_error)
        })
    }
    fn _repr_html_(&self) -> String {
        html::card("Oriented contour", "Exact winding and zero counts", &[])
    }
}

#[pyfunction]
fn schwarz_christoffel_integrand(
    py: Python<'_>,
    variable: Variable,
    prevertices: Vec<(Option<Scalar>, Scalar)>,
) -> PyResult<PyExpr> {
    py.detach(|| {
        let vertices = prevertices
            .into_iter()
            .map(|(x, angle)| {
                Ok((
                    x.map(|x| expr_rational(&x.0))
                        .transpose()?
                        .map_or(RiemannPoint::Infinity, RiemannPoint::Finite),
                    expr_rational(&angle.0)?,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        complex::schwarz_christoffel_integrand(&variable.0, &vertices)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}
#[pyfunction]
fn joukowski(z: Scalar) -> PyResult<PyExpr> {
    let reciprocal = Expr::pow(z.0.clone(), -1).map_err(symrs_error)?;
    Ok(PyExpr::from_expr(z.0 + reciprocal))
}

type ComplexPair = (Scalar, Scalar);
fn point((re, im): ComplexPair) -> PyResult<GaussianRational> {
    GaussianRational::new(expr_rational(&re.0)?, expr_rational(&im.0)?).map_err(symrs_error)
}
fn points(values: Vec<ComplexPair>) -> PyResult<Vec<GaussianRational>> {
    values.into_iter().map(point).collect()
}
fn as_expr(z: &GaussianRational) -> Expr {
    Expr::from_normalized_rational(z.real_part().clone())
        + Expr::exact_constant(ExactConstant::ImaginaryUnit)
            * Expr::from_normalized_rational(z.imaginary_part().clone())
}
