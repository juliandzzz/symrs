//! Certified Lie point symmetries, first integrals, and reductions of ODEs.

use pyo3::prelude::*;
use symrs::math::diffeq::lie_ode::{
    self, CanonicalCoordinates, LieAnsatz, LieFirstIntegral, LieQuadrature, LieReduction,
    PointSymmetry,
};
use symrs::{Expr, Symbol};

use crate::coerce::{Scalar, Variable};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::solvers::format_condition;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPointSymmetry>()?;
    module.add_class::<PyLieFirstIntegral>()?;
    module.add_class::<PyLieQuadrature>()?;
    module.add_class::<PyCanonicalCoordinates>()?;
    module.add_class::<PyLieReduction>()?;
    module.add_function(wrap_pyfunction!(first_order_point_symmetries, module)?)?;
    module.add_function(wrap_pyfunction!(solve_first_order_lie, module)?)?;
    module.add_function(wrap_pyfunction!(first_integral_from_symmetry, module)?)?;
    module.add_function(wrap_pyfunction!(second_order_point_symmetries, module)?)?;
    module.add_function(wrap_pyfunction!(reduce_second_order_lie, module)?)
}

/// A generator xi*d/dx + eta*d/dy.
#[pyclass(frozen, name = "PointSymmetry", module = "symrs.ode")]
struct PyPointSymmetry(PointSymmetry);

#[pymethods]
impl PyPointSymmetry {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\left(\xi, \eta\right) = \left({}, {}\right)",
            latex(&self.0.xi),
            latex(&self.0.eta)
        ))
    }

    #[new]
    fn new(xi: Scalar, eta: Scalar) -> Self {
        Self(PointSymmetry {
            xi: xi.0,
            eta: eta.0,
        })
    }

    #[getter]
    fn xi(&self) -> PyExpr {
        PyExpr::from_expr(self.0.xi.clone())
    }

    #[getter]
    fn eta(&self) -> PyExpr {
        PyExpr::from_expr(self.0.eta.clone())
    }
}

/// An implicit first integral H(x, y) = C on a regular local chart.
#[pyclass(frozen, name = "LieFirstIntegral", module = "symrs.ode")]
struct PyLieFirstIntegral(LieFirstIntegral);

#[pymethods]
impl PyLieFirstIntegral {
    fn _repr_latex_(&self) -> String {
        let integral = match self.0.primitive() {
            Ok(primitive) => latex(primitive),
            Err(_) => quadrature_latex(self.0.quadrature()),
        };
        inline_math(&format!(r"{integral} = \text{{constant}}"))
    }

    #[getter]
    fn symmetry(&self) -> PyPointSymmetry {
        PyPointSymmetry(self.0.symmetry().clone())
    }

    /// Explicit H, or None when native integration cannot find a primitive.
    #[getter]
    fn primitive(&self) -> Option<PyExpr> {
        self.0.primitive().ok().cloned().map(PyExpr::from_expr)
    }

    /// Why the explicit primitive is absent, or None if it was found.
    #[getter]
    fn primitive_error(&self) -> Option<String> {
        self.0.primitive().err().map(ToString::to_string)
    }

    /// A certified first integral by quadrature, even when the primitive is absent.
    #[getter]
    fn quadrature(&self) -> PyLieQuadrature {
        PyLieQuadrature(self.0.quadrature().clone())
    }
}

/// The path integral of a certified closed one-form A dx + B dy.
#[pyclass(frozen, name = "LieQuadrature", module = "symrs.ode")]
struct PyLieQuadrature(LieQuadrature);

#[pymethods]
impl PyLieQuadrature {
    fn _repr_latex_(&self) -> String {
        inline_math(&quadrature_latex(&self.0))
    }

    #[getter]
    fn variables(&self) -> (PyExpr, PyExpr) {
        symbol_pair(self.0.variables())
    }

    /// The ordered, domain-guarded coefficients (A, B).
    #[getter]
    fn coefficients(&self) -> (PyExpr, PyExpr) {
        expression_pair(self.0.coefficients())
    }
}

/// A local chart from (x, y) to (r, s) with an inverse.
#[pyclass(frozen, name = "CanonicalCoordinates", module = "symrs.ode")]
struct PyCanonicalCoordinates(CanonicalCoordinates);

#[pymethods]
impl PyCanonicalCoordinates {
    fn _repr_latex_(&self) -> String {
        let [r, s] = self.0.variables().map(|symbol| symbol_latex(symbol.name()));
        let [first, second] = self.0.forward().map(latex);
        let [inverse_first, inverse_second] = self.0.inverse().map(latex);
        inline_math(&format!(
            r"\text{{Forward: }}\left({r}, {s}\right)=\left({first}, {second}\right)\quad \text{{Inverse: }}\left({inverse_first}, {inverse_second}\right)"
        ))
    }

    /// Supply (r, s), (r(x,y), s(x,y)), and (x(r,s), y(r,s)) for certification by reduction.
    #[new]
    fn new(
        variables: (Variable, Variable),
        forward: (Scalar, Scalar),
        inverse: (Scalar, Scalar),
    ) -> Self {
        let (Variable(r), Variable(s)) = variables;
        let (Scalar(r_of_xy), Scalar(s_of_xy)) = forward;
        let (Scalar(x_of_rs), Scalar(y_of_rs)) = inverse;
        Self(CanonicalCoordinates::new(
            [r, s],
            [r_of_xy, s_of_xy],
            [x_of_rs, y_of_rs],
        ))
    }

    #[getter]
    fn variables(&self) -> (PyExpr, PyExpr) {
        symbol_pair(self.0.variables())
    }

    #[getter]
    fn forward(&self) -> (PyExpr, PyExpr) {
        expression_pair(self.0.forward())
    }

    #[getter]
    fn inverse(&self) -> (PyExpr, PyExpr) {
        expression_pair(self.0.inverse())
    }
}

/// The reduced ODE dv/dr = right_hand_side and reconstruction equation ds/dr = v.
#[pyclass(frozen, name = "LieReduction", module = "symrs.ode")]
struct PyLieReduction(LieReduction);

#[pymethods]
impl PyLieReduction {
    fn _repr_latex_(&self) -> String {
        let [r, s] = self
            .0
            .coordinates()
            .variables()
            .map(|symbol| symbol_latex(symbol.name()));
        let velocity = symbol_latex(self.0.velocity().name());
        let rhs = latex(self.0.right_hand_side());
        inline_math(&format!(
            r"\frac{{\mathrm{{d}}\,{velocity}}}{{\mathrm{{d}}\,{r}}} = {rhs}, \quad \frac{{\mathrm{{d}}\,{s}}}{{\mathrm{{d}}\,{r}}} = {velocity}"
        ))
    }

    #[getter]
    fn coordinates(&self) -> PyCanonicalCoordinates {
        PyCanonicalCoordinates(self.0.coordinates().clone())
    }

    /// The new dependent symbol v = ds/dr.
    #[getter]
    fn velocity(&self) -> PyExpr {
        PyExpr::from_expr(Expr::symbol(self.0.velocity().name()))
    }

    #[getter]
    fn right_hand_side(&self) -> PyExpr {
        PyExpr::from_expr(self.0.right_hand_side().clone())
    }

    #[getter]
    fn domain_conditions(&self) -> Vec<String> {
        self.0
            .domain_conditions()
            .iter()
            .map(format_condition)
            .collect()
    }
}

/// Find a certified basis of Lie point generators for y' = omega.
/// The degree bounds the polynomial numerators; both share the optional fixed denominator.
#[pyfunction(signature = (omega, x, y, degree=2, denominator=None))]
fn first_order_point_symmetries(
    py: Python<'_>,
    omega: Scalar,
    x: Variable,
    y: Variable,
    degree: u8,
    denominator: Option<Scalar>,
) -> PyResult<Vec<PyPointSymmetry>> {
    let ansatz = ansatz(degree, denominator);
    py.detach(|| lie_ode::first_order_point_symmetries(&omega.0, &x.0, &y.0, &ansatz))
        .map(|basis| basis.into_iter().map(PyPointSymmetry).collect())
        .map_err(symrs_error)
}

/// Find a transverse symmetry of y' = omega and construct a local first integral.
#[pyfunction(signature = (omega, x, y, degree=2, denominator=None))]
fn solve_first_order_lie(
    py: Python<'_>,
    omega: Scalar,
    x: Variable,
    y: Variable,
    degree: u8,
    denominator: Option<Scalar>,
) -> PyResult<PyLieFirstIntegral> {
    let ansatz = ansatz(degree, denominator);
    py.detach(|| lie_ode::solve_first_order_lie(&omega.0, &x.0, &y.0, &ansatz))
        .map(PyLieFirstIntegral)
        .map_err(symrs_error)
}

/// Certify the supplied generator and construct a local first integral of y' = omega.
#[pyfunction]
fn first_integral_from_symmetry(
    py: Python<'_>,
    omega: Scalar,
    x: Variable,
    y: Variable,
    xi: Scalar,
    eta: Scalar,
) -> PyResult<PyLieFirstIntegral> {
    let symmetry = PointSymmetry {
        xi: xi.0,
        eta: eta.0,
    };
    py.detach(|| lie_ode::first_integral_from_symmetry(&omega.0, &x.0, &y.0, &symmetry))
        .map(PyLieFirstIntegral)
        .map_err(symrs_error)
}

/// Find a certified basis of Lie point generators for y'' = rhs(x,y,p), p = y'.
/// The degree bounds the polynomial numerators; both share the optional fixed denominator.
#[pyfunction(signature = (rhs, x, y, p, degree=2, denominator=None))]
fn second_order_point_symmetries(
    py: Python<'_>,
    rhs: Scalar,
    x: Variable,
    y: Variable,
    p: Variable,
    degree: u8,
    denominator: Option<Scalar>,
) -> PyResult<Vec<PyPointSymmetry>> {
    let ansatz = ansatz(degree, denominator);
    py.detach(|| lie_ode::second_order_point_symmetries(&rhs.0, &x.0, &y.0, &p.0, &ansatz))
        .map(|basis| basis.into_iter().map(PyPointSymmetry).collect())
        .map_err(symrs_error)
}

/// Reduce y'' = rhs by a supplied point generator. Constant translations need no chart.
#[pyfunction(signature = (rhs, x, y, p, xi, eta, coordinates=None))]
#[allow(clippy::too_many_arguments)] // The Python API names each equation and chart parameter.
fn reduce_second_order_lie(
    py: Python<'_>,
    rhs: Scalar,
    x: Variable,
    y: Variable,
    p: Variable,
    xi: Scalar,
    eta: Scalar,
    coordinates: Option<&PyCanonicalCoordinates>,
) -> PyResult<PyLieReduction> {
    let symmetry = PointSymmetry {
        xi: xi.0,
        eta: eta.0,
    };
    let coordinates = coordinates.map(|coordinates| &coordinates.0);
    py.detach(|| lie_ode::reduce_second_order_lie(&rhs.0, &x.0, &y.0, &p.0, &symmetry, coordinates))
        .map(PyLieReduction)
        .map_err(symrs_error)
}

fn ansatz(degree: u8, denominator: Option<Scalar>) -> LieAnsatz {
    match denominator {
        Some(Scalar(denominator)) => LieAnsatz::Rational {
            degree,
            denominator,
        },
        None => LieAnsatz::Polynomial { degree },
    }
}

fn quadrature_latex(quadrature: &LieQuadrature) -> String {
    let [x, y] = quadrature
        .variables()
        .map(|symbol| symbol_latex(symbol.name()));
    let [a, b] = quadrature.coefficients().map(latex);
    format!(
        r"\int \left(\left({a}\right)\,\mathrm{{d}}{x} + \left({b}\right)\,\mathrm{{d}}{y}\right)"
    )
}

fn symbol_pair([a, b]: [&Symbol; 2]) -> (PyExpr, PyExpr) {
    (
        PyExpr::from_expr(Expr::symbol(a.name())),
        PyExpr::from_expr(Expr::symbol(b.name())),
    )
}

fn expression_pair([a, b]: [&Expr; 2]) -> (PyExpr, PyExpr) {
    (PyExpr::from_expr(a.clone()), PyExpr::from_expr(b.clone()))
}
