//! Certified rational charts of signed quadratic covers.

use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs_algebra::RationalFunction;
use symrs_hep::hyperlog::rationalize::QuadraticRationalization;

use crate::core::{Expr, PyExpr};
use crate::support::symrs_error;

use super::read_polynomial;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyQuadraticRationalization>()
}

/// A certified chart of `y² = Q(x)` in the exact rational-function field.
/// The root map is signed; this class does not certify a principal branch,
/// the absence of contour poles, or specializations of symbolic parameters.
#[pyclass(frozen, eq, name = "QuadraticRationalization", module = "symrs.hep")]
#[derive(Eq, PartialEq)]
struct PyQuadraticRationalization(QuadraticRationalization);

#[pymethods]
impl PyQuadraticRationalization {
    /// Tries exact rational point discovery at zero and projective infinity.
    #[staticmethod]
    fn discover(
        py: Python<'_>,
        poly: &Bound<'_, PyAny>,
        variable: &Bound<'_, PyAny>,
        parameter: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let poly = read_polynomial(poly)?;
        let variable = PyExpr::coerce_symbol(variable)?;
        let parameter = PyExpr::coerce_symbol(parameter)?;
        py.detach(|| QuadraticRationalization::discover(&poly, &variable, &parameter))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Parametrizes `y² = (x - scale)(x - mass_squared)` for distinct endpoints.
    /// Writing `s = scale`, `m² = mass_squared`, and `t = parameter`, the chart is
    /// `x = (s + m²)/2 − (m² − s)(t + 1/t)/4`, `y = (m² − s)(1/t − t)/4`.
    #[staticmethod]
    fn threshold(
        py: Python<'_>,
        variable: &Bound<'_, PyAny>,
        parameter: &Bound<'_, PyAny>,
        scale: &Bound<'_, PyAny>,
        mass_squared: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let variable = PyExpr::coerce_symbol(variable)?;
        let parameter = PyExpr::coerce_symbol(parameter)?;
        let scale = PyExpr::coerce_expr(scale)?;
        let mass_squared = PyExpr::coerce_expr(mass_squared)?;
        py.detach(|| {
            let scale = read_rational(&scale)?;
            let mass_squared = read_rational(&mass_squared)?;
            QuadraticRationalization::threshold(&variable, &parameter, &scale, &mass_squared)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// The rational substitution `x(t)`.
    #[getter]
    fn variable_map(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.variable_map()))
    }

    /// The signed square-root coordinate `y(t)`.
    #[getter]
    fn root_map(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.root_map()))
    }

    /// The signed derivative `dx/dt`.
    #[getter]
    fn jacobian(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.jacobian()))
    }

    /// Substitutes `x(t)` into a rational function without multiplying by the Jacobian
    /// or preserving removable source-domain holes.
    fn pullback(&self, py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let expr = PyExpr::coerce_expr(expr)?;
        py.detach(|| {
            let expr = read_rational(&expr)?;
            let pulled_back = self.0.pullback(&expr).map_err(symrs_error)?;
            rational_expr(&pulled_back)
        })
    }
}

fn read_rational(expression: &Expr) -> PyResult<RationalFunction> {
    RationalFunction::from_expr_algebraic(expression).map_err(symrs_error)
}

fn rational_expr(value: &RationalFunction) -> PyResult<PyExpr> {
    value.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}
