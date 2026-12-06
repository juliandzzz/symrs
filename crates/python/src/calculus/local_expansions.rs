//! Python access to certified local expansions and formal series arithmetic.

use pyo3::exceptions::PyValueError;
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyZeroDivisionError};
use pyo3::prelude::*;
use symrs::LimitDirection;
use symrs::math::multivariate_series::{
    self, AsymptoticSeries, AsymptoticSeriesError, BigO, MultivariateTaylorError,
};
use symrs::math::residue::{self as native_residue, ResidueError};
use symrs::{LaurentError, SeriesError};

use super::bind_limit_at;
use crate::core::PyExpr;
use crate::core::assumptions::strip_symbol_declarations;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

/// A formal Laurent series around zero, with exact rational coefficients.
/// An optional remainder is the first unknown exponent; without one, the series is exact.
/// Arithmetic requires the same variable on both sides and propagates the precision.
#[pyclass(frozen, name = "AsymptoticSeries", module = "symrs")]
struct PyAsymptoticSeries(AsymptoticSeries);

#[pymethods]
impl PyAsymptoticSeries {
    /// Build a series from (integer exponent, exact rational coefficient) pairs.
    #[new]
    #[pyo3(signature = (var, terms, remainder=None))]
    fn new(
        var: &Bound<'_, PyAny>,
        terms: &Bound<'_, PyAny>,
        remainder: Option<i32>,
    ) -> PyResult<Self> {
        let var = PyExpr::coerce_symbol(var)?;
        let coefficients = terms
            .try_iter()?
            .map(|term| {
                let (exponent, coefficient): (i32, Bound<'_, PyAny>) = term?.extract()?;
                Ok((exponent, PyExpr::coerce_rational(&coefficient)?))
            })
            .collect::<PyResult<Vec<_>>>()?;
        terms
            .py()
            .detach(|| AsymptoticSeries::new(var, coefficients, remainder.map(BigO::new)))
            .map(Self)
            .map_err(asymptotic_error)
    }

    /// Expand a supported expression at zero through inclusive order, retaining the formal tail.
    /// This does not carry over the certified domain of the original expression.
    #[staticmethod]
    fn from_expr(expr: &Bound<'_, PyAny>, var: &Bound<'_, PyAny>, order: usize) -> PyResult<Self> {
        let py = expr.py();
        let expr = PyExpr::coerce_expr(expr)?;
        let var = PyExpr::coerce_symbol(var)?;
        py.detach(|| AsymptoticSeries::from_expr(&expr, &var, order))
            .map(Self)
            .map_err(laurent_error)
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add(&other.0))
            .map(Self)
            .map_err(asymptotic_error)
    }

    fn __sub__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.sub(&other.0))
            .map(Self)
            .map_err(asymptotic_error)
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.mul(&other.0))
            .map(Self)
            .map_err(asymptotic_error)
    }

    fn __truediv__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.div(&other.0))
            .map(Self)
            .map_err(asymptotic_error)
    }

    /// Discard the unknown tail, returning an exact Laurent polynomial as a series.
    fn remove_o(&self) -> Self {
        Self(self.0.remove_o())
    }

    /// Convert to an expression with an unevaluated O term if the series has a remainder.
    fn to_expr(&self) -> PyExpr {
        PyExpr::from_expr(self.0.to_expr())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&latex(&self.0.to_expr()))
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_directional_limit, module)?)?;
    module.add_function(wrap_pyfunction!(_series_at_positive_infinity, module)?)?;
    module.add_class::<PyAsymptoticSeries>()?;
    module.add_function(wrap_pyfunction!(residue, module)?)?;
    module.add_function(wrap_pyfunction!(residue_at_infinity, module)?)?;
    module.add_function(wrap_pyfunction!(multivariate_taylor, module)?)
}

/// Evaluate a certified real limit at the requested target and direction.
#[pyfunction]
fn _directional_limit(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    direction: &str,
) -> PyResult<Py<PyAny>> {
    let expression = PyExpr::coerce_expr(expr)?;
    let direction = match direction {
        "both" => LimitDirection::Both,
        "+" => LimitDirection::Right,
        "-" => LimitDirection::Left,
        _ => {
            return Err(PyValueError::new_err(
                "limit direction must be both, +, or -",
            ));
        }
    };
    bind_limit_at(py, &expression, var, target, direction)
}

#[pyfunction]
fn _series_at_positive_infinity(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    order: usize,
) -> PyResult<PyExpr> {
    let expression = PyExpr::coerce_expr(expr)?;
    let variable = PyExpr::coerce_symbol(var)?;
    let expression = strip_symbol_declarations(&expression);
    py.detach(|| multivariate_series::series_at_positive_infinity(&expression, &variable, order))
        .map(PyExpr::from_expr)
        .map_err(laurent_error)
}

/// Compute the coefficient of (var - point)**(-1) in a supported local Laurent expansion.
#[pyfunction]
fn residue(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    point: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let py = expr.py();
    let expr = PyExpr::coerce_expr(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    let point = PyExpr::coerce_expr(point)?;
    py.detach(|| native_residue::residue(&expr, &var, &point))
        .map(PyExpr::from_expr)
        .map_err(residue_error)
}

/// Compute the residue of expr d(var) at infinity, including the sign of the inversion Jacobian.
#[pyfunction]
fn residue_at_infinity(expr: &Bound<'_, PyAny>, var: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let py = expr.py();
    let expr = PyExpr::coerce_expr(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    py.detach(|| native_residue::residue_at_infinity(&expr, &var))
        .map(PyExpr::from_expr)
        .map_err(residue_error)
}

/// Return (polynomial, remainder_order) of an expansion through inclusive total degree order.
/// Supply the expansion point as (symbol, center) pairs, one per variable.
#[pyfunction]
fn multivariate_taylor(
    expr: &Bound<'_, PyAny>,
    point: &Bound<'_, PyAny>,
    order: usize,
) -> PyResult<(PyExpr, usize)> {
    let expr = PyExpr::coerce_expr(expr)?;
    let centers = point
        .try_iter()?
        .map(|entry| {
            let (var, center): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
            Ok((PyExpr::coerce_symbol(&var)?, PyExpr::coerce_expr(&center)?))
        })
        .collect::<PyResult<Vec<_>>>()?;
    point
        .py()
        .detach(|| multivariate_series::multivariate_taylor(&expr, &centers, order))
        .map(|series| {
            (
                PyExpr::from_expr(series.to_expr()),
                series.remainder_order(),
            )
        })
        .map_err(taylor_error)
}

fn residue_error(error: ResidueError) -> PyErr {
    match error {
        ResidueError::ExpansionLimit => PyOverflowError::new_err(error.to_string()),
        ResidueError::UnsupportedExpression(_)
        | ResidueError::UncertifiedGerm(_)
        | ResidueError::UncertifiedDomain(_) => PyNotImplementedError::new_err(error.to_string()),
        ResidueError::Laurent(error) => laurent_error(error),
        ResidueError::UnsupportedPoint | ResidueError::Expression(_) => symrs_error(error),
    }
}

fn taylor_error(error: MultivariateTaylorError) -> PyErr {
    match error {
        MultivariateTaylorError::WorkLimit => PyOverflowError::new_err(error.to_string()),
        MultivariateTaylorError::UnsupportedExpression(_)
        | MultivariateTaylorError::UncertifiedDomain
        | MultivariateTaylorError::Differentiation(_) => {
            PyNotImplementedError::new_err(error.to_string())
        }
        MultivariateTaylorError::InvalidVariables
        | MultivariateTaylorError::DependentCenter
        | MultivariateTaylorError::Gamma(_)
        | MultivariateTaylorError::PolyGamma(_)
        | MultivariateTaylorError::Expression(_) => symrs_error(error),
    }
}

fn laurent_error(error: LaurentError) -> PyErr {
    match error {
        LaurentError::OrderLimitExceeded { .. }
        | LaurentError::PowerLimitExceeded { .. }
        | LaurentError::ExpressionLimitExceeded { .. }
        | LaurentError::ExponentLimitExceeded { .. }
        | LaurentError::TermLimitExceeded { .. }
        | LaurentError::InsufficientExpansionOrder { .. }
        | LaurentError::LeadingTermUndetermined { .. }
        | LaurentError::Taylor(
            SeriesError::OrderLimitExceeded { .. } | SeriesError::PowerLimitExceeded { .. },
        ) => PyOverflowError::new_err(error.to_string()),
        _ => PyNotImplementedError::new_err(error.to_string()),
    }
}

fn asymptotic_error(error: AsymptoticSeriesError) -> PyErr {
    match error {
        AsymptoticSeriesError::ExponentOverflow | AsymptoticSeriesError::WorkLimit => {
            PyOverflowError::new_err(error.to_string())
        }
        AsymptoticSeriesError::NonInvertibleDivisor => {
            PyZeroDivisionError::new_err(error.to_string())
        }
        _ => symrs_error(error),
    }
}
