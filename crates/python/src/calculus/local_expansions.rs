//! Python access to certified local expansions and formal series arithmetic.

use pyo3::exceptions::PyValueError;

use pyo3::prelude::*;
use symrs::LimitDirection;
use symrs::math::multivariate_series::{self, AsymptoticSeries, BigO};
use symrs::math::residue::{self as native_residue};

use super::bind_limit_at;
use crate::core::PyExpr;
use crate::core::assumptions::strip_symbol_declarations;
use crate::core::latex::{inline_math, latex};
use crate::support::PyErrorMapping;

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
            .map_err(PyErrorMapping::into_py_err)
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
            .map_err(PyErrorMapping::into_py_err)
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add(&other.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn __sub__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.sub(&other.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.mul(&other.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn __truediv__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.div(&other.0))
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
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
    module.add_function(wrap_pyfunction!(_piecewise_limit, module)?)?;
    module.add_function(wrap_pyfunction!(_complex_limit, module)?)?;
    module.add_function(wrap_pyfunction!(_series_at_positive_infinity, module)?)?;
    module.add_class::<PyAsymptoticSeries>()?;
    module.add_function(wrap_pyfunction!(_residue, module)?)?;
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
) -> PyResult<super::PyLimitResult> {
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

fn parse_direction(direction: &str) -> PyResult<LimitDirection> {
    match direction {
        "both" => Ok(LimitDirection::Both),
        "+" => Ok(LimitDirection::Right),
        "-" => Ok(LimitDirection::Left),
        _ => Err(PyValueError::new_err(
            "limit direction must be both, +, or -",
        )),
    }
}

fn coerce_gaussian_rational(value: &Bound<'_, PyAny>) -> PyResult<symrs::math::GaussianRational> {
    if let Ok((re, im)) = value.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>() {
        let real = PyExpr::coerce_rational(&re)?;
        let imag = PyExpr::coerce_rational(&im)?;
        return symrs::math::GaussianRational::new(real, imag).map_err(crate::support::symrs_error);
    }
    let expr = PyExpr::coerce_expr(value)?;
    let (re_poly, im_poly) = symrs::real_geometry::cartesian_polynomials(&expr)
        .map_err(|_| PyValueError::new_err("expected an exact Gaussian rational (a + b*I)"))?;
    let as_rat = |p: &symrs::Polynomial| -> PyResult<num_rational::BigRational> {
        if p.is_zero() {
            return Ok(num_traits::Zero::zero());
        }
        let mut terms = p.terms();
        if let (Some((powers, coeff)), None) = (terms.next(), terms.next())
            && powers.iter().all(|&e| e == 0)
        {
            return Ok(coeff.clone());
        }
        Err(PyValueError::new_err(
            "expected an exact Gaussian rational (a + b*I)",
        ))
    };
    symrs::math::GaussianRational::new(as_rat(&re_poly)?, as_rat(&im_poly)?)
        .map_err(crate::support::symrs_error)
}

/// Evaluate an opt-in conditional limit retaining unresolved parameter sign splits.
#[pyfunction]
fn _piecewise_limit(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    direction: &str,
) -> PyResult<super::PyPiecewiseLimitResult> {
    let expression = PyExpr::coerce_expr(expr)?;
    let direction = parse_direction(direction)?;
    super::bind_piecewise_limit_at(py, &expression, var, target, direction)
}

/// Evaluate a directional complex limit along a Gaussian rational ray or real angle.
#[pyfunction]
#[pyo3(signature = (expr, var, point, direction = None, angle = None))]
fn _complex_limit(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    point: &Bound<'_, PyAny>,
    direction: Option<&Bound<'_, PyAny>>,
    angle: Option<&Bound<'_, PyAny>>,
) -> PyResult<super::PyComplexLimitResult> {
    if direction.is_some() && angle.is_some() {
        return Err(PyValueError::new_err(
            "specify either direction or angle, not both",
        ));
    }
    let expression = strip_symbol_declarations(&PyExpr::coerce_expr(expr)?);
    let variable = PyExpr::coerce_symbol(var)?;
    let riemann_point = if let Ok(text) = point.extract::<String>()
        && text == "oo"
    {
        symrs::math::RiemannPoint::Infinity
    } else if let Ok(value) = point.extract::<f64>()
        && value.is_infinite()
        && value.is_sign_positive()
    {
        symrs::math::RiemannPoint::Infinity
    } else {
        symrs::math::RiemannPoint::Finite(coerce_gaussian_rational(point)?)
    };
    let limits = symrs::math::LimitLimits::default();
    let outcome = if let Some(theta_obj) = angle {
        let theta = strip_symbol_declarations(&PyExpr::coerce_expr(theta_obj)?);
        py.detach(|| {
            symrs::math::complex_limit_at_angle(
                &expression,
                &variable,
                &riemann_point,
                &theta,
                limits,
            )
        })
        .map_err(crate::support::symrs_error)?
    } else {
        let dir = match direction {
            Some(value) => coerce_gaussian_rational(value)?,
            None => {
                symrs::math::GaussianRational::new(num_traits::One::one(), num_traits::Zero::zero())
                    .map_err(crate::support::symrs_error)?
            }
        };
        py.detach(|| {
            symrs::math::complex_limit_at(&expression, &variable, &riemann_point, &dir, limits)
        })
        .map_err(crate::support::symrs_error)?
    };
    Ok(super::PyComplexLimitResult::from_complex_limit(outcome))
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
        .map_err(PyErrorMapping::into_py_err)
}

/// At infinity the change of variable contributes a negative Jacobian.
#[pyfunction]
#[pyo3(signature = (expr, var, point))]
fn _residue(
    py: Python<'_>,
    expr: &PyExpr,
    var: crate::coerce::Variable,
    point: Option<&PyExpr>,
) -> PyResult<PyExpr> {
    py.detach(|| match point {
        Some(point) => native_residue::residue(&expr.inner, &var.0, &point.inner),
        None => native_residue::residue_at_infinity(&expr.inner, &var.0),
    })
    .map(PyExpr::from_expr)
    .map_err(PyErrorMapping::into_py_err)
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
        .map_err(PyErrorMapping::into_py_err)
}
