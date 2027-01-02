//! Exact real-root isolation and real polynomial-system solving.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyModule, PyString, PyTuple};
use symrs::RealAlgebraic;
use symrs::math::GroebnerLimits;
use symrs::math::solving::equations::roots::{self, RealSystemMethod};
use symrs::math::solving::polynomial_solver::real_roots_of_algebraic_expression;
use symrs::math::solving::real_algebraic::real_roots_with_multiplicities;

use crate::algebra::PyPolynomial;
use crate::coerce::fraction;
use crate::core::assumptions::{PyAssumptions, kernel_assumptions};
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::core::{PyExpr, PyFloat};
use crate::support::{PyErrorMapping, symrs_error};

/// An exact real algebraic root, represented by a certified rational interval.
#[pyclass(frozen, module = "symrs")]
pub(crate) struct RealRoot {
    pub(crate) value: RealAlgebraic,
    pub(crate) multiplicity: Option<u32>,
}

#[pymethods]
impl RealRoot {
    fn _repr_latex_(&self) -> String {
        let root = real_algebraic_latex(&self.value);
        match self.multiplicity {
            Some(multiplicity) => {
                inline_math(&format!(r"{root}\quad\text{{multiplicity }}{multiplicity}"))
            }
            None => inline_math(&root),
        }
    }

    /// The open isolating interval as two fractions.Fraction endpoints.
    #[getter]
    fn interval(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let interval = self.value.isolating_interval();
        Ok((
            fraction(py, interval.lower())?,
            fraction(py, interval.upper())?,
        ))
    }

    /// Multiplicity in the input polynomial, or None for a system coordinate.
    #[getter]
    fn multiplicity(&self) -> Option<u32> {
        self.multiplicity
    }

    /// Return a symrs.Float approximation at the requested decimal precision.
    #[pyo3(signature = (digits = 15))]
    fn approx(&self, py: Python<'_>, digits: u32) -> PyResult<PyFloat> {
        crate::core::float::precision_for_digits(digits)?;
        let midpoint = py
            .detach(|| roots::approximate(&self.value, digits))
            .map_err(PyErrorMapping::into_py_err)?;
        Ok(PyFloat::with_digits(midpoint, Some(digits)))
    }

    fn __float__(&self, py: Python<'_>) -> PyResult<f64> {
        py.detach(|| real_algebraic_to_f64(&self.value))
    }
}

pub(crate) fn real_algebraic_latex(value: &RealAlgebraic) -> String {
    let polynomial = latex(&value.defining_polynomial().to_expr());
    let interval = value.isolating_interval();
    let lower = rational_latex(interval.lower());
    let upper = rational_latex(interval.upper());
    format!(r"\operatorname{{RootOf}}\left({polynomial}, \left({lower}, {upper}\right)\right)")
}

/// Isolate distinct real roots in increasing order for rational or exact real radical coefficients.
#[pyfunction]
fn real_roots(
    py: Python<'_>,
    poly_or_expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
) -> PyResult<Vec<RealRoot>> {
    let variable = PyExpr::coerce_symbol(var)?;
    let roots = if let Ok(poly) = poly_or_expr.cast::<PyPolynomial>() {
        let poly = poly.get();
        let polynomial = py
            .detach(|| {
                let p = poly.as_polynomial();
                roots::check_polynomial_input(p, std::slice::from_ref(&variable))?;
                Ok::<_, symrs::math::solving::equations::SolveError>(p.clone())
            })
            .map_err(PyErrorMapping::into_py_err)?;
        py.detach(|| real_roots_with_multiplicities(&polynomial))
            .map_err(symrs_error)?
    } else {
        let expression = super::coerce_equation(poly_or_expr)?;
        py.detach(|| real_roots_of_algebraic_expression(&expression, &variable))
            .map_err(symrs_error)?
    };
    Ok(roots
        .into_iter()
        .map(|(value, multiplicity)| RealRoot {
            value,
            multiplicity: Some(multiplicity),
        })
        .collect())
}

/// Solve a finite rational polynomial system, preserving the declared coordinate order.
/// Use method='auto' for all distinct points (including nonreduced systems),
/// method='rur' to require a radical ideal, or method='triangular' for the
/// supported triangular subclass.
#[pyfunction]
#[pyo3(signature = (polys, vars, *, method = "auto"))]
fn solve_real_system<'py>(
    py: Python<'py>,
    polys: &Bound<'_, PyAny>,
    vars: &Bound<'_, PyAny>,
    method: &str,
) -> PyResult<Vec<Bound<'py, PyTuple>>> {
    let method = match method {
        "auto" => RealSystemMethod::Auto,
        "rur" => RealSystemMethod::Rur,
        "triangular" => RealSystemMethod::Triangular,
        _ => {
            return Err(PyValueError::new_err(
                "method must be 'auto', 'rur', or 'triangular'",
            ));
        }
    };
    if vars.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "vars must be an iterable of symbols, not a string",
        ));
    }
    let limits = GroebnerLimits::default();
    let mut variables = Vec::new();
    for variable in vars.try_iter()? {
        symrs::check_cancelled().map_err(symrs_error)?;
        if variables.len() >= limits.max_variables {
            return Err(PyValueError::new_err("too many declared variables"));
        }
        variables.push(PyExpr::coerce_symbol(&variable?)?);
    }
    let mut expressions = Vec::new();
    for polynomial in polys.try_iter()? {
        symrs::check_cancelled().map_err(symrs_error)?;
        if expressions.len() >= limits.max_generators {
            return Err(PyValueError::new_err("too many polynomial generators"));
        }
        let item = polynomial?;
        let expr = if let Ok(poly) = item.cast::<PyPolynomial>() {
            let poly = poly.get();
            py.detach(|| poly.as_polynomial().to_expr())
        } else {
            super::coerce_equation(&item)?
        };
        expressions.push(expr);
    }
    let solutions = py
        .detach(|| roots::solve_real_system_exprs(&expressions, &variables, method))
        .map_err(PyErrorMapping::into_py_err)?;
    solutions
        .into_iter()
        .map(|tuple| {
            PyTuple::new(
                py,
                tuple.into_iter().map(|value| RealRoot {
                    value,
                    multiplicity: None,
                }),
            )
        })
        .collect()
}

/// Solve a polynomial expression or a sequence of ascending coefficients.
#[pyfunction]
#[pyo3(signature = (polynomial, var = None, assumptions = None))]
fn _radical_roots(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    var: Option<&Bound<'_, PyAny>>,
    assumptions: Option<&PyAssumptions>,
) -> PyResult<Option<Vec<(PyExpr, usize)>>> {
    if let Some(var) = var {
        let variable = PyExpr::coerce_symbol(var)?;
        let expression = PyExpr::coerce_expr(polynomial)?;
        return py.detach(|| {
            let facts = kernel_assumptions(assumptions, [&expression])?;
            roots::roots_of_expression(&expression, &variable, Some(&facts))
                .map(|roots| roots.map(python_roots))
                .map_err(PyErrorMapping::into_py_err)
        });
    }
    let coefficients = super::coerce_coefficients(polynomial)?;
    py.detach(|| {
        let facts = kernel_assumptions(assumptions, &coefficients)?;
        Ok(symrs::math::radical_roots_with_assumptions(&coefficients, &facts).map(python_roots))
    })
}

fn python_roots(roots: Vec<(symrs::Expr, usize)>) -> Vec<(PyExpr, usize)> {
    roots
        .into_iter()
        .map(|(root, count)| (PyExpr::from_expr(root), count))
        .collect()
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RealRoot>()?;
    module.add_function(wrap_pyfunction!(real_roots, module)?)?;
    module.add_function(wrap_pyfunction!(_radical_roots, module)?)?;
    module.add_function(wrap_pyfunction!(solve_real_system, module)?)?;
    Ok(())
}

pub(crate) fn real_algebraic_to_f64(value: &RealAlgebraic) -> PyResult<f64> {
    roots::real_algebraic_to_f64(value).map_err(PyErrorMapping::into_py_err)
}
