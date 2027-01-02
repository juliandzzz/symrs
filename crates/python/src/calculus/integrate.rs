//! Python access to definite integrals and Liouvillian integration decisions.

use pyo3::prelude::*;
use pyo3::types::PyString;
use rayon::prelude::*;
use symrs::math::risch::{RischOutcome, integrate_liouvillian};
use symrs::math::{DefiniteIntegralBound, cert, integrate_interval};
use symrs::{ActiveCancellation, Expr, Symbol};

use super::risch::PyRischResult;
use crate::coerce::{Scalar, Variable};
use crate::core::PyExpr;
use crate::support::{PyErrorMapping, cancel, symrs_error};

const PARALLEL_MIN_ITEMS: usize = 8;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(integrate_by_parts, module)?)?;
    module.add_function(wrap_pyfunction!(substitute_integral, module)?)?;
    module.add_function(wrap_pyfunction!(_definite_integrate, module)?)?;
    module.add_function(wrap_pyfunction!(batch_integrate, module)?)
}

/// A non-elementarity certificate does not rule out a special-function primitive.
pub(crate) fn primitive(expr: &Expr, var: &Symbol) -> PyResult<Expr> {
    use cert::ObstructionWitness::{NonElementary, Unsupported};
    match cert::integrate_formal(expr, var) {
        Ok(value) => Ok(value.into_expression()),
        Err(error @ (NonElementary { .. } | Unsupported(_))) => {
            match integrate_liouvillian(expr, var).map_err(symrs_error)? {
                RischOutcome::Special(value) | RischOutcome::Elementary(value) => Ok(value),
                _ => Err(symrs_error(error)),
            }
        }
        Err(error) => Err(symrs_error(error)),
    }
}

/// Certify the local identity ∫u dv = uv − ∫v du, with dv given as a derivative.
#[pyfunction]
fn integrate_by_parts(py: Python<'_>, u: Scalar, dv: Scalar, var: Variable) -> PyResult<PyExpr> {
    py.detach(|| cert::integrate_by_parts(&u.0, &dv.0, &var.0))
        .map(|primitive| PyExpr::from_expr(primitive.into_expression()))
        .map_err(symrs_error)
}

/// Integrate after a change of variable, returning a certified primitive in the original variable.
#[pyfunction]
fn substitute_integral(
    py: Python<'_>,
    integrand: Scalar,
    var: Variable,
    u_expr: Scalar,
    u_sym: Variable,
) -> PyResult<PyExpr> {
    py.detach(|| cert::substitute_integral(&integrand.0, &var.0, &u_expr.0, &u_sym.0))
        .map(|primitive| PyExpr::from_expr(primitive.into_expression()))
        .map_err(symrs_error)
}

/// Integrate exactly over supported real bounds, including signed infinities.
#[pyfunction]
fn _definite_integrate(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let py = expr.py();
    let (expr, variable) = PyExpr::bind_variable(&PyExpr::coerce_expr(expr)?, var)?;
    let lower = IntegrationBound::coerce(lower)?;
    let upper = IntegrationBound::coerce(upper)?;
    py.detach(|| integrate_interval(&expr, &variable, lower.as_bound(), upper.as_bound()))
        .map(PyExpr::from_expr)
        .map_err(PyErrorMapping::into_py_err)
}

/// Integrate against one variable and return Risch decisions in input order.
#[pyfunction]
fn batch_integrate(
    expressions: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
) -> PyResult<Vec<PyRischResult>> {
    let (values, var) = batch_inputs(expressions, var)?;
    let integrate = |expr: &Expr| integrate_liouvillian(expr, &var).map(PyRischResult);
    if values.len() < PARALLEL_MIN_ITEMS {
        return expressions
            .py()
            .detach(|| values.iter().map(integrate).collect::<Result<_, _>>())
            .map_err(symrs_error);
    }
    cancel::run_detach(expressions.py(), || {
        let active = ActiveCancellation::snapshot();
        values
            .par_iter()
            .map(|expr| active.enter(|| integrate(expr)))
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<_, _>>()
            .map_err(symrs_error)
    })
}

fn batch_inputs(
    expressions: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Expr>, Symbol)> {
    let (symbol, conditions) = PyExpr::coerce_symbol_with_conditions(variable)?;
    let values = expressions
        .try_iter()?
        .map(|value| {
            let expr = PyExpr::coerce_expr(&value?)?;
            Ok(expr.with_conditions(conditions.iter().cloned()))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((values, symbol))
}

enum IntegrationBound {
    Finite(Expr),
    PositiveInfinity,
    NegativeInfinity,
}

impl IntegrationBound {
    fn coerce(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(value) = value.cast::<PyString>() {
            match value.extract::<String>()?.as_str() {
                "oo" => return Ok(Self::PositiveInfinity),
                "-oo" => return Ok(Self::NegativeInfinity),
                _ => {}
            }
        }
        PyExpr::coerce_expr(value).map(Self::Finite)
    }

    fn as_bound(&self) -> DefiniteIntegralBound<'_> {
        match self {
            Self::Finite(value) => DefiniteIntegralBound::Finite(value),
            Self::PositiveInfinity => DefiniteIntegralBound::PositiveInfinity,
            Self::NegativeInfinity => DefiniteIntegralBound::NegativeInfinity,
        }
    }
}
