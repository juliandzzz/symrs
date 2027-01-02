//! Python-facing simplification facades backed by exact kernel transforms.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::math::targeted::{self, NamedConstant};
use symrs::{Assumptions, Expr};

use crate::core::PyExpr;
use crate::core::assumptions::{
    PyAssumptions, integer_proof, kernel_assumptions, preserve_source_conditions,
    simplify_conditions, simplify_conditions_with_assumptions, transform_with_assumptions,
};
use crate::special::project_complex_expression;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(trigsimp, module)?)?;
    module.add_function(wrap_pyfunction!(radsimp, module)?)?;
    module.add_function(wrap_pyfunction!(sqrtdenest, module)?)?;
    module.add_function(wrap_pyfunction!(logcombine, module)?)?;
    module.add_function(wrap_pyfunction!(expand_log, module)?)?;
    module.add_function(wrap_pyfunction!(complex_expand, module)?)?;
    module.add_function(wrap_pyfunction!(combsimp, module)?)?;
    module.add_function(wrap_pyfunction!(cse, module)?)?;
    module.add_function(wrap_pyfunction!(gammasimp, module)?)?;
    module.add_function(wrap_pyfunction!(nsimplify, module)?)?;
    module.add_function(wrap_pyfunction!(powdenest, module)?)?;
    Ok(())
}

fn transformed(expression: &Bound<'_, PyAny>, transform: fn(&Expr) -> Expr) -> PyResult<PyExpr> {
    let source = PyExpr::coerce_expr(expression)?;
    Ok(expression.py().detach(|| {
        PyExpr::from_expr(simplify_conditions(preserve_source_conditions(
            &source,
            transform(&source),
        )))
    }))
}

fn simplified(
    expression: &Bound<'_, PyAny>,
    assumptions: Option<&PyAssumptions>,
    transform: fn(&Expr, Option<&Assumptions>) -> Expr,
) -> PyResult<PyExpr> {
    let source = PyExpr::coerce_expr(expression)?;
    transform_with_assumptions(expression.py(), &source, assumptions, transform)
        .map(PyExpr::from_expr)
}

/// Reduces Pythagorean trigonometric and hyperbolic identities.
#[pyfunction]
fn trigsimp(expression: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    transformed(expression, symrs::simplification::trigsimp)
}

/// Rationalizes denominators made from one or two real square-root terms.
#[pyfunction]
fn radsimp(expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    transformed(expr, symrs::simplification::radsimp)
}

/// Denests principal square roots of `a + b*sqrt(c)` over the exact rationals.
#[pyfunction]
fn sqrtdenest(expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    transformed(expr, symrs::simplification::sqrtdenest)
}

/// Combines real logarithms whose arguments are proved positive.
///
/// `assumptions=None` matches SymPy's non-forcing default: each argument must
/// be proved positive by a declared or supplied fact before it is combined.
#[pyfunction]
#[pyo3(signature = (expr, assumptions = None))]
fn logcombine(expr: &Bound<'_, PyAny>, assumptions: Option<&PyAssumptions>) -> PyResult<PyExpr> {
    let source = PyExpr::coerce_expr(expr)?;
    expr.py().detach(|| {
        let facts = kernel_assumptions(assumptions, [&source])?;
        Ok(PyExpr::from_expr(simplify_conditions_with_assumptions(
            preserve_source_conditions(
                &source,
                symrs::simplification::logcombine(&source, Some(&facts)),
            ),
            Some(&facts),
        )))
    })
}

/// Expands logarithms of positive products and exact rational powers.
#[pyfunction]
#[pyo3(signature = (expr, assumptions = None))]
fn expand_log(expr: &Bound<'_, PyAny>, assumptions: Option<&PyAssumptions>) -> PyResult<PyExpr> {
    simplified(expr, assumptions, symrs::simplification::expand_log)
}

/// Rewrites an expression as `real + I*imaginary` through supported operations.
#[pyfunction]
#[pyo3(signature = (expr, assumptions = None))]
fn complex_expand(
    expr: &Bound<'_, PyAny>,
    assumptions: Option<&PyAssumptions>,
) -> PyResult<PyExpr> {
    project_complex_expression(expr, assumptions, symrs::simplification::complex_expand)
}

/// Simplifies factorials, Gamma products/quotients, and exact binomial identities.
#[pyfunction]
fn combsimp(expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let source = PyExpr::coerce_expr(expr)?;
    let is_integer = integer_proof(&source)?;
    Ok(expr.py().detach(|| {
        let result = targeted::combsimp_with_integer_proof(&source, is_integer);
        PyExpr::from_expr(simplify_conditions(preserve_source_conditions(
            &source, result,
        )))
    }))
}

/// Simplifies Gamma values, shifts, and reflection/duplication identities.
#[pyfunction]
fn gammasimp(expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    transformed(expr, targeted::gammasimp)
}

/// Denests powers on the real branch. With `force`, inferred positivity becomes a guard.
#[pyfunction]
#[pyo3(signature = (expr, assumptions = None, *, force = false))]
fn powdenest(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    assumptions: Option<&PyAssumptions>,
    force: bool,
) -> PyResult<PyExpr> {
    let source = PyExpr::coerce_expr(expr)?;
    let facts = kernel_assumptions(assumptions, [&source])?;
    py.detach(|| {
        let result = targeted::powdenest(&source, &facts, force);
        if result == source {
            return Ok(PyExpr::from_expr(result));
        }
        Ok(PyExpr::from_expr(simplify_conditions_with_assumptions(
            preserve_source_conditions(&source, result),
            Some(&facts),
        )))
    })
}

type CseResult = (Vec<(PyExpr, PyExpr)>, Vec<PyExpr>);

/// Returns ordered `(symbol, expression)` bindings and reduced expressions.
/// Each binding can refer only to earlier bindings; generated symbols are fresh.
#[pyfunction]
#[pyo3(signature = (expressions, prefix = "x"))]
fn cse(py: Python<'_>, expressions: &Bound<'_, PyAny>, prefix: &str) -> PyResult<CseResult> {
    let expressions = expressions
        .try_iter()?
        .map(|value| PyExpr::coerce_expr(&value?))
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(|| {
        let (bindings, reduced) = targeted::cse_exprs(&expressions, prefix);
        Ok((
            bindings
                .into_iter()
                .map(|(symbol, value)| {
                    (
                        PyExpr::from_expr(Expr::symbol(symbol.name())),
                        PyExpr::from_expr(value),
                    )
                })
                .collect(),
            reduced.into_iter().map(PyExpr::from_expr).collect(),
        ))
    })
}

/// Recognizes an exact rational or rational linear combination within an absolute tolerance.
///
/// Supported constant names are `pi`, `e`, `sqrt2`, `sqrt3`, `sqrt5`, `ln2`,
/// and `pi_squared`. The constant 1 is always included. Returns `None` if
/// bounded recognition finds no candidate.
#[pyfunction]
#[pyo3(signature = (value, constants = None, tolerance = 1e-12))]
fn nsimplify(
    py: Python<'_>,
    value: f64,
    constants: Option<&Bound<'_, PyAny>>,
    tolerance: f64,
) -> PyResult<Option<PyExpr>> {
    if !value.is_finite() {
        return Err(PyValueError::new_err("value must be finite"));
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(PyValueError::new_err(
            "tolerance must be finite and positive",
        ));
    }
    let constants = match constants {
        Some(names) => names
            .try_iter()?
            .map(|name| named_constant(&name?.extract::<String>()?))
            .collect::<PyResult<Vec<_>>>()?,
        None => Vec::new(),
    };
    Ok(py.detach(|| targeted::nsimplify(value, tolerance, &constants).map(PyExpr::from_expr)))
}

fn named_constant(name: &str) -> PyResult<NamedConstant> {
    Ok(match name {
        "pi" => NamedConstant::Pi,
        "e" => NamedConstant::E,
        "sqrt2" => NamedConstant::Sqrt2,
        "sqrt3" => NamedConstant::Sqrt3,
        "sqrt5" => NamedConstant::Sqrt5,
        "ln2" => NamedConstant::Ln2,
        "pi_squared" => NamedConstant::PiSquared,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported named constant {name:?}"
            )));
        }
    })
}
