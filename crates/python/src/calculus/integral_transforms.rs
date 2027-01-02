//! Python bindings for distribution constructors and exact integral transforms.

use pyo3::prelude::*;
use symrs::math::integral_transforms::{self, ConvergenceStrip};
use symrs::{Expr, Symbol};

use crate::core::PyExpr;
use crate::core::assumptions::{strip_symbol_declarations, symbol_declarations};
use crate::support::symrs_error;

type MellinImage = (PyExpr, (Option<PyExpr>, Option<PyExpr>));
type StripBounds<'py> = (Option<Bound<'py, PyAny>>, Option<Bound<'py, PyAny>>);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(dirac_delta, module)?)?;
    module.add_function(wrap_pyfunction!(heaviside, module)?)?;
    module.add_function(wrap_pyfunction!(fourier_transform, module)?)?;
    module.add_function(wrap_pyfunction!(inverse_fourier_transform, module)?)?;
    module.add_function(wrap_pyfunction!(mellin_transform, module)?)?;
    module.add_function(wrap_pyfunction!(inverse_mellin_transform, module)?)?;
    module.add_function(wrap_pyfunction!(laplace_transform, module)?)?;
    module.add_function(wrap_pyfunction!(inverse_laplace_transform, module)?)
}

/// Construct the Dirac delta; an exact nonzero rational argument gives zero.
#[pyfunction]
fn dirac_delta(arg: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(PyExpr::from_expr(integral_transforms::dirac_delta(
        PyExpr::coerce_expr(arg)?,
    )))
}

/// Construct the real Heaviside step, with value 1/2 at zero.
#[pyfunction]
fn heaviside(arg: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(PyExpr::from_expr(integral_transforms::heaviside(
        PyExpr::coerce_expr(arg)?,
    )))
}

/// Transform with kernel exp(-2*pi*i*k*x) on the real line, or return None for an unsupported form.
#[pyfunction]
fn fourier_transform(
    expr: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    k: &Bound<'_, PyAny>,
) -> PyResult<Option<PyExpr>> {
    transform(expr, x, k, integral_transforms::fourier_transform)
}

/// Invert the ordinary-frequency Fourier transform, or return None for an unsupported form.
#[pyfunction]
fn inverse_fourier_transform(
    expr: &Bound<'_, PyAny>,
    k: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
) -> PyResult<Option<PyExpr>> {
    transform(expr, k, x, integral_transforms::inverse_fourier_transform)
}

/// Return (image, (lower, upper)) for the Mellin integral on x > 0, or None if unsupported.
/// The bounds describe the open strip lower < Re(s) < upper. None denotes an unbounded endpoint.
#[pyfunction]
fn mellin_transform(
    expr: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    s: &Bound<'_, PyAny>,
) -> PyResult<Option<MellinImage>> {
    let py = expr.py();
    let expr = PyExpr::coerce_expr(expr)?;
    let Some(expr) = transform_input(&expr)? else {
        return Ok(None);
    };
    let x = PyExpr::coerce_symbol(x)?;
    let s = PyExpr::coerce_symbol(s)?;
    Ok(py.detach(|| {
        integral_transforms::mellin_transform(&expr, &x, &s).map(|(image, strip)| {
            (
                PyExpr::from_expr(image),
                (
                    strip.lower_bound().cloned().map(PyExpr::from_expr),
                    strip.upper_bound().cloned().map(PyExpr::from_expr),
                ),
            )
        })
    }))
}

/// Invert a supported Mellin image on its default contour, or on an explicit open strip.
/// The strip takes the same (lower, upper) form as returned by mellin_transform.
/// Raise ValueError for invalid bounds and return None if the inversion cannot be certified.
#[pyfunction]
#[pyo3(signature = (expr, s, x, *, strip=None))]
fn inverse_mellin_transform(
    expr: &Bound<'_, PyAny>,
    s: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    strip: Option<StripBounds<'_>>,
) -> PyResult<Option<PyExpr>> {
    let Some((lower, upper)) = strip else {
        return transform(expr, s, x, integral_transforms::inverse_mellin_transform);
    };
    let lower = lower.as_ref().map(PyExpr::coerce_expr).transpose()?;
    let upper = upper.as_ref().map(PyExpr::coerce_expr).transpose()?;
    let strip = ConvergenceStrip::new(lower, upper)
        .ok_or_else(|| symrs_error("expected a nonempty open Mellin strip with real bounds"))?;
    transform(expr, s, x, |expr, s, x| {
        integral_transforms::inverse_mellin_transform_with_strip(expr, s, x, &strip)
    })
}

/// Compute a one-sided Laplace transform, including affine impulses and causal delays.
/// The result retains its convergence condition; unsupported inputs return None.
#[pyfunction]
fn laplace_transform(
    expr: &Bound<'_, PyAny>,
    time: &Bound<'_, PyAny>,
    frequency: &Bound<'_, PyAny>,
) -> PyResult<Option<PyExpr>> {
    transform(
        expr,
        time,
        frequency,
        integral_transforms::laplace_transform_extended,
    )
}

/// Invert a supported one-sided Laplace transform, or return None if unsupported.
/// The result is defined for nonnegative time.
#[pyfunction]
fn inverse_laplace_transform(
    expr: &Bound<'_, PyAny>,
    frequency: &Bound<'_, PyAny>,
    time: &Bound<'_, PyAny>,
) -> PyResult<Option<PyExpr>> {
    fallible_transform(
        expr,
        frequency,
        time,
        integral_transforms::inverse_laplace_transform_extended,
    )
}

fn transform(
    expr: &Bound<'_, PyAny>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    native: impl FnOnce(&Expr, &Symbol, &Symbol) -> Option<Expr> + Send,
) -> PyResult<Option<PyExpr>> {
    fallible_transform(expr, source, target, |e, s, t| {
        Ok::<_, std::convert::Infallible>(native(e, s, t))
    })
}

fn fallible_transform<E: std::fmt::Display + Send>(
    expr: &Bound<'_, PyAny>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    native: impl FnOnce(&Expr, &Symbol, &Symbol) -> Result<Option<Expr>, E> + Send,
) -> PyResult<Option<PyExpr>> {
    let py = expr.py();
    let expr = PyExpr::coerce_expr(expr)?;
    let Some(expr) = transform_input(&expr)? else {
        return Ok(None);
    };
    let source = PyExpr::coerce_symbol(source)?;
    let target = PyExpr::coerce_symbol(target)?;
    py.detach(|| native(&expr, &source, &target))
        .map(|result| result.map(PyExpr::from_expr))
        .map_err(symrs_error)
}

/// Symbol declarations are Python metadata; transform kernels assume real parameters.
/// A declared non-real parameter is rejected instead of silently treated as real.
fn transform_input(expr: &Expr) -> PyResult<Option<Expr>> {
    let declarations = symbol_declarations(std::iter::once(expr.domain_conditions()))?;
    if declarations
        .values()
        .any(|flags| flags.get("real") == Some(&false))
    {
        return Ok(None);
    }
    Ok(Some(strip_symbol_declarations(expr)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::{DomainCondition, Expr};

    fn declared(value: &Expr, code: i64) -> Expr {
        value
            .clone()
            .with_domain_condition(DomainCondition::predicate(
                "symrs.symbol_assumption",
                [value.clone(), Expr::integer(code)],
            ))
    }

    #[test]
    fn transform_input_strips_symbol_declarations_only() {
        let x = Expr::symbol("x");
        let guard = DomainCondition::NonZero(Expr::add([x.clone(), Expr::integer(1)]));
        let input = declared(&x, 1).with_domain_condition(guard.clone());
        let prepared = transform_input(&input).unwrap().unwrap();
        assert_eq!(prepared.domain_conditions(), std::slice::from_ref(&guard));
    }

    #[test]
    fn transform_input_rejects_declared_nonreal_parameters() {
        let x = Expr::symbol("x");
        assert!(transform_input(&declared(&x, 0)).unwrap().is_none());
    }
}
