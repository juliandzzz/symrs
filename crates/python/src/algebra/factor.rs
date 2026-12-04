//! Python-facing factorization entrypoint over Q or an algebraic extension.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::algebra::extension::factor_expression_with_extensions;
use crate::algebra::poly::factor_with_variable;
use crate::core::PyExpr;

/// Factors a polynomial expression, optionally over an algebraic extension.
///
/// `variable` is validated against the expression; `extension` accepts the
/// same values as `factor_with_extensions`.
pub(crate) fn factor_python(
    py: Python<'_>,
    expression: &PyExpr,
    variable: Option<&Bound<'_, PyAny>>,
    extension: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let variable = variable.map(PyExpr::coerce_symbol).transpose()?;
    if extension.is_some() {
        if let Some(selected) = &variable
            && expression
                .inner
                .free_symbols_iter()
                .any(|symbol| symbol != selected)
        {
            return Err(PyValueError::new_err(format!(
                "factor expects a polynomial in {}",
                selected.name()
            )));
        }
        let factored = factor_expression_with_extensions(py, &expression.inner, extension)?;
        return Ok(PyExpr::from_expr(factored));
    }
    Ok(PyExpr::from_expr(factor_with_variable(
        &expression.inner,
        variable.as_ref(),
    )?))
}
