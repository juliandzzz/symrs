//! Python-facing factorization entrypoint over Q or an algebraic extension.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::math::simplify::polynomial::factor_mod_prime;

use crate::algebra::extension::{PyAlgebraicExtension, factor_over_fields};
use crate::algebra::poly::factor_with_variable;
use crate::core::PyExpr;
use crate::support::PyErrorMapping;

/// Factors a polynomial expression, optionally over an algebraic extension.
///
/// `variable` selects a univariate polynomial; `extension` accepts one or more generators.
pub(crate) fn factor_python(
    py: Python<'_>,
    expression: &PyExpr,
    variable: Option<&Bound<'_, PyAny>>,
    extension: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let variable = variable.map(PyExpr::coerce_symbol).transpose()?;
    if let Some(extension) = extension {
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
        let fields = PyAlgebraicExtension::extract_fields(extension)?;
        return factor_over_fields(py, &expression.inner, &fields).map(PyExpr::from_expr);
    }
    py.detach(|| factor_with_variable(&expression.inner, variable.as_ref()))
        .map(PyExpr::from_expr)
}

#[pyfunction]
#[pyo3(signature = (expression, variable, modulus))]
pub(super) fn _factor_mod_prime(
    py: Python<'_>,
    expression: &PyExpr,
    variable: Option<&Bound<'_, PyAny>>,
    modulus: u64,
) -> PyResult<PyExpr> {
    let variable = variable.map(PyExpr::coerce_symbol).transpose()?;
    let expression = &expression.inner;
    py.detach(|| factor_mod_prime(expression, variable.as_ref(), modulus))
        .map(PyExpr::from_expr)
        .map_err(PyErrorMapping::into_py_err)
}
