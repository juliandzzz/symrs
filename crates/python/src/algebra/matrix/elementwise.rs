//! Elementwise symbolic matrix operations.

use pyo3::prelude::*;
use symrs::traversal::substitute_symbols;
use symrs::{Assumptions, Expr, RationalFunctionError, SymbolicMatrixError, simplify_full};

use super::PyMatrix;
use crate::core::PyExpr;
use crate::support::simplify_expression;

#[pymethods]
impl PyMatrix {
    fn __eq__(&self, other: &Self) -> bool {
        self.shape() == other.shape()
            && self.inner.stored_entries() == other.inner.stored_entries()
            && self.inner.iter_stored().zip(other.inner.iter_stored()).all(
                |((row, col, left), (other_row, other_col, right))| {
                    (row, col) == (other_row, other_col)
                        && left.without_conditions() == right.without_conditions()
                },
            )
    }

    /// Simplifies entries without removing the matrix source domain.
    #[pyo3(signature = (full = false))]
    fn simplify(&self, py: Python<'_>, full: bool) -> PyResult<Self> {
        py.detach(|| {
            Self::from_result(
                self.inner
                    .try_map_entries(|entry| Ok(simplify_entry(entry, full))),
            )
        })
    }

    /// Tests whether every entry simplifies to algebraic zero.
    fn is_zero(&self, py: Python<'_>) -> bool {
        py.detach(|| {
            self.inner.iter_stored().all(|(_, _, entry)| {
                simplify_entry(entry, true)
                    .as_rational()
                    .is_some_and(num_traits::Zero::is_zero)
            })
        })
    }

    /// Substitutes symbols simultaneously, including in the matrix domain.
    #[pyo3(signature = (mapping_or_old, new = None))]
    fn subs(
        &self,
        py: Python<'_>,
        mapping_or_old: &Bound<'_, PyAny>,
        new: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let replacements = if let Some(new) = new {
            let symbol = PyExpr::coerce_symbol(mapping_or_old)?;
            let value = PyExpr::coerce_expr(new)?;
            std::collections::HashMap::from([(symbol, value)])
        } else {
            PyExpr::substitution_map(mapping_or_old)?
        };
        py.detach(|| {
            Self::from_result(self.inner.try_map_entries(|entry| {
                substitute_symbols(entry, &replacements, PyExpr::rebuild_substituted_function)
                    .map_err(RationalFunctionError::from)
                    .map_err(SymbolicMatrixError::from)
            }))
        })
    }
}

fn simplify_entry(entry: &Expr, full: bool) -> Expr {
    let value = if full {
        simplify_full(entry, None)
    } else {
        simplify_expression(entry, &Assumptions::new())
    };
    value.with_conditions(entry.domain_conditions().iter().cloned())
}
