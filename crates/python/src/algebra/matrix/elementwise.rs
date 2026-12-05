//! Elementwise symbolic matrix operations.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::traversal::substitute_symbols;
use symrs::{
    Assumptions, Expr, ExprView, RationalFunctionError, SymbolicExprMatrix, SymbolicMatrixError,
    simplify_full,
};

use super::PyMatrix;
use crate::core::PyExpr;
use crate::core::assumptions::{
    PyAssumptions, kernel_assumptions, simplify_conditions_with_assumptions,
};
use crate::support::{simplify_expression, symrs_error};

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
                    .try_map_entries(|entry| Ok(simplify_entry(entry, full, None))),
            )
        })
    }

    /// Runs full cost-guided simplification on every entry.
    #[pyo3(signature = (assumptions = None))]
    fn simplify_full(&self, py: Python<'_>, assumptions: Option<&PyAssumptions>) -> PyResult<Self> {
        let entries: Vec<&Expr> = self.inner.iter_stored().map(|(_, _, e)| e).collect();
        let facts = kernel_assumptions(assumptions, entries)?;
        py.detach(|| {
            Self::from_result(
                self.inner
                    .try_map_entries(|entry| Ok(simplify_entry(entry, true, Some(&facts)))),
            )
        })
    }

    /// Expands products and nonnegative integer powers in every entry.
    fn expand(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| {
            Self::from_result(self.inner.try_map_entries(|entry| {
                Ok(symrs::expand(entry).unwrap_or_else(|_| entry.clone()))
            }))
        })
    }

    /// Factors every polynomial entry over Q.
    fn factor(&self, py: Python<'_>) -> PyResult<Self> {
        let (rows, cols) = self.shape();
        if rows == 0 || cols == 0 {
            return Ok(Self {
                inner: self.inner.clone(),
            });
        }
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                let entry = PyExpr::from_expr(self.inner.entry(r, c).map_err(symrs_error)?);
                let factored = crate::algebra::factor::factor_python(py, &entry, None, None)?;
                row.push(factored.inner);
            }
            out.push(row);
        }
        Self::from_result(SymbolicExprMatrix::from_rows(out))
    }

    /// Cancels common polynomial factors in every entry.
    fn cancel(&self, py: Python<'_>) -> PyResult<Self> {
        let (rows, cols) = self.shape();
        if rows == 0 || cols == 0 {
            return Ok(Self {
                inner: self.inner.clone(),
            });
        }
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                let entry = self.inner.entry(r, c).map_err(symrs_error)?;
                let cancelled = py.detach(|| crate::algebra::rational_ops::cancel(&entry))?;
                row.push(cancelled);
            }
            out.push(row);
        }
        Self::from_result(SymbolicExprMatrix::from_rows(out))
    }

    /// Combines additive terms over a common denominator in every entry.
    fn together(&self, py: Python<'_>) -> PyResult<Self> {
        let (rows, cols) = self.shape();
        if rows == 0 || cols == 0 {
            return Ok(Self {
                inner: self.inner.clone(),
            });
        }
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                let entry = self.inner.entry(r, c).map_err(symrs_error)?;
                let combined = py.detach(|| crate::algebra::rational_ops::together(&entry))?;
                row.push(combined);
            }
            out.push(row);
        }
        Self::from_result(SymbolicExprMatrix::from_rows(out))
    }

    /// Applies a Python callable to every entry (including zeros) and returns a new matrix.
    fn applyfunc(&self, func: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (rows, cols) = self.shape();
        if rows == 0 || cols == 0 {
            return Ok(Self {
                inner: self.inner.clone(),
            });
        }
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                let entry = PyExpr::from_expr(self.inner.entry(r, c).map_err(symrs_error)?);
                let mapped = func.call1((entry,))?;
                row.push(PyExpr::coerce_expr(&mapped)?);
            }
            out.push(row);
        }
        Self::from_result(SymbolicExprMatrix::from_rows(out))
    }

    /// Frobenius norm: `sqrt(sum_ij |M_ij|^2)` (real square sum when no imaginary unit occurs).
    fn norm(&self, py: Python<'_>) -> PyResult<PyExpr> {
        let entries: Vec<&Expr> = self.inner.iter_stored().map(|(_, _, e)| e).collect();
        let facts = kernel_assumptions(None, entries)?;
        py.detach(move || {
            let mut terms = Vec::new();
            for (_, _, entry) in self.inner.iter_stored() {
                let sq = if contains_imaginary_unit(entry) {
                    let conj = symrs::complex_conjugate(entry, Some(&facts));
                    Expr::mul([entry.clone(), conj])
                } else {
                    Expr::pow(entry.clone(), 2).map_err(symrs_error)?
                };
                terms.push(sq);
            }
            let sum = if terms.is_empty() {
                Expr::integer(0)
            } else {
                Expr::add(terms)
            };
            let sum = symrs::simplify_full(&sum, Some(&facts));
            if sum
                .without_conditions()
                .as_rational()
                .is_some_and(num_traits::Zero::is_zero)
            {
                return Ok(PyExpr::from_expr(sum));
            }
            let root = Expr::pow_rational(sum, num_rational::BigRational::new(1.into(), 2.into()))
                .map_err(symrs_error)?;
            let simplified = symrs::simplify_full(&root, Some(&facts));
            Ok(PyExpr::from_expr(simplify_conditions_with_assumptions(
                simplified,
                Some(&facts),
            )))
        })
    }

    /// Vector inner product for row or column vectors of equal length.
    fn dot(&self, py: Python<'_>, other: &Self) -> PyResult<PyExpr> {
        let (r1, c1) = self.shape();
        let (r2, c2) = other.shape();
        let is_vec1 = r1 == 1 || c1 == 1;
        let is_vec2 = r2 == 1 || c2 == 1;
        if !is_vec1 || !is_vec2 {
            return Err(PyValueError::new_err(
                "dot expects two row or column vectors",
            ));
        }
        let len1 = r1 * c1;
        let len2 = r2 * c2;
        if len1 != len2 {
            return Err(PyValueError::new_err(format!(
                "dot vector length mismatch: {len1} vs {len2}"
            )));
        }
        py.detach(|| {
            let mut terms = Vec::with_capacity(len1);
            for idx in 0..len1 {
                let left = self.inner.entry(idx / c1, idx % c1).map_err(symrs_error)?;
                let right = other.inner.entry(idx / c2, idx % c2).map_err(symrs_error)?;
                terms.push(Expr::mul([left, right]));
            }
            Ok(PyExpr::from_expr(if terms.is_empty() {
                Expr::integer(0)
            } else {
                Expr::add(terms)
            }))
        })
    }

    /// Tests whether every entry simplifies to algebraic zero.
    fn is_zero(&self, py: Python<'_>) -> bool {
        let entries: Vec<&Expr> = self.inner.iter_stored().map(|(_, _, e)| e).collect();
        let facts = kernel_assumptions(None, entries).unwrap_or_default();
        py.detach(|| {
            self.inner.iter_stored().all(|(_, _, entry)| {
                if entry
                    .without_conditions()
                    .as_rational()
                    .is_some_and(num_traits::Zero::is_zero)
                {
                    return true;
                }
                if simplify_expression(entry, &facts)
                    .without_conditions()
                    .as_rational()
                    .is_some_and(num_traits::Zero::is_zero)
                {
                    return true;
                }
                simplify_full(entry, Some(&facts))
                    .without_conditions()
                    .as_rational()
                    .is_some_and(num_traits::Zero::is_zero)
            })
        })
    }

    /// Substitutes symbols simultaneously: `subs({x: 2})`, `subs(x, 2)`, or `subs(x=2)`.
    #[pyo3(signature = (mapping_or_old = None, new = None, **kwargs))]
    fn subs(
        &self,
        py: Python<'_>,
        mapping_or_old: Option<&Bound<'_, PyAny>>,
        new: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let replacements = PyExpr::substitution_map_args(mapping_or_old, new, kwargs)?;
        if replacements.is_empty() {
            return Ok(Self {
                inner: self.inner.clone(),
            });
        }
        py.detach(|| {
            Self::from_result(self.inner.try_map_entries(|entry| {
                substitute_symbols(entry, &replacements, PyExpr::rebuild_substituted_function)
                    .map_err(RationalFunctionError::from)
                    .map_err(SymbolicMatrixError::from)
            }))
        })
    }
}

fn simplify_entry(entry: &Expr, full: bool, facts: Option<&Assumptions>) -> Expr {
    let empty = Assumptions::new();
    let facts = facts.unwrap_or(&empty);
    let value = if full {
        let simp = simplify_expression(entry, facts);
        simplify_full(&simp, Some(facts))
    } else {
        simplify_expression(entry, facts)
    };
    simplify_conditions_with_assumptions(
        value.with_conditions(entry.domain_conditions().iter().cloned()),
        Some(facts),
    )
}

fn contains_imaginary_unit(expr: &Expr) -> bool {
    match expr.view() {
        ExprView::Function { function, args } if function.name() == "I" && args.is_empty() => true,
        _ => expr.children().iter().any(contains_imaginary_unit),
    }
}
