//! Multivariate rational diagonals and their exact telescoping certificates.

use pyo3::prelude::*;
use symrs::holonomic::{self, HolonomicError, MultivariateDiagonalCertificate};
use symrs::{Expr, Symbol};

use super::{PyHolonomicFunction, PyHolonomicLimits, rational_function};
use crate::coerce as exact;
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMultivariateDiagonalCertificate>()?;
    module.add_function(wrap_pyfunction!(_diagonal_multivariate, module)?)?;
    module.add_function(wrap_pyfunction!(
        _diagonal_multivariate_certificate,
        module
    )?)
}

/// Extract the series of equal-power coefficients of a rational function regular at the origin.
#[pyfunction]
#[pyo3(signature = (f, variables, *, limits=None))]
fn _diagonal_multivariate(
    py: Python<'_>,
    f: exact::Scalar,
    variables: &Bound<'_, PyAny>,
    limits: Option<&PyHolonomicLimits>,
) -> PyResult<PyHolonomicFunction> {
    let variables = exact::symbols(variables)?;
    let limits = PyHolonomicLimits::native(limits);
    py.detach(|| {
        holonomic::diagonal_multivariate(&rational_function(&f.0)?, &variables, limits)
            .map(PyHolonomicFunction)
            .map_err(symrs_error)
    })
}

/// Certify a rational diagonal, using the last variable as the series parameter t.
#[pyfunction]
#[pyo3(signature = (f, variables, *, limits=None))]
fn _diagonal_multivariate_certificate(
    py: Python<'_>,
    f: exact::Scalar,
    variables: &Bound<'_, PyAny>,
    limits: Option<&PyHolonomicLimits>,
) -> PyResult<PyMultivariateDiagonalCertificate> {
    let variables = exact::symbols(variables)?;
    let limits = PyHolonomicLimits::native(limits);
    py.detach(|| {
        holonomic::diagonal_multivariate_certificate(&rational_function(&f.0)?, &variables, limits)
            .map(PyMultivariateDiagonalCertificate)
            .map_err(symrs_error)
    })
}

/// An exact telescoping identity for a multivariate rational diagonal.
#[pyclass(
    frozen,
    name = "MultivariateDiagonalCertificate",
    module = "symrs.holonomic"
)]
struct PyMultivariateDiagonalCertificate(MultivariateDiagonalCertificate);

#[pymethods]
impl PyMultivariateDiagonalCertificate {
    /// Canonical (power of t, derivative order, Fraction coefficient) triples.
    #[getter]
    fn operator(&self, py: Python<'_>) -> PyResult<Vec<(usize, usize, Py<PyAny>)>> {
        self.0
            .operator()
            .terms()
            .map(|(power, order, coefficient)| {
                Ok((power, order, exact::fraction(py, coefficient)?))
            })
            .collect()
    }

    /// Highest derivative order in the telescoping operator.
    #[getter]
    fn order(&self) -> PyResult<usize> {
        self.0
            .operator()
            .terms()
            .map(|(_, order, _)| order)
            .max()
            .ok_or_else(|| symrs_error(HolonomicError::ZeroOperator))
    }

    /// Nonzero Macaulay terms at the successful pole order, before projection.
    #[getter]
    fn macaulay_entries(&self) -> usize {
        self.0.macaulay_entries()
    }

    /// Rational certificates in the order of the eliminated variables.
    #[getter]
    fn certificates(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| exact::wrap_exprs(self.0.certificates()))
    }

    /// Rational integrand to which the operator applies.
    #[getter]
    fn integrand(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.0.integrand()))
    }

    /// The diagonal series annihilated by the operator.
    #[getter]
    fn function(&self, py: Python<'_>) -> PyHolonomicFunction {
        py.detach(|| PyHolonomicFunction(self.0.function().clone()))
    }

    /// Ordered symbols, ending with the series parameter t.
    #[getter]
    fn variables(&self) -> Vec<PyExpr> {
        exact::wrap_exprs(self.0.variables().iter().cloned().map(Expr::from))
    }

    /// Replay the exact rational telescoping identity.
    fn verify(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.verify())
    }

    fn _repr_html_(&self) -> PyResult<String> {
        let variables = self
            .0
            .variables()
            .iter()
            .map(Symbol::name)
            .collect::<Vec<_>>()
            .join(", ");
        Ok(html::card(
            "Multivariate diagonal certificate",
            "Rational telescoping identity",
            &[
                ("Variables (t last)", variables),
                ("Differential order", self.order()?.to_string()),
                ("Macaulay entries", self.macaulay_entries().to_string()),
                (
                    "Operator terms",
                    self.0.operator().terms().count().to_string(),
                ),
            ],
        ))
    }
}
