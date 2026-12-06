//! Exact finite q-products, q-Gosper antidifferences, and q-Zeilberger telescopers.

use pyo3::exceptions::{PyOverflowError, PyRuntimeError};
use pyo3::prelude::*;
use symrs::q_hypergeom::{
    self, QGosperCertificate, QHypergeometricError, QHypergeometricLimits, QZeilbergerCertificate,
};

use super::{rational_expression, rational_function};
use crate::coerce as exact;
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyQGosperCertificate>()?;
    module.add_class::<PyQZeilbergerCertificate>()?;
    module.add_function(wrap_pyfunction!(q_pochhammer, module)?)?;
    module.add_function(wrap_pyfunction!(q_factorial, module)?)?;
    module.add_function(wrap_pyfunction!(q_binomial, module)?)?;
    module.add_function(wrap_pyfunction!(q_gosper, module)?)?;
    module.add_function(wrap_pyfunction!(q_zeilberger, module)?)
}

/// An exact q-Gosper antidifference, expressed as a rational multiple of the summand.
#[pyclass(frozen, name = "QGosperCertificate", module = "symrs.holonomic")]
struct PyQGosperCertificate(QGosperCertificate);

#[pymethods]
impl PyQGosperCertificate {
    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let multiplier = self.multiplier(py)?.inner.to_string();
        Ok(html::card(
            "q-Gosper certificate",
            "Rational antidifference",
            &[("Multiplier", multiplier)],
        ))
    }

    /// The rational multiplier R(q, K), where K = q**k.
    #[getter]
    fn multiplier(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expression(self.0.multiplier()))
    }

    /// Verify ratio(q, K) * R(q, q*K) - R(q, K) = 1 exactly.
    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify()).map_err(q_error)
    }
}

/// A q-Zeilberger telescoper and its exact discrete flux multiplier.
#[pyclass(frozen, name = "QZeilbergerCertificate", module = "symrs.holonomic")]
struct PyQZeilbergerCertificate(QZeilbergerCertificate);

#[pymethods]
impl PyQZeilbergerCertificate {
    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let coefficients = self
            .coefficients(py)?
            .iter()
            .map(|coefficient| coefficient.inner.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let multiplier = self.multiplier(py)?.inner.to_string();
        Ok(html::card(
            "q-Zeilberger certificate",
            "Telescoper and discrete flux",
            &[
                ("Forward-shift coefficients", coefficients),
                ("Flux multiplier", multiplier),
            ],
        ))
    }

    /// The coefficients in q and N = q**n, in forward shift order.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.coefficients().map(rational_expression).collect())
    }

    /// For summand F(n, k), the certificate flux is R(q, N, K) * F(n, k).
    #[getter]
    fn multiplier(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expression(self.0.multiplier()))
    }

    /// Verify the telescoping identity exactly, without assuming vanishing boundary terms.
    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify()).map_err(q_error)
    }
}

/// Return the finite q-Pochhammer product (a; q)_n.
#[pyfunction]
fn q_pochhammer(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    n: usize,
) -> PyResult<PyExpr> {
    let a = exact::expr(a)?;
    let q = PyExpr::coerce_symbol(q)?;
    py.detach(|| {
        let value = q_hypergeom::q_pochhammer(
            &rational_function(&a)?,
            &q,
            n,
            QHypergeometricLimits::default(),
        )
        .map_err(q_error)?;
        rational_expression(&value)
    })
}

/// Return the product of q-integers [1]_q through [n]_q.
#[pyfunction]
fn q_factorial(py: Python<'_>, n: usize, q: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let q = PyExpr::coerce_symbol(q)?;
    py.detach(|| {
        let value =
            q_hypergeom::q_factorial(n, &q, QHypergeometricLimits::default()).map_err(q_error)?;
        rational_expression(&value)
    })
}

/// Return the Gaussian binomial [n choose k]_q.
#[pyfunction]
fn q_binomial(py: Python<'_>, n: usize, k: usize, q: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let q = PyExpr::coerce_symbol(q)?;
    py.detach(|| {
        let value =
            q_hypergeom::q_binomial(n, k, &q, QHypergeometricLimits::default()).map_err(q_error)?;
        rational_expression(&value)
    })
}

/// Certify a rational antidifference from the forward k-shift quotient.
#[pyfunction]
fn q_gosper(
    py: Python<'_>,
    ratio: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    k: &Bound<'_, PyAny>,
) -> PyResult<Option<PyQGosperCertificate>> {
    let ratio = exact::expr(ratio)?;
    let q = PyExpr::coerce_symbol(q)?;
    let k = PyExpr::coerce_symbol(k)?;
    py.detach(|| {
        match q_hypergeom::q_gosper(
            &rational_function(&ratio)?,
            &q,
            &k,
            QHypergeometricLimits::default(),
        ) {
            Ok(value) => Ok(Some(PyQGosperCertificate(value))),
            Err(QHypergeometricError::NoRationalAntidifference) => Ok(None),
            Err(error) => Err(q_error(error)),
        }
    })
}

/// Certify a telescoper from the forward n- and k-shift quotients.
#[pyfunction]
fn q_zeilberger(
    py: Python<'_>,
    n_ratio: &Bound<'_, PyAny>,
    k_ratio: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
    k: &Bound<'_, PyAny>,
) -> PyResult<PyQZeilbergerCertificate> {
    let n_ratio = exact::expr(n_ratio)?;
    let k_ratio = exact::expr(k_ratio)?;
    let q = PyExpr::coerce_symbol(q)?;
    let n = PyExpr::coerce_symbol(n)?;
    let k = PyExpr::coerce_symbol(k)?;
    py.detach(|| {
        q_hypergeom::q_zeilberger(
            &rational_function(&n_ratio)?,
            &rational_function(&k_ratio)?,
            &q,
            &n,
            &k,
            QHypergeometricLimits::default(),
        )
        .map(PyQZeilbergerCertificate)
        .map_err(q_error)
    })
}

fn q_error(error: QHypergeometricError) -> PyErr {
    match error {
        QHypergeometricError::ResourceLimit { .. }
        | QHypergeometricError::TelescoperOrderLimit(_) => {
            PyOverflowError::new_err(error.to_string())
        }
        QHypergeometricError::InvalidCertificate => PyRuntimeError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}
