//! Exact bounded sums and their rational Gosper and recurrence certificates.

use num_bigint::BigInt;

use pyo3::prelude::*;
use pyo3::types::{PyModule, PyString};

use symrs::math::CreativeTelescopingCertificate;
use symrs::math::exact_sums::{self, GosperInput, GosperSum, SumInputLimits, SummationBound};
use symrs::{Expr, RationalFunction};

use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex, symbol_latex};
use crate::display::html;
use crate::support::{PyErrorMapping, symrs_error};

const INPUT_LIMITS: SumInputLimits = SumInputLimits::unbounded()
    .with_max_nodes(2_048)
    .with_max_depth(128)
    .with_max_index_bits(512);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyGosperCertificate>()?;
    module.add_class::<PyCreativeTelescopingCertificate>()?;
    module.add_function(wrap_pyfunction!(gosper_sum, module)?)?;
    module.add_function(wrap_pyfunction!(creative_telescoping_geometric, module)?)?;
    module.add_function(wrap_pyfunction!(summation, module)?)?;
    Ok(())
}

/// Find a rational Gosper multiplier, or None if none exists.
///
/// By default the first argument is the shift quotient R(k) = f(k+1)/f(k).
/// For example, gosper_sum(2, k) gives the multiplier for a geometric term.
/// Use gosper_sum(k**2, k, term=True) to pass the summand itself and obtain
/// the antidifference as well. Term mode accepts any hypergeometric term
/// built from rational, geometric, and gamma factors. Rational expressions
/// are reduced algebraically; canceled source-domain restrictions are not
/// part of the certificate.
#[pyfunction]
#[pyo3(signature = (ratio_or_term, k, *, term = false))]
fn gosper_sum(
    ratio_or_term: &Bound<'_, PyAny>,
    k: &Bound<'_, PyAny>,
    term: bool,
) -> PyResult<Option<PyGosperCertificate>> {
    let expression = PyExpr::coerce_expr(ratio_or_term)?;
    let variable = PyExpr::coerce_symbol(k)?;
    let input = if term {
        GosperInput::Term(expression)
    } else {
        GosperInput::ShiftQuotient(expression)
    };
    k.py()
        .detach(|| exact_sums::gosper_sum(input, &variable, INPUT_LIMITS))
        .map(|sum| sum.map(|sum| PyGosperCertificate { sum }))
        .map_err(PyErrorMapping::into_py_err)
}

/// Certify an order-two recurrence for sum(ratio**k, k=0..n), for integer n >= 0.
#[pyfunction]
fn creative_telescoping_geometric(
    ratio: &Bound<'_, PyAny>,
) -> PyResult<PyCreativeTelescopingCertificate> {
    let expression = PyExpr::coerce_expr(ratio)?;
    ratio
        .py()
        .detach(|| exact_sums::geometric_recurrence(&expression))
        .map(|certificate| PyCreativeTelescopingCertificate { certificate })
        .map_err(PyErrorMapping::into_py_err)
}

/// Sum an exact expression over (k, lower, upper), with inclusive integer bounds.
///
/// Concrete bounds support rational-geometric terms A(k) * q**k with A in Q(k)
/// and q a positive rational. As in SymPy, descending bounds use Karr's rule:
/// sum(k=lower..upper) = -sum(k=upper+1..lower-1). Rational reduction ignores
/// removable source-domain holes but rejects poles of the reduced summand.
/// With symbolic bounds, polynomial summands and rational summands with a
/// rational Gosper antidifference are supported; the result is the exact
/// extension at the endpoints. A positive infinity upper bound evaluates a
/// convergent p-series with lower bound one.
#[pyfunction]
fn summation(
    expr: &Bound<'_, PyAny>,
    limits: (Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>),
) -> PyResult<PyExpr> {
    let expression = PyExpr::coerce_expr(expr)?;
    let (index, lower, upper) = limits;
    let variable = PyExpr::coerce_symbol(&index)?;
    let lower = coerce_bound(&lower)?;
    let upper = coerce_bound(&upper)?;
    expr.py()
        .detach(|| exact_sums::summation(&expression, &variable, lower, upper, INPUT_LIMITS))
        .map(PyExpr::from_expr)
        .map_err(PyErrorMapping::into_py_err)
}

/// Exact evidence for R(k) * U(k+1) - U(k) = 1 in the rational-function field.
#[pyclass(frozen, name = "GosperCertificate", module = "symrs")]
struct PyGosperCertificate {
    sum: GosperSum,
}

#[pymethods]
impl PyGosperCertificate {
    #[getter]
    fn shift_quotient(&self) -> PyResult<PyExpr> {
        rational_expression(self.sum.certificate().shift_quotient())
    }

    #[getter]
    fn multiplier(&self) -> PyResult<PyExpr> {
        rational_expression(self.sum.certificate().multiplier())
    }

    #[getter]
    fn variable(&self) -> PyExpr {
        PyExpr::from_expr(Expr::symbol(self.sum.certificate().variable().name()))
    }

    #[getter]
    fn polynomial_degree_bound(&self) -> usize {
        self.sum.certificate().polynomial_degree_bound()
    }

    /// The antidifference U(k)*f(k), or None when only the quotient was supplied.
    #[getter]
    fn antidifference(&self, py: Python<'_>) -> PyResult<Option<PyExpr>> {
        py.detach(|| self.sum.antidifference())
            .map(|value| value.map(PyExpr::from_expr))
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Recheck the exact normal form and rational difference identity.
    fn verify(&self, py: Python<'_>) -> bool {
        py.detach(|| self.sum.certificate().verify())
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let variable = symbol_latex(self.sum.certificate().variable().name());
        let identity = inline_math(&format!("R({variable})U({variable}+1)-U({variable})=1"));
        let mut rows = vec![
            (
                "Shift quotient",
                inline_math(&latex(&self.shift_quotient()?.inner)),
            ),
            ("Multiplier", inline_math(&latex(&self.multiplier()?.inner))),
            (
                "Polynomial degree bound",
                self.polynomial_degree_bound().to_string(),
            ),
        ];
        if let Some(antidifference) = self.antidifference(py)? {
            rows.push(("Antidifference", inline_math(&latex(&antidifference.inner))));
        }
        Ok(html::card("Gosper certificate", &identity, &rows))
    }
}

/// Exact recurrence and summand certificate for a bounded geometric series.
#[pyclass(frozen, name = "CreativeTelescopingCertificate", module = "symrs")]
struct PyCreativeTelescopingCertificate {
    certificate: CreativeTelescopingCertificate,
}

#[pymethods]
impl PyCreativeTelescopingCertificate {
    #[getter]
    fn geometric_ratio(&self) -> PyExpr {
        PyExpr::from_expr(Expr::from_normalized_rational(
            self.certificate.geometric_ratio().clone(),
        ))
    }

    /// Coefficients of S(n), S(n+1), S(n+2), in that order.
    #[getter]
    fn recurrence_coefficients(&self) -> (PyExpr, PyExpr, PyExpr) {
        let [a, b, c] = self
            .certificate
            .recurrence_coefficients()
            .each_ref()
            .map(|value| PyExpr::from_expr(Expr::from_normalized_rational(value.clone())));
        (a, b, c)
    }

    #[getter]
    fn first_valid_index(&self) -> BigInt {
        self.certificate.first_valid_index()
    }

    #[getter]
    fn gosper_certificate(&self) -> Option<PyGosperCertificate> {
        self.certificate
            .gosper_certificate()
            .cloned()
            .map(|certificate| PyGosperCertificate {
                sum: certificate.into(),
            })
    }

    #[getter]
    fn polynomial_antidifference(&self) -> PyResult<Option<PyExpr>> {
        self.certificate
            .polynomial_antidifference()
            .map(rational_expression)
            .transpose()
    }

    /// Recheck the symbolic recurrence identity and its summand certificate.
    fn verify(&self, py: Python<'_>) -> bool {
        py.detach(|| self.certificate.verify())
    }

    /// Recheck the recurrence at a concrete nonnegative integer starting index.
    fn verify_at(&self, n: &Bound<'_, PyAny>) -> PyResult<bool> {
        let index = PyExpr::coerce_expr(n)?;
        n.py()
            .detach(|| exact_sums::verify_recurrence_at(&self.certificate, &index, INPUT_LIMITS))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn _repr_html_(&self) -> PyResult<String> {
        let [a, b, c] = self.certificate.recurrence_coefficients();
        let mut rows = vec![
            (
                "Geometric ratio",
                inline_math(&rational_latex(self.certificate.geometric_ratio())),
            ),
            ("First valid index", self.first_valid_index().to_string()),
            ("Coefficient of S(n)", inline_math(&rational_latex(a))),
            ("Coefficient of S(n+1)", inline_math(&rational_latex(b))),
            ("Coefficient of S(n+2)", inline_math(&rational_latex(c))),
        ];
        if let Some(antidifference) = self.polynomial_antidifference()? {
            rows.push((
                "Polynomial antidifference",
                inline_math(&latex(&antidifference.inner)),
            ));
        }
        Ok(html::card(
            "Creative telescoping certificate",
            "Homogeneous recurrence for a finite geometric sum",
            &rows,
        ))
    }
}

fn coerce_bound(value: &Bound<'_, PyAny>) -> PyResult<SummationBound> {
    if let Ok(text) = value.cast::<PyString>() {
        match text.extract::<String>()?.as_str() {
            "oo" | "+oo" | "inf" | "+inf" | "infinity" | "+infinity" => {
                return Ok(SummationBound::PositiveInfinity);
            }
            "-oo" | "-inf" | "-infinity" => return Ok(SummationBound::NegativeInfinity),
            _ => {}
        }
    }
    if let Ok(negative) = value.getattr("negative")
        && let Ok(negative) = negative.extract::<bool>()
    {
        return Ok(if negative {
            SummationBound::NegativeInfinity
        } else {
            SummationBound::PositiveInfinity
        });
    }
    PyExpr::coerce_expr(value).map(SummationBound::Finite)
}

fn rational_expression(value: &RationalFunction) -> PyResult<PyExpr> {
    value.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}
