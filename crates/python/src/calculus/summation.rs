//! Exact bounded sums and their rational Gosper and recurrence certificates.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::{
    CreativeTelescopingCertificate, CreativeTelescopingError, Expr, ExprView, FiniteSumError,
    GosperCertificate, GosperError, GosperLimits, GosperUnsupported, RationalFunction, SumError,
    Symbol, creative_telescoping_geometric_sum, finite_rational_geometric_sum,
    gosper_antidifference, power_sum_polynomial,
};

use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;

const MAX_SUM_INPUT_NODES: usize = 2_048;
const MAX_SUM_INPUT_DEPTH: usize = 128;
const MAX_INDEX_BITS: u64 = 512;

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
/// the antidifference as well. Term mode supports A(k) * q**k with A in Q(k)
/// and q a positive rational. Rational expressions are reduced algebraically;
/// canceled source-domain restrictions are not part of the certificate.
#[pyfunction]
#[pyo3(signature = (ratio_or_term, k, *, term = false))]
fn gosper_sum(
    ratio_or_term: &Bound<'_, PyAny>,
    k: &Bound<'_, PyAny>,
    term: bool,
) -> PyResult<Option<PyGosperCertificate>> {
    let expression = PyExpr::coerce_expr(ratio_or_term)?;
    let variable = PyExpr::coerce_symbol(k)?;
    k.py().detach(|| {
        let ratio = if term {
            let (rational, geometric) = rational_geometric_term(&expression, &variable)?;
            if rational.is_zero() {
                return Err(PyValueError::new_err(
                    "Gosper term must not be identically zero",
                ));
            }
            let shifted_index = RationalFunction::variable(variable.clone())
                .add(&RationalFunction::one())
                .map_err(symrs_error)?;
            rational
                .substitute(&HashMap::from([(variable.clone(), shifted_index)]))
                .and_then(|shifted| shifted.div(&rational))
                .and_then(|quotient| quotient.mul(&RationalFunction::from_rational(geometric)))
                .map_err(symrs_error)?
        } else {
            bounded_rational(&expression, &variable)?
        };
        match gosper_antidifference(&ratio, &variable) {
            Ok(certificate) => Ok(Some(PyGosperCertificate {
                certificate,
                summand: term.then_some(expression),
            })),
            Err(GosperError::NoRationalAntidifference { .. }) => Ok(None),
            Err(error) => Err(gosper_error(error)),
        }
    })
}

/// Certify an order-two recurrence for sum(ratio**k, k=0..n), for integer n >= 0.
#[pyfunction]
fn creative_telescoping_geometric(
    ratio: &Bound<'_, PyAny>,
) -> PyResult<PyCreativeTelescopingCertificate> {
    let expression = PyExpr::coerce_expr(ratio)?;
    let rational = expression
        .as_rational()
        .filter(|_| expression.domain_conditions().is_empty())
        .ok_or_else(|| PyValueError::new_err("ratio must be an unguarded exact rational"))?;
    check_coefficient_bits(rational_bits(rational), &GosperLimits::default())?;
    let certificate = ratio
        .py()
        .detach(|| creative_telescoping_geometric_sum(rational))
        .map_err(creative_error)?;
    Ok(PyCreativeTelescopingCertificate { certificate })
}

/// Sum an exact expression over (k, lower, upper), with inclusive integer bounds.
///
/// Concrete bounds support rational-geometric terms A(k) * q**k with A in Q(k)
/// and q a positive rational. As in SymPy, descending bounds use Karr's rule:
/// sum(k=lower..upper) = -sum(k=upper+1..lower-1). Rational reduction ignores
/// removable source-domain holes but rejects poles of the reduced summand.
/// With symbolic bounds, only polynomial summands and integer-valued bound
/// symbols are supported; the result is the polynomial extension of the sum.
#[pyfunction]
fn summation(
    expr: &Bound<'_, PyAny>,
    limits: (Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>),
) -> PyResult<PyExpr> {
    let expression = PyExpr::coerce_expr(expr)?;
    let (index, lower, upper) = limits;
    let variable = PyExpr::coerce_symbol(&index)?;
    let lower = PyExpr::coerce_expr(&lower)?;
    let upper = PyExpr::coerce_expr(&upper)?;
    expr.py().detach(|| {
        let lower_integer = summation_bound(&lower)?;
        let upper_integer = summation_bound(&upper)?;
        let value = match (lower_integer, upper_integer) {
            (Some(lower), Some(upper)) => {
                let (rational, geometric) = rational_geometric_term(&expression, &variable)?;
                let result =
                    finite_rational_geometric_sum(&rational, &variable, &geometric, &lower, &upper)
                        .map_err(finite_sum_error)?;
                Expr::from_normalized_rational(result.value().clone())
            }
            _ => symbolic_sum(&expression, &variable, lower, upper)?,
        };
        Ok(PyExpr::from_expr(value))
    })
}

/// Exact evidence for R(k) * U(k+1) - U(k) = 1 in the rational-function field.
#[pyclass(frozen, name = "GosperCertificate", module = "symrs")]
struct PyGosperCertificate {
    certificate: GosperCertificate,
    summand: Option<Expr>,
}

#[pymethods]
impl PyGosperCertificate {
    #[getter]
    fn shift_quotient(&self) -> PyResult<PyExpr> {
        rational_expression(self.certificate.shift_quotient())
    }

    #[getter]
    fn multiplier(&self) -> PyResult<PyExpr> {
        rational_expression(self.certificate.multiplier())
    }

    #[getter]
    fn variable(&self) -> PyExpr {
        PyExpr::from_expr(Expr::symbol(self.certificate.variable().name()))
    }

    #[getter]
    fn polynomial_degree_bound(&self) -> usize {
        self.certificate.polynomial_degree_bound()
    }

    /// The antidifference U(k)*f(k), or None when only the quotient was supplied.
    #[getter]
    fn antidifference(&self) -> PyResult<Option<PyExpr>> {
        self.summand
            .as_ref()
            .map(|summand| {
                let multiplier = self
                    .certificate
                    .multiplier()
                    .to_expr()
                    .map_err(symrs_error)?;
                Ok(PyExpr::from_expr(Expr::mul([multiplier, summand.clone()])))
            })
            .transpose()
    }

    /// Recheck the exact normal form and rational difference identity.
    fn verify(&self, py: Python<'_>) -> bool {
        py.detach(|| self.certificate.verify())
    }

    fn _repr_html_(&self) -> PyResult<String> {
        let variable = symbol_latex(self.certificate.variable().name());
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
        if let Some(antidifference) = self.antidifference()? {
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
                certificate,
                summand: None,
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
        let index = summation_bound(&PyExpr::coerce_expr(n)?)?
            .ok_or_else(|| PyValueError::new_err("recurrence index must be a concrete integer"))?;
        n.py()
            .detach(|| self.certificate.verify_at(&index))
            .map_err(creative_error)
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

fn symbolic_sum(expression: &Expr, k: &Symbol, lower: Expr, upper: Expr) -> PyResult<Expr> {
    let polynomial =
        bounded_rational(expression, k)?
            .to_polynomial()
            .map_err(|error| match error {
                symrs::RationalFunctionError::NotPolynomial => {
                    PyNotImplementedError::new_err("symbolic bounds require a polynomial summand")
                }
                _ => symrs_error(error),
            })?;
    let lower_endpoint = Expr::add([lower, Expr::integer(-1)]);
    let terms = polynomial
        .terms()
        .map(|(exponents, coefficient)| {
            let degree = exponents.first().copied().unwrap_or(0);
            let high = power_sum_polynomial(degree, &upper).map_err(power_sum_error)?;
            let low = power_sum_polynomial(degree, &lower_endpoint).map_err(power_sum_error)?;
            let difference = Expr::add([high, Expr::mul([Expr::integer(-1), low])]);
            Ok(Expr::mul([
                Expr::from_normalized_rational(coefficient.clone()),
                difference,
            ]))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Expr::add(terms))
}

fn summation_bound(expression: &Expr) -> PyResult<Option<BigInt>> {
    if expression.domain_conditions().is_empty() {
        if let Some(value) = expression.as_rational().filter(|value| value.is_integer()) {
            if value.numer().bits() > MAX_INDEX_BITS {
                return Err(PyOverflowError::new_err(
                    "summation index exceeds bit limit",
                ));
            }
            return Ok(Some(value.to_integer()));
        }
        if expression.as_symbol().is_some() {
            return Ok(None);
        }
    }
    Err(PyValueError::new_err(
        "summation bounds must be exact integers or symbols",
    ))
}

fn rational_geometric_term(
    expression: &Expr,
    k: &Symbol,
) -> PyResult<(RationalFunction, BigRational)> {
    let factors = match expression.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expression),
    };
    if factors.len() > MAX_SUM_INPUT_NODES {
        return Err(PyOverflowError::new_err(
            "summation expression exceeds node limit",
        ));
    }
    let limits = GosperLimits::default();
    let mut geometric = BigRational::one();
    let mut rational = Vec::new();
    for factor in factors {
        if let ExprView::Function {
            function,
            args: [base, exponent],
        } = factor.view()
            && function.name() == "real_power"
            && exponent.as_symbol() == Some(k)
            && let Some(base) = base.as_rational()
        {
            if !base.is_positive() {
                return Err(PyNotImplementedError::new_err(
                    "a symbolic real geometric power must have a positive rational base",
                ));
            }
            check_coefficient_bits(rational_bits(base), &limits)?;
            geometric *= base;
            check_coefficient_bits(rational_bits(&geometric), &limits)?;
        } else {
            rational.push(factor.clone());
        }
    }
    Ok((bounded_rational(&Expr::mul(rational), k)?, geometric))
}

fn bounded_rational(expression: &Expr, k: &Symbol) -> PyResult<RationalFunction> {
    let limits = GosperLimits::default();
    // Core summation limits apply after conversion to Q(k). Bound the expanded
    // degree and coefficient size before allowing untrusted expressions to expand.
    let mut nodes_left = MAX_SUM_INPUT_NODES;
    rational_size(expression, k, &limits, MAX_SUM_INPUT_DEPTH, &mut nodes_left)?;
    RationalFunction::from_expr_algebraic(expression).map_err(symrs_error)
}

#[derive(Default)]
struct RationalSize {
    numerator_degree: usize,
    denominator_degree: usize,
    bits: u64,
}

fn rational_size(
    expression: &Expr,
    k: &Symbol,
    limits: &GosperLimits,
    depth: usize,
    nodes_left: &mut usize,
) -> PyResult<RationalSize> {
    if depth == 0 || *nodes_left == 0 {
        return Err(PyOverflowError::new_err(
            "summation expression exceeds traversal limits",
        ));
    }
    *nodes_left -= 1;
    let size = match expression.view() {
        ExprView::Rational(value) => RationalSize {
            bits: rational_bits(value),
            ..Default::default()
        },
        ExprView::Symbol(symbol) if symbol == k => RationalSize {
            numerator_degree: 1,
            bits: 1,
            ..Default::default()
        },
        ExprView::Add(children) | ExprView::Mul(children) => {
            let addition = matches!(expression.view(), ExprView::Add(_));
            let mut size = RationalSize::default();
            for child in children {
                let next = rational_size(child, k, limits, depth - 1, nodes_left)?;
                size.numerator_degree = if addition {
                    (size.numerator_degree + next.denominator_degree)
                        .max(next.numerator_degree + size.denominator_degree)
                } else {
                    size.numerator_degree + next.numerator_degree
                };
                size.denominator_degree += next.denominator_degree;
                size.bits += next.bits + u64::from(addition);
            }
            size
        }
        ExprView::Pow { base, exponent } => {
            let magnitude = exponent
                .abs()
                .to_u32()
                .filter(|n| *n as usize <= limits.max_degree)
                .ok_or_else(|| PyOverflowError::new_err("summation power exceeds degree limit"))?;
            let mut size = rational_size(base, k, limits, depth - 1, nodes_left)?;
            if exponent.is_negative() {
                std::mem::swap(&mut size.numerator_degree, &mut size.denominator_degree);
            }
            size.numerator_degree *= magnitude as usize;
            size.denominator_degree *= magnitude as usize;
            size.bits *= u64::from(magnitude);
            size
        }
        _ => {
            return Err(PyNotImplementedError::new_err(format!(
                "expected a rational expression in {} or a rational-geometric summand",
                k.name(),
            )));
        }
    };
    if size.numerator_degree.max(size.denominator_degree) > limits.max_degree {
        return Err(PyOverflowError::new_err(
            "summation expression exceeds degree limit",
        ));
    }
    check_coefficient_bits(size.bits, limits)?;
    Ok(size)
}

fn rational_bits(value: &BigRational) -> u64 {
    value.numer().bits().saturating_add(value.denom().bits())
}

fn check_coefficient_bits(bits: u64, limits: &GosperLimits) -> PyResult<()> {
    if bits > limits.max_coefficient_bits {
        return Err(PyOverflowError::new_err(
            "summation expression exceeds coefficient bit limit",
        ));
    }
    Ok(())
}

fn rational_expression(value: &RationalFunction) -> PyResult<PyExpr> {
    value.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

fn gosper_error(error: GosperError) -> PyErr {
    match error {
        GosperError::ResourceLimit(_) => PyOverflowError::new_err(error.to_string()),
        GosperError::Unsupported(GosperUnsupported::ZeroShiftQuotient) => symrs_error(error),
        GosperError::Unsupported(_) => PyNotImplementedError::new_err(error.to_string()),
        GosperError::InvalidCertificate => PyRuntimeError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}

fn finite_sum_error(error: FiniteSumError) -> PyErr {
    match error {
        FiniteSumError::ResourceLimit(_) => PyOverflowError::new_err(error.to_string()),
        FiniteSumError::OtherVariable(_) => PyNotImplementedError::new_err(error.to_string()),
        FiniteSumError::InvalidCertificate => PyRuntimeError::new_err(error.to_string()),
        FiniteSumError::Gosper(error) => gosper_error(error),
        _ => symrs_error(error),
    }
}

fn power_sum_error(error: SumError) -> PyErr {
    match error {
        SumError::DegreeLimit { .. } => PyOverflowError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}

fn certificate_error(error: symrs::FiniteSumCertificateError) -> PyErr {
    use symrs::FiniteSumCertificateError as Error;
    match error {
        Error::PowerSum(error) => power_sum_error(error),
        Error::FiniteSum(error) => finite_sum_error(error),
        Error::NoTelescopingClosedForm => PyNotImplementedError::new_err(error.to_string()),
        Error::InvalidPowerSumCertificate | Error::InvalidFiniteDifferenceCertificate => {
            PyRuntimeError::new_err(error.to_string())
        }
        _ => symrs_error(error),
    }
}

fn creative_error(error: CreativeTelescopingError) -> PyErr {
    match error {
        CreativeTelescopingError::InvalidCertificate => PyRuntimeError::new_err(error.to_string()),
        CreativeTelescopingError::FiniteSum(error) => certificate_error(error),
        CreativeTelescopingError::Gosper(error) => gosper_error(error),
        _ => symrs_error(error),
    }
}
