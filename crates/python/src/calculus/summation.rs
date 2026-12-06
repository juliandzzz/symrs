//! Exact bounded sums and their rational Gosper and recurrence certificates.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyString};
use symrs::holonomic::{HolonomicLimits, HypergeometricTermError, hypergeometric_shift_quotient};
use symrs::math::real_power;
use symrs::{
    CreativeTelescopingCertificate, CreativeTelescopingError, DomainCondition, Expr, ExprView,
    FiniteSumError, FiniteSumLimits, GosperCertificate, GosperError, GosperLimits,
    GosperUnsupported, Polynomial, REAL_NONNEGATIVE_DOMAIN_PREDICATE, RationalFunction,
    SpecialFunctionRequest, SumError, Symbol, UniPolynomial, creative_telescoping_geometric_sum,
    finite_rational_geometric_sum, gosper_antidifference, normalize_special_function,
    power_sum_polynomial, substitute,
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
    k.py().detach(|| {
        let ratio = if term {
            hypergeometric_shift_quotient(&expression, &variable, HolonomicLimits::default())
                .map_err(hypergeometric_error)?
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
    let lower = SummationBound::coerce(&lower)?;
    let upper = SummationBound::coerce(&upper)?;
    expr.py().detach(|| {
        let value = match (lower, upper) {
            (SummationBound::Finite(lower), SummationBound::Finite(upper)) => {
                let lower_integer = summation_bound(&lower)?;
                let upper_integer = summation_bound(&upper)?;
                match (lower_integer, upper_integer) {
                    (Some(lower), Some(upper)) => {
                        let (rational, geometric) =
                            rational_geometric_term(&expression, &variable)?;
                        let result = finite_rational_geometric_sum(
                            &rational,
                            &variable,
                            &geometric,
                            &lower,
                            &upper,
                        )
                        .map_err(finite_sum_error)?;
                        Expr::from_normalized_rational(result.value().clone())
                    }
                    _ => symbolic_sum(&expression, &variable, lower, upper)?,
                }
            }
            (SummationBound::Finite(lower), SummationBound::PositiveInfinity) => {
                infinite_sum(&expression, &variable, &lower)?
            }
            _ => {
                return Err(PyNotImplementedError::new_err(
                    "infinite summation requires a finite lower bound and positive infinity as the upper bound",
                ));
            }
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

/// A summation endpoint: an exact finite expression or a signed infinity.
enum SummationBound {
    Finite(Expr),
    PositiveInfinity,
    NegativeInfinity,
}

impl SummationBound {
    fn coerce(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(text) = value.cast::<PyString>() {
            match text.extract::<String>()?.as_str() {
                "oo" | "+oo" | "inf" | "+inf" | "infinity" | "+infinity" => {
                    return Ok(Self::PositiveInfinity);
                }
                "-oo" | "-inf" | "-infinity" => return Ok(Self::NegativeInfinity),
                _ => {}
            }
        }
        if let Ok(negative) = value.getattr("negative")
            && let Ok(negative) = negative.extract::<bool>()
        {
            return Ok(if negative {
                Self::NegativeInfinity
            } else {
                Self::PositiveInfinity
            });
        }
        PyExpr::coerce_expr(value).map(Self::Finite)
    }
}

fn symbolic_sum(expression: &Expr, k: &Symbol, lower: Expr, upper: Expr) -> PyResult<Expr> {
    let (rational, geometric) = rational_geometric_term(expression, k)?;
    if geometric.is_one()
        && let Ok(polynomial) = rational.to_polynomial()
    {
        return polynomial_symbolic_sum(&polynomial, lower, upper);
    }
    if let Some(value) = rational_symbolic_sum(&rational, &geometric, k, &lower, &upper)? {
        return Ok(value);
    }
    Err(PyNotImplementedError::new_err(
        "symbolic bounds require a polynomial summand or a rational hypergeometric antidifference",
    ))
}

fn polynomial_symbolic_sum(polynomial: &Polynomial, lower: Expr, upper: Expr) -> PyResult<Expr> {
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

fn rational_symbolic_sum(
    rational: &RationalFunction,
    geometric: &BigRational,
    k: &Symbol,
    lower: &Expr,
    upper: &Expr,
) -> PyResult<Option<Expr>> {
    if !geometric.is_positive() {
        return Ok(None);
    }
    let Some(lower_integer) = summation_bound(lower)? else {
        return Ok(None);
    };
    let upper_integer = summation_bound(upper)?;
    if upper_integer
        .as_ref()
        .is_some_and(|upper| upper + &BigInt::one() == lower_integer)
    {
        return Ok(Some(Expr::integer(0)));
    }
    let shifted_index = RationalFunction::variable(k.clone())
        .add(&RationalFunction::one())
        .map_err(symrs_error)?;
    let shifted = rational
        .substitute(&HashMap::from([(k.clone(), shifted_index)]))
        .map_err(symrs_error)?;
    let ratio = shifted
        .div(rational)
        .and_then(|quotient| quotient.mul(&RationalFunction::from_rational(geometric.clone())))
        .map_err(symrs_error)?;
    let certificate = match gosper_antidifference(&ratio, k) {
        Ok(certificate) => certificate,
        Err(GosperError::NoRationalAntidifference { .. }) => return Ok(None),
        Err(error) => return Err(gosper_error(error)),
    };
    let multiplier = certificate.multiplier();
    if !certifies_closed_form_domain(
        rational,
        multiplier,
        k,
        &lower_integer,
        upper_integer.as_ref(),
    )? {
        return Ok(None);
    }
    let multiplier = multiplier.to_expr().map_err(symrs_error)?;
    let rational_expression = rational.to_expr().map_err(symrs_error)?;
    let at = |point: Expr| -> PyResult<Expr> {
        let replacements = HashMap::from([(Expr::symbol(k.name()), point.clone())]);
        let multiplier = substitute(&multiplier, &replacements).map_err(symrs_error)?;
        let rational = substitute(&rational_expression, &replacements).map_err(symrs_error)?;
        let geometric = if geometric.is_one() {
            Expr::integer(1)
        } else if let Some(exponent) = point
            .as_rational()
            .filter(|value| value.is_integer())
            .map(BigRational::to_integer)
        {
            exact_geometric_power(geometric, &exponent, &GosperLimits::default())?
        } else {
            real_power(Expr::from_normalized_rational(geometric.clone()), point)
        };
        Ok(Expr::mul([multiplier, rational, geometric]))
    };
    let high = at(Expr::add([upper.clone(), Expr::integer(1)]))?;
    let low = at(lower.clone())?;
    let value = Expr::add([high, Expr::mul([Expr::integer(-1), low])]);
    Ok(Some(if upper_integer.is_none() {
        let range = Expr::add([
            upper.clone(),
            Expr::mul([Expr::integer(-1), lower.clone()]),
            Expr::integer(1),
        ]);
        value.with_conditions([DomainCondition::predicate(
            REAL_NONNEGATIVE_DOMAIN_PREDICATE,
            [range],
        )])
    } else {
        value
    }))
}

/// Certifies that the endpoint closed form is defined over its integer range.
///
/// `F(upper + 1) - F(lower)` with `F(k) = u(k) * A(k) * q^k` is only the
/// forward sum when `upper >= lower - 1`, and every substituted point must be
/// away from the poles of the summand and of the Gosper multiplier. A symbolic
/// upper bound is accepted only when no denominator has a positive integer
/// root at or above the concrete lower bound, so the identity holds for every
/// forward endpoint; that result carries the nonnegative range guard
/// `upper - lower + 1`.
fn certifies_closed_form_domain(
    rational: &RationalFunction,
    multiplier: &RationalFunction,
    k: &Symbol,
    lower: &BigInt,
    upper: Option<&BigInt>,
) -> PyResult<bool> {
    let limits = GosperLimits::default();
    let scan_limit = FiniteSumLimits::default().max_domain_scan;
    match upper {
        Some(upper) if upper < lower => Ok(false),
        Some(upper) => {
            let high = upper + BigInt::one();
            for denominator in [rational.denominator(), multiplier.denominator()] {
                if !has_no_integer_root_in_interval(
                    denominator,
                    k,
                    lower,
                    &high,
                    &limits,
                    scan_limit,
                )? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        None => {
            for denominator in [rational.denominator(), multiplier.denominator()] {
                if !has_no_integer_root_at_or_above(denominator, k, lower, &limits, scan_limit)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
    }
}

/// Rejects a denominator with an integer root in the closed interval.
///
/// A conversion or exact-certification failure is uncertified domain, not a
/// proof that the interval is pole-free.
fn has_no_integer_root_in_interval(
    denominator: &Polynomial,
    k: &Symbol,
    lower: &BigInt,
    upper: &BigInt,
    limits: &GosperLimits,
    scan_limit: usize,
) -> PyResult<bool> {
    let Ok(denominator) = UniPolynomial::from_polynomial(denominator, k, limits.max_degree) else {
        return Ok(false);
    };
    if denominator.degree().is_none_or(|degree| degree == 0) {
        return Ok(true);
    }
    Ok(matches!(
        denominator.has_integer_root_in_interval(lower, upper, scan_limit),
        Ok(None)
    ))
}

/// Rejects a denominator with an integer root at or above a concrete lower bound.
///
/// The Cauchy bound `1 + max |a_i / a_degree|` bounds every root, so positive
/// integer roots can only occur in `[lower, ceil(bound)]`. Certifying that
/// finite interval is equivalent to certifying every forward endpoint.
fn has_no_integer_root_at_or_above(
    denominator: &Polynomial,
    k: &Symbol,
    lower: &BigInt,
    limits: &GosperLimits,
    scan_limit: usize,
) -> PyResult<bool> {
    let Ok(denominator) = UniPolynomial::from_polynomial(denominator, k, limits.max_degree) else {
        return Ok(false);
    };
    let Some(degree) = denominator.degree() else {
        return Ok(false);
    };
    if degree == 0 {
        return Ok(true);
    }
    let leading = denominator.coefficient(degree);
    if leading.is_zero() {
        return Ok(false);
    }
    let mut ratio = BigRational::zero();
    for index in 0..degree {
        let candidate = (denominator.coefficient(index) / &leading).abs();
        if candidate > ratio {
            ratio = candidate;
        }
    }
    let bound = BigRational::one() + ratio;
    let bound = bound.numer() / bound.denom() + BigInt::one();
    if lower > &bound {
        return Ok(true);
    }
    Ok(matches!(
        denominator.has_integer_root_in_interval(lower, &bound, scan_limit),
        Ok(None)
    ))
}

fn infinite_sum(expression: &Expr, k: &Symbol, lower: &Expr) -> PyResult<Expr> {
    if lower.as_rational().is_none_or(|value| !value.is_one())
        || !lower.domain_conditions().is_empty()
    {
        return Err(PyNotImplementedError::new_err(
            "infinite summation requires the unguarded lower bound 1",
        ));
    }
    let rational = bounded_rational(expression, k)?;
    if rational.is_zero() {
        return Ok(Expr::integer(0));
    }
    let (numerator, order, denominator) = p_series_parts(&rational, k)?;
    let coefficient = numerator / denominator;
    let order = i32::try_from(order)
        .map_err(|_| PyOverflowError::new_err("summation exponent exceeds integer range"))?;
    let zeta = normalize_special_function(SpecialFunctionRequest::Zeta(order))
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(Expr::mul([
        Expr::from_normalized_rational(coefficient),
        zeta,
    ]))
}

fn p_series_parts(
    rational: &RationalFunction,
    k: &Symbol,
) -> PyResult<(BigRational, usize, BigRational)> {
    let numerator = rational.numerator();
    let denominator = rational.denominator();
    let Some(numerator_constant) = constant_term(numerator) else {
        return Err(PyNotImplementedError::new_err(
            "infinite summation requires a constant numerator",
        ));
    };
    if numerator
        .terms()
        .any(|(exponents, _)| exponents.iter().any(|exponent| *exponent > 0))
    {
        return Err(PyNotImplementedError::new_err(
            "infinite summation requires a constant numerator",
        ));
    }
    let Some(index) = denominator
        .variables()
        .iter()
        .position(|variable| variable == k)
    else {
        return Err(PyNotImplementedError::new_err(
            "infinite summation currently supports p-series summands",
        ));
    };
    let mut order = None;
    let mut denominator_scale = None;
    for (exponents, coefficient) in denominator.terms() {
        if exponents
            .iter()
            .enumerate()
            .any(|(position, exponent)| position != index && *exponent > 0)
        {
            return Err(PyNotImplementedError::new_err(
                "infinite summation currently supports univariate p-series summands",
            ));
        }
        let exponent = exponents[index] as usize;
        if exponent == 0 || order.is_some() {
            return Err(PyNotImplementedError::new_err(
                "infinite summation currently supports p-series summands",
            ));
        }
        order = Some(exponent);
        denominator_scale = Some(coefficient.clone());
    }
    let (Some(order), Some(denominator_scale)) = (order, denominator_scale) else {
        return Err(PyNotImplementedError::new_err(
            "infinite summation currently supports p-series summands",
        ));
    };
    if order < 2 {
        return Err(PyNotImplementedError::new_err(
            "the requested infinite series does not converge as a p-series",
        ));
    }
    Ok((numerator_constant, order, denominator_scale))
}

fn constant_term(polynomial: &Polynomial) -> Option<BigRational> {
    polynomial
        .terms()
        .find(|(exponents, _)| exponents.iter().all(|exponent| *exponent == 0))
        .map(|(_, coefficient)| coefficient.clone())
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
    if expression.without_conditions().as_symbol().is_some()
        && crate::core::assumptions::decide_property(expression, "integer")? == Some(true)
    {
        return Ok(None);
    }
    Err(PyValueError::new_err(
        "summation bounds must be exact integers or integer symbols",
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
        if let Some((base, exponent)) = geometric_factor(factor, k)? {
            geometric *= rational_integer_power(&base, exponent, &limits)?;
            check_coefficient_bits(rational_bits(&geometric), &limits)?;
        } else {
            rational.push(factor.clone());
        }
    }
    Ok((bounded_rational(&Expr::mul(rational), k)?, geometric))
}

fn geometric_factor(expression: &Expr, k: &Symbol) -> PyResult<Option<(BigRational, i64)>> {
    match expression.view() {
        ExprView::Function {
            function,
            args: [base, exponent],
        } if matches!(function.name(), "real_power" | "Power" | "pow") => {
            let Some(base) = base.as_rational().filter(|base| base.is_positive()) else {
                return Ok(None);
            };
            let Some(exponent) = linear_exponent(exponent, k)? else {
                return Ok(None);
            };
            Ok(Some((base.clone(), exponent)))
        }
        ExprView::Pow { base, exponent } => {
            let Some(exponent) = exponent.to_i64() else {
                return Ok(None);
            };
            let Some((base, inner)) = geometric_factor(base, k)? else {
                return Ok(None);
            };
            let Some(exponent) = inner.checked_mul(exponent) else {
                return Err(PyOverflowError::new_err(
                    "summation exponent exceeds integer range",
                ));
            };
            Ok(Some((base, exponent)))
        }
        _ => Ok(None),
    }
}

fn linear_exponent(expression: &Expr, k: &Symbol) -> PyResult<Option<i64>> {
    let Ok(polynomial) = Polynomial::from_expr(expression) else {
        return Ok(None);
    };
    let Ok(dense) = UniPolynomial::from_polynomial(&polynomial, k, 1) else {
        return Ok(None);
    };
    match dense.degree() {
        None | Some(0) => Ok(Some(0)),
        Some(1) => {
            if !dense.coefficient(0).is_zero() || !dense.coefficient(1).is_integer() {
                return Ok(None);
            }
            let slope = dense.coefficient(1).to_integer().to_i64().ok_or_else(|| {
                PyOverflowError::new_err("summation exponent exceeds integer range")
            })?;
            Ok(Some(slope))
        }
        Some(_) => Ok(None),
    }
}

fn rational_integer_power(
    base: &BigRational,
    exponent: i64,
    limits: &GosperLimits,
) -> PyResult<BigRational> {
    let magnitude = exponent.unsigned_abs();
    if magnitude > limits.max_degree as u64 {
        return Err(PyOverflowError::new_err(
            "summation power exceeds degree limit",
        ));
    }
    let powered = base.pow(magnitude as i32);
    let value = if exponent.is_negative() {
        BigRational::new(powered.denom().clone(), powered.numer().clone())
    } else {
        powered
    };
    check_coefficient_bits(rational_bits(&value), limits)?;
    Ok(value)
}

/// Renders `base^exponent` exactly for an integer exponent at a finite endpoint.
fn exact_geometric_power(
    base: &BigRational,
    exponent: &BigInt,
    limits: &GosperLimits,
) -> PyResult<Expr> {
    let base_bits = BigInt::from(base.numer().bits().max(base.denom().bits()).max(1));
    if base_bits * exponent.abs() > BigInt::from(limits.max_coefficient_bits) {
        return Err(PyOverflowError::new_err(
            "summation power exceeds the coefficient bit limit",
        ));
    }
    let value = Expr::pow(
        Expr::from_normalized_rational(base.clone()),
        exponent.clone(),
    )
    .map_err(symrs_error)?;
    let rational = value
        .as_rational()
        .expect("a rational base raised to an integer exponent is rational");
    check_coefficient_bits(rational_bits(rational), limits)?;
    Ok(value)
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

fn hypergeometric_error(error: HypergeometricTermError) -> PyErr {
    match error {
        HypergeometricTermError::Unsupported(_) => {
            PyNotImplementedError::new_err(error.to_string())
        }
        HypergeometricTermError::ZeroTerm => PyValueError::new_err(error.to_string()),
        HypergeometricTermError::ResourceLimit { .. } => {
            PyOverflowError::new_err(error.to_string())
        }
        HypergeometricTermError::RationalFunction(inner) => symrs_error(inner),
        HypergeometricTermError::PolynomialConversion(_) => {
            PyNotImplementedError::new_err(error.to_string())
        }
        _ => PyNotImplementedError::new_err(error.to_string()),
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use num_rational::BigRational;
    use symrs::{
        DomainCondition, Expr, REAL_NONNEGATIVE_DOMAIN_PREDICATE, Symbol, pi, simplify_full,
        substitute,
    };

    use super::{infinite_sum, rational_geometric_term, summation_bound, symbolic_sum};

    #[test]
    fn integer_declared_symbol_is_accepted_as_a_sum_bound() {
        let n = Expr::symbol("n");
        let declared = n.clone().with_conditions([DomainCondition::predicate(
            "symrs.symbol_assumption",
            [n.clone(), Expr::integer(13)],
        )]);
        assert_eq!(summation_bound(&declared).unwrap(), None);
    }

    #[test]
    fn reciprocal_geometric_power_is_recognized() {
        let k = Symbol::new("k");
        let expression = Expr::pow(
            super::real_power(Expr::integer(2), Expr::symbol(k.name())),
            -1,
        )
        .unwrap();
        let (rational, geometric) = rational_geometric_term(&expression, &k).unwrap();
        assert!(rational.is_one());
        assert_eq!(geometric, BigRational::new(1.into(), 2.into()));
    }

    #[test]
    fn infinite_p_series_is_the_expected_zeta_value() {
        let k = Symbol::new("k");
        let expression = Expr::pow(Expr::symbol(k.name()), -2).unwrap();
        let value = infinite_sum(&expression, &k, &Expr::integer(1)).unwrap();
        let expected = Expr::mul([
            Expr::from_normalized_rational(BigRational::new(1.into(), 6.into())),
            Expr::pow(pi(), 2).unwrap(),
        ]);
        assert_eq!(value.without_conditions(), expected.without_conditions());
    }

    #[test]
    fn infinite_even_p_series_folds_and_odd_series_stays_named() {
        let k = Symbol::new("k");
        let fourth = Expr::pow(Expr::symbol(k.name()), -4).unwrap();
        let fourth_value = infinite_sum(&fourth, &k, &Expr::integer(1)).unwrap();
        let expected = Expr::mul([
            Expr::from_normalized_rational(BigRational::new(1.into(), 90.into())),
            Expr::pow(pi(), 4).unwrap(),
        ]);
        assert_eq!(
            fourth_value.without_conditions(),
            expected.without_conditions()
        );

        let cube = Expr::pow(Expr::symbol(k.name()), -3).unwrap();
        let cube_value = infinite_sum(&cube, &k, &Expr::integer(1)).unwrap();
        assert_eq!(
            cube_value.without_conditions(),
            Expr::apply("zeta", [Expr::integer(3)]).without_conditions()
        );
    }

    #[test]
    fn telescoping_rational_sum_has_a_symbolic_upper_bound() {
        let k = Symbol::new("k");
        let expression = Expr::pow(
            Expr::mul([
                Expr::symbol(k.name()),
                Expr::add([Expr::symbol(k.name()), Expr::integer(1)]),
            ]),
            -1,
        )
        .unwrap();
        let result = symbolic_sum(&expression, &k, Expr::integer(1), Expr::symbol("n")).unwrap();
        let range_guard = DomainCondition::predicate(
            REAL_NONNEGATIVE_DOMAIN_PREDICATE,
            [Expr::add([
                Expr::symbol("n"),
                Expr::integer(-1),
                Expr::integer(1),
            ])],
        );
        assert!(result.domain_conditions().contains(&range_guard));
        let substituted = substitute(
            &result,
            &HashMap::from([(Expr::symbol("n"), Expr::integer(4))]),
        )
        .unwrap();
        assert_eq!(
            substituted.without_conditions(),
            Expr::from_normalized_rational(BigRational::new(4.into(), 5.into()))
        );
    }

    #[test]
    fn symbolic_geometric_sum_keeps_the_geometric_factor() {
        let k = Symbol::new("k");
        let expression = super::real_power(Expr::integer(2), Expr::symbol(k.name()));
        let result = symbolic_sum(&expression, &k, Expr::integer(1), Expr::symbol("n")).unwrap();
        let substituted = substitute(
            &result,
            &HashMap::from([(Expr::symbol("n"), Expr::integer(4))]),
        )
        .unwrap();
        let substituted = simplify_full(&substituted, None);
        assert_eq!(substituted.without_conditions(), Expr::integer(30));
        let concrete = symbolic_sum(&expression, &k, Expr::integer(1), Expr::integer(4)).unwrap();
        assert_eq!(concrete.without_conditions(), Expr::integer(30));
    }

    #[test]
    fn symbolic_polynomial_geometric_sum_uses_gosper() {
        let k = Symbol::new("k");
        let expression = Expr::mul([
            Expr::symbol(k.name()),
            super::real_power(Expr::integer(2), Expr::symbol(k.name())),
        ]);
        let result = symbolic_sum(&expression, &k, Expr::integer(1), Expr::symbol("n")).unwrap();
        let substituted = substitute(
            &result,
            &HashMap::from([(Expr::symbol("n"), Expr::integer(4))]),
        )
        .unwrap();
        let substituted = simplify_full(&substituted, None);
        assert_eq!(substituted.without_conditions(), Expr::integer(98));
        let concrete = symbolic_sum(&expression, &k, Expr::integer(1), Expr::integer(4)).unwrap();
        assert_eq!(concrete.without_conditions(), Expr::integer(98));
    }

    #[test]
    fn symbolic_rational_sum_rejects_an_interior_integer_pole() {
        let k = Symbol::new("k");
        let expression = Expr::pow(
            Expr::mul([
                Expr::add([Expr::symbol(k.name()), Expr::integer(-2)]),
                Expr::add([Expr::symbol(k.name()), Expr::integer(-3)]),
            ]),
            -1,
        )
        .unwrap();
        assert!(symbolic_sum(&expression, &k, Expr::integer(1), Expr::symbol("n")).is_err());
    }
}
