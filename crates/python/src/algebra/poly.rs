//! First-class exact polynomials backed by `symrs_algebra::Polynomial` and `CompactPoly`.

use std::collections::{BTreeMap, HashMap};

use crate::core::{PyExpr, latex};
use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};
use symrs::{
    CompactPoly, Expr, ExprView, FactorizationOutcome, GroebnerBasis, GroebnerLimits,
    MonomialOrder, Polynomial, PolynomialError, PolynomialUtilityOutcome, RationalFunction, Symbol,
    coefficient_in_variable, differentiate, factor_univariate_polynomial, substitute,
};
use symrs_algebra::factorization::multivariate_factorization::{
    MultivariateFactorizationOutcome, factor_multivariate_polynomial,
};

use crate::support::symrs_error;

pub(crate) fn is_constant_expression(expression: &Expr) -> bool {
    Polynomial::from_expr(expression)
        .map(|polynomial| polynomial.variables().is_empty())
        .unwrap_or(false)
}

fn leading_coefficient(polynomial: &Polynomial) -> BigRational {
    polynomial
        .terms()
        .map(|(_, coefficient)| coefficient.clone())
        .next_back()
        .unwrap_or_else(BigRational::one)
}

fn total_degree(polynomial: &Polynomial) -> Option<u32> {
    polynomial
        .terms()
        .map(|(exponents, _)| exponents.iter().sum::<u32>())
        .max()
}

pub(crate) fn monic_polynomial(polynomial: &Polynomial) -> PyResult<Polynomial> {
    let leading = leading_coefficient(polynomial);
    if leading.is_one() || polynomial.is_zero() {
        return Ok(polynomial.clone());
    }
    let scaled = Expr::mul([
        polynomial.to_expr(),
        Expr::from_normalized_rational(BigRational::one() / leading),
    ]);
    Polynomial::from_expr(&scaled).map_err(symrs_error)
}

/// Computes the monic GCD over Q or an inferred univariate number field.
pub(crate) fn polynomial_gcd(left: &Expr, right: &Expr) -> PyResult<Expr> {
    let left_plain = left.without_conditions();
    let right_plain = right.without_conditions();
    let result = match Polynomial::from_expr(&left_plain)
        .and_then(|left| Polynomial::from_expr(&right_plain).map(|right| (left, right)))
    {
        Ok((left, right)) => symrs_algebra::rational_function::polynomial_gcd(&left, &right)
            .map_err(symrs_error)?
            .to_expr(),
        Err(error @ PolynomialError::UnsupportedExpression(_)) => {
            super::extension::gcd_with_inferred_extensions(&left_plain, &right_plain)?
                .ok_or_else(|| symrs_error(error))?
        }
        Err(error) => return Err(symrs_error(error)),
    };
    Ok(result.with_conditions(
        left.domain_conditions()
            .iter()
            .chain(right.domain_conditions())
            .cloned(),
    ))
}

/// Divides two polynomials exactly over Q.
pub(crate) fn polynomial_quotient(dividend: &Expr, divisor: &Expr) -> PyResult<Expr> {
    let dividend_plain = dividend.without_conditions();
    let divisor_plain = divisor.without_conditions();
    let dividend_poly = Polynomial::from_expr(&dividend_plain).map_err(symrs_error)?;
    let divisor_poly = Polynomial::from_expr(&divisor_plain).map_err(symrs_error)?;
    let (dividend_compact, dividend_denominator) = CompactPoly::from_polynomial(&dividend_poly);
    let (divisor_compact, divisor_denominator) = CompactPoly::from_polynomial(&divisor_poly);
    if divisor_compact.is_zero() {
        return Err(PyValueError::new_err("division by zero polynomial"));
    }

    // By Gauss's lemma, exact division by the primitive divisor stays in Z.
    let content = divisor_compact.content();
    let quotient = dividend_compact
        .div_exact(&divisor_compact.primitive_part())
        .map_err(symrs_error)?
        .ok_or_else(|| PyValueError::new_err("polynomial division is not exact"))?;
    let scale = BigRational::new(
        divisor_denominator,
        dividend_denominator * content.to_bigint(),
    );
    let quotient = quotient.to_polynomial().to_expr();
    let scaled = if scale.is_one() {
        quotient
    } else {
        scale_expression(&quotient, scale)?
    };
    Ok(scaled.with_conditions(
        dividend
            .domain_conditions()
            .iter()
            .chain(divisor.domain_conditions())
            .cloned(),
    ))
}

/// Factors a polynomial or rational expression over Q, without a designated variable.
pub(crate) fn factor_expression(expression: &Expr) -> PyResult<Expr> {
    factor_with_variable(expression, None)
}

fn factor_polynomial(polynomial: &Polynomial) -> PyResult<Expr> {
    if polynomial.is_zero() {
        Ok(Expr::integer(0))
    } else if polynomial.variables().len() <= 1 {
        factor_univariate(polynomial)
    } else {
        multivariate_factor(polynomial)
    }
}

fn factor_univariate(polynomial: &Polynomial) -> PyResult<Expr> {
    match factor_univariate_polynomial(polynomial).map_err(symrs_error)? {
        FactorizationOutcome::Complete(factorization) => {
            let mut factors = vec![Expr::from_normalized_rational(factorization.unit().clone())];
            for factor in factorization.factors() {
                factors.push(
                    Expr::pow(
                        factor.polynomial().to_expr(),
                        BigInt::from(factor.multiplicity()),
                    )
                    .map_err(symrs_error)?,
                );
            }
            Ok(Expr::mul(factors))
        }
        FactorizationOutcome::Zero => Ok(Expr::integer(0)),
        FactorizationOutcome::Unsupported(error) => Err(symrs_error(format!(
            "factorization is unsupported: {error}"
        ))),
        FactorizationOutcome::ResourceExhausted(error) => Err(symrs_error(format!(
            "factorization resource limit: {error:?}"
        ))),
    }
}

fn scale_expression(expression: &Expr, factor: BigRational) -> PyResult<Expr> {
    let scaled = Expr::mul([expression.clone(), Expr::from_normalized_rational(factor)]);
    Ok(Polynomial::from_expr(&scaled)
        .map_err(symrs_error)?
        .to_expr())
}

fn content_and_primitive(polynomial: &Polynomial) -> PyResult<(BigRational, Expr)> {
    let mut denominator = BigInt::one();
    for (_, coefficient) in polynomial.terms() {
        denominator = denominator.lcm(coefficient.denom());
    }
    let mut content = BigInt::zero();
    for (_, coefficient) in polynomial.terms() {
        let scaled = coefficient.numer() * (&denominator / coefficient.denom());
        content = content.gcd(&scaled);
    }
    if leading_coefficient(polynomial).is_negative() {
        content = -content;
    }
    let unit = BigRational::new(content, denominator);
    if unit.is_zero() {
        return Ok((BigRational::zero(), Expr::integer(0)));
    }
    let primitive = scale_expression(&polynomial.to_expr(), BigRational::one() / unit.clone())?;
    Ok((unit, primitive))
}

fn monomial_content(expression: &Expr) -> PyResult<(Expr, Expr)> {
    let polynomial = Polynomial::from_expr(expression).map_err(symrs_error)?;
    let variables = polynomial.variables();
    if variables.is_empty() {
        return Ok((Expr::integer(1), expression.clone()));
    }
    let mut minima = vec![u32::MAX; variables.len()];
    for (exponents, _) in polynomial.terms() {
        for (index, exponent) in exponents.iter().enumerate() {
            minima[index] = minima[index].min(*exponent);
        }
    }
    if minima.iter().all(|exponent| *exponent == 0) {
        return Ok((Expr::integer(1), expression.clone()));
    }
    let monomial = Expr::mul(
        variables
            .iter()
            .zip(&minima)
            .filter(|(_, exponent)| **exponent > 0)
            .map(|(variable, exponent)| {
                Expr::pow(Expr::symbol(variable.name()), BigInt::from(*exponent))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(symrs_error)?,
    );
    let core = polynomial_quotient(expression, &monomial)?;
    Ok((monomial, core))
}

fn square_free_components(expression: &Expr, variables: &[Symbol]) -> PyResult<Vec<(Expr, u32)>> {
    if variables.is_empty() {
        return Ok(Vec::new());
    }
    let mut repeated = expression.clone();
    for variable in variables {
        let partial = differentiate(expression, variable).map_err(symrs_error)?;
        if partial.as_rational().is_some_and(BigRational::is_zero) {
            continue;
        }
        repeated = polynomial_gcd(&repeated, &partial)?;
        if is_constant_expression(&repeated) {
            break;
        }
    }
    if is_constant_expression(&repeated) {
        repeated = Expr::integer(1);
    }
    let mut remaining = polynomial_quotient(expression, &repeated)?;
    let mut components = Vec::new();
    let mut multiplicity = 1u32;
    while !is_constant_expression(&remaining) {
        let overlap = polynomial_gcd(&remaining, &repeated)?;
        let component = polynomial_quotient(&remaining, &overlap)?;
        if !is_constant_expression(&component) {
            components.push((component, multiplicity));
        }
        repeated = polynomial_quotient(&repeated, &overlap)?;
        remaining = overlap;
        multiplicity += 1;
        if multiplicity > 4096 {
            return Err(PyValueError::new_err(
                "square-free decomposition did not converge",
            ));
        }
    }
    Ok(components)
}

fn univariate_factor_list(expression: &Expr) -> PyResult<Vec<Expr>> {
    let polynomial = Polynomial::from_expr(expression).map_err(symrs_error)?;
    let FactorizationOutcome::Complete(factorization) =
        factor_univariate_polynomial(&polynomial).map_err(symrs_error)?
    else {
        return Ok(vec![expression.clone()]);
    };
    let mut factors = Vec::new();
    for factor in factorization.factors() {
        for _ in 0..factor.multiplicity() {
            factors.push(factor.polynomial().to_expr());
        }
    }
    if factors.is_empty() {
        factors.push(Expr::integer(1));
    }
    Ok(factors)
}

fn homogenize(
    factor: &Expr,
    first: &Symbol,
    second: &Symbol,
    degree: u32,
) -> PyResult<Option<Expr>> {
    let polynomial = Polynomial::from_expr(factor).map_err(symrs_error)?;
    let mut terms = Vec::new();
    for (exponents, coefficient) in polynomial.terms() {
        let exponent = exponents.first().copied().unwrap_or(0);
        if exponent > degree {
            return Ok(None);
        }
        let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
        if exponent > 0 {
            factors.push(
                Expr::pow(Expr::symbol(first.name()), BigInt::from(exponent))
                    .map_err(symrs_error)?,
            );
        }
        let remainder = degree - exponent;
        if remainder > 0 {
            factors.push(
                Expr::pow(Expr::symbol(second.name()), BigInt::from(remainder))
                    .map_err(symrs_error)?,
            );
        }
        terms.push(Expr::mul(factors));
    }
    Ok(Some(Expr::add(terms)))
}

fn homogeneous_factor_list(
    expression: &Expr,
    first: &Symbol,
    second: &Symbol,
) -> PyResult<Option<Vec<Expr>>> {
    let polynomial = Polynomial::from_expr(expression).map_err(symrs_error)?;
    let mut homogeneous = true;
    let mut degree = None;
    for (exponents, _) in polynomial.terms() {
        let current: u32 = exponents.iter().sum();
        match degree {
            None => degree = Some(current),
            Some(existing) if existing == current => {}
            _ => homogeneous = false,
        }
    }
    let (true, Some(degree)) = (homogeneous, degree) else {
        return Ok(None);
    };
    if degree <= 1 {
        return Ok(Some(vec![expression.clone()]));
    }
    let substituted = substitute(
        expression,
        &HashMap::from([(Expr::symbol(second.name()), Expr::integer(1))]),
    )
    .map_err(symrs_error)?;
    let mut result = Vec::new();
    for factor in univariate_factor_list(&substituted)? {
        let factor_polynomial = Polynomial::from_expr(&factor).map_err(symrs_error)?;
        let Some(factor_degree) = total_degree(&factor_polynomial) else {
            return Ok(None);
        };
        let Some(homogenized) = homogenize(&factor, first, second, factor_degree)? else {
            return Ok(None);
        };
        result.push(homogenized);
    }
    if result.is_empty() {
        return Ok(None);
    }
    let product = Expr::mul(result.clone());
    let remainder = polynomial_quotient(expression, &product)?;
    if remainder.as_rational().is_some_and(BigRational::is_one) {
        Ok(Some(result))
    } else {
        Ok(None)
    }
}

fn univariate_to_multivariate(
    polynomial: &Polynomial,
    variables: &[Symbol],
    degrees: &[u32],
    weights: &[u32],
) -> PyResult<Option<Expr>> {
    let mut terms = Vec::new();
    for (exponents, coefficient) in polynomial.terms() {
        let power = exponents.first().copied().unwrap_or(0);
        let mut multivariate = vec![0u32; variables.len()];
        let mut reconstructed = 0u32;
        for (index, weight) in weights.iter().enumerate() {
            let digit = (power / weight) % (degrees[index] + 1);
            if digit > degrees[index] {
                return Ok(None);
            }
            multivariate[index] = digit;
            reconstructed += digit * weight;
        }
        if reconstructed != power {
            return Ok(None);
        }
        let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
        for (variable, exponent) in variables.iter().zip(&multivariate) {
            if *exponent > 0 {
                factors.push(
                    Expr::pow(Expr::symbol(variable.name()), BigInt::from(*exponent))
                        .map_err(symrs_error)?,
                );
            }
        }
        terms.push(Expr::mul(factors));
    }
    Ok(Some(Expr::add(terms)))
}

fn kronecker_factor_list(expression: &Expr, variables: &[Symbol]) -> PyResult<Option<Vec<Expr>>> {
    let polynomial = Polynomial::from_expr(expression).map_err(symrs_error)?;
    let mut degrees = vec![0u32; variables.len()];
    for (exponents, _) in polynomial.terms() {
        for (index, exponent) in exponents.iter().enumerate() {
            degrees[index] = degrees[index].max(*exponent);
        }
    }
    let mut weights = Vec::with_capacity(variables.len());
    let mut weight = 1u32;
    for degree in &degrees {
        weights.push(weight);
        weight = weight.saturating_mul(degree + 1);
    }
    let mut coefficients: BTreeMap<u32, BigRational> = BTreeMap::new();
    for (exponents, coefficient) in polynomial.terms() {
        let power = exponents
            .iter()
            .zip(&weights)
            .map(|(exponent, weight)| exponent * weight)
            .sum::<u32>();
        let entry = coefficients.entry(power).or_insert_with(BigRational::zero);
        *entry += coefficient;
    }
    let variable = Symbol::new("__kronecker");
    let mut terms = Vec::with_capacity(coefficients.len());
    for (power, coefficient) in &coefficients {
        let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
        if *power > 0 {
            factors.push(
                Expr::pow(Expr::symbol(variable.name()), BigInt::from(*power))
                    .map_err(symrs_error)?,
            );
        }
        terms.push(Expr::mul(factors));
    }
    let mut accepted = Vec::new();
    let mut remaining = expression.clone();
    for factor in univariate_factor_list(&Expr::add(terms))? {
        let factor_polynomial = Polynomial::from_expr(&factor).map_err(symrs_error)?;
        let Some(candidate) =
            univariate_to_multivariate(&factor_polynomial, variables, &degrees, &weights)?
        else {
            continue;
        };
        if let Ok(quotient) = polynomial_quotient(&remaining, &candidate) {
            accepted.push(candidate);
            remaining = quotient;
        }
    }
    if accepted.is_empty() {
        return Ok(None);
    }
    if !remaining.as_rational().is_some_and(BigRational::is_one) {
        accepted.push(remaining);
    }
    Ok(Some(accepted))
}

fn split_square_free(expression: &Expr, variables: &[Symbol]) -> PyResult<Vec<Expr>> {
    if variables.len() <= 1 {
        return univariate_factor_list(expression);
    }
    if variables.len() == 2
        && let Some(factors) = homogeneous_factor_list(expression, &variables[0], &variables[1])?
    {
        return Ok(factors);
    }
    Ok(kronecker_factor_list(expression, variables)?.unwrap_or_else(|| vec![expression.clone()]))
}

fn multivariate_factor(polynomial: &Polynomial) -> PyResult<Expr> {
    match factor_multivariate_polynomial(polynomial).map_err(symrs_error)? {
        MultivariateFactorizationOutcome::Complete(factorization) => {
            let mut factors = vec![Expr::from_normalized_rational(factorization.unit().clone())];
            for factor in factorization.factors() {
                factors.push(
                    Expr::pow(
                        factor.polynomial().to_expr(),
                        BigInt::from(factor.multiplicity()),
                    )
                    .map_err(symrs_error)?,
                );
            }
            Ok(Expr::mul(factors))
        }
        MultivariateFactorizationOutcome::Zero => Ok(Expr::integer(0)),
        MultivariateFactorizationOutcome::ResourceExhausted(_) => {
            factor_multivariate_heuristically(polynomial)
        }
    }
}

// Preserve best-effort splitting when the certified algorithm exceeds its work bounds.
fn factor_multivariate_heuristically(polynomial: &Polynomial) -> PyResult<Expr> {
    let (content, primitive) = content_and_primitive(polynomial)?;
    let (monomial, core) = monomial_content(&primitive)?;
    let mut factors = vec![Expr::from_normalized_rational(content), monomial];
    let core_polynomial = Polynomial::from_expr(&core).map_err(symrs_error)?;
    let variables = core_polynomial.variables().to_vec();
    for (component, multiplicity) in square_free_components(&core, &variables)? {
        for piece in split_square_free(&component, &variables)? {
            factors.push(Expr::pow(piece, BigInt::from(multiplicity)).map_err(symrs_error)?);
        }
    }
    Ok(Expr::mul(factors))
}

pub(crate) fn factor_with_variable(expression: &Expr, variable: Option<&Symbol>) -> PyResult<Expr> {
    let plain = expression.without_conditions();
    let factored = match Polynomial::from_expr(&plain) {
        Ok(polynomial) => {
            check_factor_variables(polynomial.variables(), variable)?;
            factor_polynomial(&polynomial)?
        }
        Err(poly_error) => {
            let Ok(rational) = RationalFunction::from_expr_algebraic(&plain) else {
                return Err(symrs_error(poly_error));
            };
            let mut vars = rational.numerator().variables().to_vec();
            for symbol in rational.denominator().variables() {
                if !vars.contains(symbol) {
                    vars.push(symbol.clone());
                }
            }
            check_factor_variables(&vars, variable)?;
            let num = factor_polynomial(rational.numerator())?;
            let den = factor_polynomial(rational.denominator())?;
            if den.as_rational().is_some_and(BigRational::is_one) {
                num
            } else {
                Expr::div(&num, &den).map_err(symrs_error)?
            }
        }
    };
    Ok(factored.with_conditions(expression.domain_conditions().iter().cloned()))
}

fn check_factor_variables(variables: &[Symbol], selected: Option<&Symbol>) -> PyResult<()> {
    if let Some(variable) = selected
        && variables.iter().any(|candidate| candidate != variable)
    {
        return Err(PyValueError::new_err(format!(
            "factor expects a polynomial in {}, found variables {:?}",
            variable.name(),
            variables.iter().map(Symbol::name).collect::<Vec<_>>()
        )));
    }
    Ok(())
}

/// Groups the terms of an expression by powers of `variable`.
pub(crate) fn collect(expression: &Expr, variable: &Symbol) -> PyResult<Expr> {
    let terms = match expression.view() {
        ExprView::Add(terms) => terms.to_vec(),
        _ => vec![expression.clone()],
    };
    let mut groups: BTreeMap<u32, Expr> = BTreeMap::new();
    for term in terms {
        let (exponent, coefficient) = split_power(&term, variable)?;
        let entry = groups.entry(exponent).or_insert_with(|| Expr::integer(0));
        *entry = Expr::add([entry.clone(), coefficient]);
    }
    let mut pieces = Vec::with_capacity(groups.len());
    for (exponent, coefficient) in groups {
        if exponent == 0 {
            pieces.push(coefficient);
        } else {
            let power = Expr::pow(Expr::symbol(variable.name()), BigInt::from(exponent))
                .map_err(symrs_error)?;
            pieces.push(Expr::mul([coefficient, power]));
        }
    }
    Ok(Expr::add(pieces).with_conditions(expression.domain_conditions().iter().cloned()))
}

fn split_power(term: &Expr, variable: &Symbol) -> PyResult<(u32, Expr)> {
    match term.view() {
        ExprView::Pow { base, exponent } if base.as_symbol() == Some(variable) => Ok((
            exponent
                .to_u32()
                .ok_or_else(|| PyValueError::new_err("collect requires nonnegative powers"))?,
            Expr::integer(1),
        )),
        ExprView::Symbol(symbol) if symbol == variable => Ok((1, Expr::integer(1))),
        ExprView::Mul(factors) => {
            let mut exponent = 0u32;
            let mut rest = Vec::with_capacity(factors.len());
            for factor in factors {
                match factor.view() {
                    ExprView::Symbol(symbol) if symbol == variable => exponent += 1,
                    ExprView::Pow {
                        base,
                        exponent: power,
                    } if base.as_symbol() == Some(variable) => {
                        exponent += power.to_u32().ok_or_else(|| {
                            PyValueError::new_err("collect requires nonnegative powers")
                        })?;
                    }
                    _ => rest.push(factor.clone()),
                }
            }
            if rest.is_empty() {
                rest.push(Expr::integer(1));
            }
            Ok((exponent, Expr::mul(rest)))
        }
        _ => Ok((0, term.clone())),
    }
}

/// An exact multivariate polynomial in the declared variable ring.
#[pyclass(frozen, name = "Polynomial", module = "symrs")]
pub(crate) struct PyPolynomial {
    pub(crate) inner: Polynomial,
    pub(crate) compact: CompactPoly,
    pub(crate) ring: Vec<Symbol>,
}

impl PyPolynomial {
    pub(crate) fn from_polynomial(inner: Polynomial, ring: Vec<Symbol>) -> PyResult<Self> {
        for variable in inner.variables() {
            if !ring.contains(variable) {
                return Err(PyValueError::new_err(format!(
                    "expression contains variable {} outside the declared ring",
                    variable.name()
                )));
            }
        }
        let (compact, _) = CompactPoly::from_polynomial(&inner);
        Ok(Self {
            inner,
            compact,
            ring,
        })
    }
}

/// Builds a first-class polynomial from `expression` over the declared ring.
pub(crate) fn py_polynomial_from_expr(
    expression: &PyExpr,
    vars: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPolynomial> {
    let ring = match vars {
        Some(vars) => PyExpr::coerce_symbols(vars)?,
        None => Vec::new(),
    };
    let expanded = crate::algebra::expand::expand_expression(&expression.inner);
    let polynomial = Polynomial::from_expr(&expanded).map_err(symrs_error)?;
    let ring = if ring.is_empty() {
        polynomial.variables().to_vec()
    } else {
        ring
    };
    PyPolynomial::from_polynomial(polynomial, ring)
}

/// Builds a first-class polynomial from an expression or a source string.
#[pyfunction]
#[pyo3(signature = (expression, vars = None))]
pub(crate) fn polynomial(
    expression: &Bound<'_, PyAny>,
    vars: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPolynomial> {
    let mut ring = Vec::new();
    if let Some(vars) = vars {
        for variable in vars.try_iter()? {
            ring.push(PyExpr::coerce_symbol(&variable?)?);
        }
    }
    let inner = match expression.extract::<String>() {
        Ok(source) => crate::core::parse::parse_equation(&source)?,
        Err(_) => PyExpr::coerce_expr(expression)?,
    };
    let expanded = crate::algebra::expand::expand_expression(&inner);
    let polynomial = Polynomial::from_expr(&expanded).map_err(symrs_error)?;
    let ring = if ring.is_empty() {
        polynomial.variables().to_vec()
    } else {
        ring
    };
    PyPolynomial::from_polynomial(polynomial, ring)
}

/// Computes a reduced Gröbner basis over Q in lex, grlex, or grevlex order.
/// The first declared variable comes first; omitting vars uses canonical name order.
#[pyfunction]
#[pyo3(signature = (polynomials, vars = None, order = "lex"))]
pub(crate) fn groebner(
    py: Python<'_>,
    polynomials: &Bound<'_, PyAny>,
    vars: Option<&Bound<'_, PyAny>>,
    order: &str,
) -> PyResult<Vec<PyExpr>> {
    let order = parse_monomial_order(order)?;
    let ring = vars.map(GroebnerVariableOrder::from_python).transpose()?;
    if polynomials.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "polynomials must be an iterable of expressions, not a string",
        ));
    }
    let mut generators = Vec::new();
    for polynomial in polynomials.try_iter()? {
        let polynomial = polynomial?;
        let expression = match polynomial.extract::<String>() {
            Ok(source) => crate::core::parse::parse_equation(&source)?,
            Err(_) => PyExpr::coerce_expr(&polynomial)?,
        };
        let generator = match &ring {
            Some(ring) => ring.rename_generator(&expression)?,
            None => Polynomial::from_expr(&expression).map_err(symrs_error)?,
        };
        generators.push(generator);
    }
    py.detach(|| {
        let basis = GroebnerBasis::compute_with_order(generators, order, GroebnerLimits::default())
            .map_err(symrs_error)?;
        basis
            .cloned_polynomials_where(|_| true)
            .into_iter()
            .map(|polynomial| {
                let expression = polynomial.to_expr();
                let expression = match &ring {
                    Some(ring) => substitute(&expression, &ring.inverse).map_err(symrs_error)?,
                    None => expression,
                };
                Ok(PyExpr::from_expr(expression))
            })
            .collect()
    })
}

pub(crate) fn parse_monomial_order(order: &str) -> PyResult<MonomialOrder> {
    match order {
        "lex" => Ok(MonomialOrder::Lex),
        "grlex" => Ok(MonomialOrder::Grlex),
        "grevlex" => Ok(MonomialOrder::Grevlex),
        _ => Err(PyValueError::new_err(
            "order must be 'lex', 'grlex', or 'grevlex'",
        )),
    }
}

// The backend uses symbol-name order. A simultaneous permutation changes
// precedence without introducing synthetic variables or changing the ring.
struct GroebnerVariableOrder {
    forward: HashMap<Expr, Expr>,
    inverse: HashMap<Expr, Expr>,
}

impl GroebnerVariableOrder {
    fn from_python(vars: &Bound<'_, PyAny>) -> PyResult<Self> {
        if vars.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(
                "vars must be an iterable of symbols, not a string",
            ));
        }
        let declared = PyExpr::coerce_symbols(vars)?;
        let mut canonical = declared.clone();
        canonical.sort_unstable();
        if let Some(duplicate) = canonical.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(PyValueError::new_err(format!(
                "duplicate declared variable {}",
                duplicate[0].name()
            )));
        }
        let mut forward = HashMap::new();
        let mut inverse = HashMap::new();
        for (original, renamed) in declared.iter().zip(&canonical) {
            let original = Expr::symbol(original.name());
            let renamed = Expr::symbol(renamed.name());
            forward.insert(original.clone(), renamed.clone());
            inverse.insert(renamed, original);
        }
        Ok(Self { forward, inverse })
    }

    fn rename_generator(&self, expression: &Expr) -> PyResult<Polynomial> {
        let expression = substitute(expression, &self.forward).map_err(symrs_error)?;
        let polynomial = Polynomial::from_expr(&expression).map_err(symrs_error)?;
        if let Some(outside) = polynomial
            .variables()
            .iter()
            .find(|variable| !self.inverse.contains_key(&Expr::symbol(variable.name())))
        {
            return Err(PyValueError::new_err(format!(
                "expression contains variable {} outside the declared ring",
                outside.name()
            )));
        }
        Ok(polynomial)
    }
}

#[pymethods]
impl PyPolynomial {
    /// Declared variable names in ring order.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.ring
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    /// Number of nonzero terms.
    #[getter]
    fn term_count(&self) -> usize {
        self.inner.term_count()
    }

    /// Degree in `variable`, or total degree when `variable` is omitted.
    /// Returns None for the zero polynomial or a variable outside the ring.
    #[pyo3(signature = (variable = None))]
    fn degree(&self, variable: Option<&Bound<'_, PyAny>>) -> PyResult<Option<u32>> {
        if self.inner.is_zero() {
            return Ok(None);
        }
        let Some(variable) = variable else {
            return Ok(total_degree(&self.inner));
        };
        let variable = PyExpr::coerce_symbol(variable)?;
        if !self.ring.contains(&variable) {
            return Ok(None);
        }
        let Some(index) = self
            .inner
            .variables()
            .iter()
            .position(|symbol| symbol == &variable)
        else {
            return Ok(Some(0));
        };
        Ok(self
            .inner
            .terms()
            .filter_map(|(exponents, _)| exponents.get(index).copied())
            .max())
    }

    /// Returns `(exponents, coefficient)` pairs in declared ring variable order.
    fn terms<'py>(&self, py: Python<'py>) -> PyResult<Vec<(Bound<'py, PyTuple>, PyExpr)>> {
        let inner_vars = self.inner.variables();
        let ring_map: Vec<Option<usize>> = self
            .ring
            .iter()
            .map(|sym| inner_vars.iter().position(|v| v == sym))
            .collect();
        let mut out = Vec::with_capacity(self.inner.term_count());
        for (exponents, coeff) in self.inner.terms() {
            let ordered: Vec<u32> = ring_map
                .iter()
                .map(|idx| idx.and_then(|i| exponents.get(i).copied()).unwrap_or(0))
                .collect();
            let key = PyTuple::new(py, ordered)?;
            let value = PyExpr::from_expr(Expr::from_normalized_rational(coeff.clone()));
            out.push((key, value));
        }
        Ok(out)
    }

    /// Returns a dict mapping exponent tuples in ring order to exact coefficients.
    fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (exponents, coeff) in self.terms(py)? {
            dict.set_item(exponents, coeff)?;
        }
        Ok(dict)
    }

    /// Extracts the exact coefficient of `variable**power` as an `Expr`.
    #[pyo3(signature = (variable, power = 1))]
    fn coeff(&self, variable: &Bound<'_, PyAny>, power: u32) -> PyResult<PyExpr> {
        let symbol = PyExpr::coerce_symbol(variable)?;
        match coefficient_in_variable(&self.inner.to_expr(), &symbol, power) {
            PolynomialUtilityOutcome::Value(value) => Ok(PyExpr::from_expr(value)),
            PolynomialUtilityOutcome::NotPolynomial => Err(PyValueError::new_err(format!(
                "expression is not a polynomial in {}",
                symbol.name()
            ))),
            PolynomialUtilityOutcome::Unsupported(reason) => Err(symrs_error(reason)),
        }
    }

    /// Returns the equivalent exact expression.
    fn to_expr(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.to_expr())
    }

    /// Differentiates `order` times with respect to `variable`.
    #[pyo3(signature = (variable, order = 1))]
    fn derivative(&self, variable: &Bound<'_, PyAny>, order: usize) -> PyResult<Self> {
        let variable = PyExpr::coerce_symbol(variable)?;
        let mut current = self.inner.to_expr();
        for _ in 0..order {
            current = differentiate(&current, &variable).map_err(symrs_error)?;
        }
        let polynomial = Polynomial::from_expr(&current).map_err(symrs_error)?;
        Self::from_polynomial(polynomial, self.ring.clone())
    }

    /// Alias for [`PyPolynomial::derivative`].
    #[pyo3(signature = (variable, order = 1))]
    fn diff(&self, variable: &Bound<'_, PyAny>, order: usize) -> PyResult<Self> {
        self.derivative(variable, order)
    }

    /// Factors the polynomial over Q or over the supplied algebraic extensions.
    #[pyo3(signature = (extension = None))]
    fn factor(&self, py: Python<'_>, extension: Option<&Bound<'_, PyAny>>) -> PyResult<PyExpr> {
        let expression = self.inner.to_expr();
        let factored = match extension {
            Some(extension) => crate::algebra::extension::factor_expression_with_extensions(
                py,
                &expression,
                Some(extension),
            )?,
            None => factor_expression(&expression)?,
        };
        Ok(PyExpr::from_expr(factored))
    }

    /// Returns the monic GCD with `other` through the `CompactPoly` kernel.
    fn gcd(&self, other: &PyPolynomial) -> PyResult<Self> {
        let common = self.compact.gcd_zp64(&other.compact).map_err(symrs_error)?;
        let polynomial = monic_polynomial(&common.to_polynomial())?;
        Self::from_polynomial(polynomial, self.ring.clone())
    }

    /// Returns the exact quotient by `other`.
    fn div_exact(&self, other: &PyPolynomial) -> PyResult<Self> {
        let quotient = polynomial_quotient(&self.inner.to_expr(), &other.inner.to_expr())?;
        let polynomial = Polynomial::from_expr(&quotient).map_err(symrs_error)?;
        Self::from_polynomial(polynomial, self.ring.clone())
    }

    fn __str__(&self) -> String {
        self.inner.to_expr().to_string()
    }

    fn __repr__(&self) -> String {
        format!("Polynomial({})", self.inner.to_expr())
    }

    fn __hash__(&self) -> isize {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        self.inner.to_expr().hash(&mut hasher);
        hasher.finish() as isize
    }

    fn __richcmp__(&self, other: &PyPolynomial, op: pyo3::basic::CompareOp) -> bool {
        match op {
            pyo3::basic::CompareOp::Eq => self.inner == other.inner,
            pyo3::basic::CompareOp::Ne => self.inner != other.inner,
            _ => false,
        }
    }

    fn __add__(&self, other: &PyPolynomial) -> PyResult<Self> {
        Self::from_polynomial(self.inner.add(&other.inner), self.ring.clone())
    }

    fn __sub__(&self, other: &PyPolynomial) -> PyResult<Self> {
        let negated = Polynomial::from_expr(&Expr::mul([Expr::integer(-1), other.inner.to_expr()]))
            .map_err(symrs_error)?;
        Self::from_polynomial(self.inner.add(&negated), self.ring.clone())
    }

    fn __neg__(&self) -> PyResult<Self> {
        let negated = Polynomial::from_expr(&Expr::mul([Expr::integer(-1), self.inner.to_expr()]))
            .map_err(symrs_error)?;
        Self::from_polynomial(negated, self.ring.clone())
    }

    fn __mul__(&self, other: &PyPolynomial) -> PyResult<Self> {
        let product = self.inner.mul(&other.inner).map_err(symrs_error)?;
        Self::from_polynomial(product, self.ring.clone())
    }

    /// LaTeX source for Jupyter/IPython rich display.
    fn _repr_latex_(&self) -> String {
        latex::inline_math(&latex::latex(&self.inner.to_expr()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polynomial_gcd_with_zero_is_monic_in_either_order() {
        let zero = Expr::integer(0);
        let x = Expr::symbol("x");
        let polynomial = Expr::add([Expr::mul([Expr::integer(-2), x.clone()]), Expr::integer(3)]);
        let monic = Expr::add([x.clone(), Expr::rational(-3, 2).unwrap()]);
        assert_eq!(polynomial_gcd(&zero, &x).unwrap(), x);
        assert_eq!(polynomial_gcd(&x, &zero).unwrap(), x);
        assert_eq!(polynomial_gcd(&zero, &polynomial).unwrap(), monic);
        assert_eq!(polynomial_gcd(&polynomial, &zero).unwrap(), monic);
        assert_eq!(polynomial_gcd(&zero, &zero).unwrap(), zero);
        assert_eq!(
            polynomial_gcd(&zero, &Expr::integer(3)).unwrap(),
            Expr::integer(1)
        );
    }

    #[test]
    fn polynomial_quotient_preserves_rational_scaling() {
        let x = Expr::symbol("x");
        let half = Expr::rational(1, 2).unwrap();
        let dividend = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::rational(-1, 4).unwrap(),
        ]);
        let divisor = Expr::add([x.clone(), Expr::rational(-1, 2).unwrap()]);
        assert_eq!(
            polynomial_quotient(&dividend, &divisor).unwrap(),
            Expr::add([x.clone(), half]),
        );

        let twice_x = Expr::mul([Expr::integer(2), x.clone()]);
        assert_eq!(
            polynomial_quotient(&twice_x, &Expr::integer(3)).unwrap(),
            Expr::mul([Expr::rational(2, 3).unwrap(), x]),
        );
    }

    #[test]
    fn polynomial_quotient_rejects_zero_divisor_and_nonzero_remainder() {
        let x = Expr::symbol("x");
        assert!(polynomial_quotient(&x, &Expr::integer(0)).is_err());
        assert!(polynomial_quotient(&x, &Expr::add([x.clone(), Expr::integer(1)])).is_err());
    }
}
