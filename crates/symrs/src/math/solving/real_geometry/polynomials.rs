use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::polynomial::canonical_support;
use symrs_algebra::{RationalFunction, UniPolynomial};

use crate::{Expr, Polynomial, Symbol};

use super::limits::{GeometryError, Work};

pub(super) fn support(polynomial: &Polynomial) -> BTreeSet<Symbol> {
    polynomial
        .terms()
        .flat_map(|(powers, _)| {
            polynomial
                .variables()
                .iter()
                .zip(powers)
                .filter_map(|(v, &power)| (power != 0).then_some(v.clone()))
        })
        .collect()
}

pub(super) fn degree(polynomial: &Polynomial, variable: &Symbol) -> u32 {
    polynomial
        .variables()
        .binary_search(variable)
        .ok()
        .and_then(|i| polynomial.terms().map(|(powers, _)| powers[i]).max())
        .unwrap_or(0)
}

pub(super) fn constant(value: BigRational) -> Polynomial {
    from_terms([], [(Vec::new(), value)])
}

pub(super) fn constant_value(polynomial: &Polynomial) -> Option<BigRational> {
    if polynomial.is_zero() {
        return Some(BigRational::zero());
    }
    let mut terms = polynomial.terms();
    let (powers, value) = terms.next()?;
    (terms.next().is_none() && powers.iter().all(|&d| d == 0)).then(|| value.clone())
}

pub(super) fn from_terms<V: AsRef<[Symbol]>, P: AsRef<[u32]>>(
    variables: V,
    terms: impl IntoIterator<Item = (P, BigRational)>,
) -> Polynomial {
    Polynomial::from_expr(&Expr::add(terms.into_iter().map(
        |(powers, coefficient)| monomial_expr(variables.as_ref(), powers.as_ref(), coefficient),
    )))
    .expect("nonnegative monomials with normalized rational coefficients form a polynomial")
}

pub(super) fn monomial_expr(
    variables: &[Symbol],
    powers: &[u32],
    coefficient: BigRational,
) -> Expr {
    Expr::mul(
        std::iter::once(Expr::from_normalized_rational(coefficient)).chain(
            variables
                .iter()
                .zip(powers)
                .filter(|&(_, &power)| power != 0)
                .map(|(variable, &power)| {
                    Expr::pow(Expr::symbol(variable.name()), power)
                        .expect("nonnegative monomial exponent")
                }),
        ),
    )
}

pub(super) fn rename(polynomial: &Polynomial, name: impl Fn(&Symbol) -> Symbol) -> Polynomial {
    let variables: Vec<_> = polynomial.variables().iter().map(name).collect();
    from_terms(
        variables,
        polynomial
            .terms()
            .map(|(powers, value)| (powers, value.clone())),
    )
}

pub(super) fn scale(polynomial: &Polynomial, scalar: &BigRational) -> Polynomial {
    from_terms(
        polynomial.variables(),
        polynomial
            .terms()
            .map(|(powers, coefficient)| (powers, coefficient * scalar)),
    )
}

pub(super) fn reduced_ratio(
    numerator: &Polynomial,
    denominator: &Polynomial,
    work: &mut Work,
) -> Result<RationalFunction, GeometryError> {
    work.step(
        numerator
            .term_count()
            .saturating_mul(denominator.term_count()),
    )?;
    let ratio = RationalFunction::new(numerator.clone(), denominator.clone())?;
    work.validate_polynomial(ratio.numerator())?;
    work.validate_polynomial(ratio.denominator())?;
    Ok(ratio)
}

pub(super) fn coefficients(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> BTreeMap<u32, Polynomial> {
    let Ok(index) = polynomial.variables().binary_search(variable) else {
        return if polynomial.is_zero() {
            BTreeMap::new()
        } else {
            BTreeMap::from([(0, polynomial.clone())])
        };
    };
    let mut variables = polynomial.variables().to_vec();
    variables.remove(index);
    let mut terms: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for (powers, coefficient) in polynomial.terms() {
        let mut reduced = powers.to_vec();
        let degree = reduced.remove(index);
        terms
            .entry(degree)
            .or_default()
            .push((reduced, coefficient.clone()));
    }
    terms
        .into_iter()
        .map(|(degree, terms)| (degree, from_terms(&variables, terms)))
        .collect()
}

pub(super) fn dense(
    polynomial: &Polynomial,
    variable: &Symbol,
    work: &Work,
) -> Result<UniPolynomial, GeometryError> {
    work.validate_polynomial(polynomial)?;
    let reduced = canonical_support(polynomial.clone());
    if reduced.variables().iter().any(|v| v != variable) {
        return Err(GeometryError::NotUnivariate(variable.clone()));
    }
    UniPolynomial::from_polynomial(&reduced, variable, work.algebraic().max_degree)
        .map_err(GeometryError::Univariate)
}

pub(super) fn add(
    left: &Polynomial,
    right: &Polynomial,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    let terms = left.term_count().saturating_add(right.term_count());
    work.validate_terms(terms)?;
    work.step(terms)?;
    let sum = left + right;
    work.validate_polynomial(&sum)?;
    Ok(sum)
}

pub(super) fn multiply(
    left: &Polynomial,
    right: &Polynomial,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    let terms = left.term_count().saturating_mul(right.term_count());
    work.validate_terms(terms)?;
    work.step(terms)?;
    let product = left.mul(right)?;
    work.validate_polynomial(&product)?;
    Ok(product)
}

pub(super) fn power(
    polynomial: &Polynomial,
    exponent: u32,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    symrs_algebra::series::pow_by(
        Polynomial::one(),
        polynomial.clone(),
        exponent as usize,
        |a, b| multiply(a, b, work),
    )
}

/// Splits a total polynomial expression in real indeterminates and the exact constant `I`
/// into its `(real, imaginary)` rational polynomial parts. Rejects domain-restricted inputs.
pub fn cartesian_polynomials(
    expression: &Expr,
) -> Result<(Polynomial, Polynomial), crate::PolynomialError> {
    crate::check_cancelled()?;
    if !expression.domain_conditions().is_empty() {
        return Err(crate::PolynomialError::DomainRestricted);
    }
    if !expression.has_imaginary_unit() {
        return Ok((Polynomial::from_expr(expression)?, Polynomial::zero()));
    }
    let i = Expr::exact_constant(crate::ExactConstant::ImaginaryUnit);
    let j = (0..)
        .map(|index| Symbol::new(format!("__real_poly_i{index}")))
        .find(|candidate| !expression.contains_symbol(candidate))
        .expect("a finite expression has a fresh indeterminate");
    let replacements = std::collections::HashMap::from([(i, Expr::symbol(j.name()))]);
    let lifted = crate::substitute(expression, &replacements)
        .map_err(|_| crate::PolynomialError::UnsupportedExpression("imaginary unit".to_owned()))?;
    let expanded = Polynomial::from_expr(&lifted)?;
    let mut variables = expanded.variables().to_vec();
    let Ok(column) = variables.binary_search(&j) else {
        return Ok((expanded, Polynomial::zero()));
    };
    variables.remove(column);
    let mut real: BTreeMap<Vec<u32>, BigRational> = BTreeMap::new();
    let mut imaginary: BTreeMap<Vec<u32>, BigRational> = BTreeMap::new();
    for (powers, coefficient) in expanded.terms() {
        crate::check_cancelled()?;
        let mut powers = powers.to_vec();
        let power = powers.remove(column) % 4;
        let part = if power.is_multiple_of(2) {
            &mut real
        } else {
            &mut imaginary
        };
        let value = part.entry(powers).or_default();
        if power < 2 {
            *value += coefficient;
        } else {
            *value -= coefficient;
        }
    }
    Ok((
        from_terms(&variables, real),
        from_terms(&variables, imaginary),
    ))
}

/// Expands a total rational polynomial in real indeterminates and `I`, rejecting any
/// nonzero imaginary part or domain restrictions.
pub fn real_polynomial(expression: &Expr) -> Result<Polynomial, crate::PolynomialError> {
    let (real, imaginary) = cartesian_polynomials(expression)?;
    if !imaginary.is_zero() {
        return Err(crate::PolynomialError::UnsupportedExpression(
            "expected a real polynomial, not a complex value".to_owned(),
        ));
    }
    Ok(real)
}
