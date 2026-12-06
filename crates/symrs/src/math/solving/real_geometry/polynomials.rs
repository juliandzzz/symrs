use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Zero};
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

pub(super) fn derivative(polynomial: &Polynomial, variable: &Symbol) -> Polynomial {
    let Ok(index) = polynomial.variables().binary_search(variable) else {
        return Polynomial::zero();
    };
    from_terms(
        polynomial.variables(),
        polynomial.terms().filter_map(|(powers, coefficient)| {
            let exponent = powers[index];
            if exponent == 0 {
                return None;
            }
            let mut reduced = powers.to_vec();
            reduced[index] -= 1;
            Some((
                reduced,
                coefficient * BigRational::from_integer(exponent.into()),
            ))
        }),
    )
}

pub(super) fn dense(
    polynomial: &Polynomial,
    variable: &Symbol,
    work: &Work,
) -> Result<UniPolynomial, GeometryError> {
    work.validate_polynomial(polynomial)?;
    if support(polynomial).iter().any(|v| v != variable) {
        return Err(GeometryError::NotUnivariate(variable.clone()));
    }
    let reduced = scale(polynomial, &BigRational::one());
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
    mut exponent: u32,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    let mut result = Polynomial::one();
    let mut base = polynomial.clone();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = multiply(&result, &base, work)?;
        }
        exponent /= 2;
        if exponent != 0 {
            base = multiply(&base, &base, work)?;
        }
    }
    Ok(result)
}

pub(super) fn subresultant_coefficient(
    left: &BTreeMap<u32, Polynomial>,
    right: &BTreeMap<u32, Polynomial>,
    index: u32,
    coefficient: u32,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    let m = *left
        .last_key_value()
        .expect("nonzero first subresultant input")
        .0;
    let n = *right
        .last_key_value()
        .expect("nonzero second subresultant input")
        .0;
    debug_assert!(index < m.min(n) && coefficient <= index);
    let size = (m as usize + n as usize) - 2 * index as usize;
    work.validate_matrix(size)?;
    let columns = ((index + 1)..=(m + n - index - 1))
        .rev()
        .chain([coefficient]);
    let rows = (0..n - index)
        .rev()
        .map(|shift| (left, shift))
        .chain((0..m - index).rev().map(|shift| (right, shift)));
    let matrix = rows
        .map(|(poly, shift)| {
            columns
                .clone()
                .map(|degree| {
                    degree
                        .checked_sub(shift)
                        .and_then(|power| poly.get(&power))
                        .cloned()
                        .unwrap_or_else(Polynomial::zero)
                })
                .collect()
        })
        .collect();
    determinant(matrix, work)
}

fn determinant(
    mut matrix: Vec<Vec<Polynomial>>,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    let size = matrix.len();
    let mut previous = Polynomial::one();
    let mut negative = false;
    let minus_one = -BigRational::one();
    for k in 0..size - 1 {
        let Some(row) = (k..size).find(|&row| !matrix[row][k].is_zero()) else {
            return Ok(Polynomial::zero());
        };
        if row != k {
            matrix.swap(row, k);
            negative = !negative;
        }
        let pivot = matrix[k][k].clone();
        for i in k + 1..size {
            for j in k + 1..size {
                let a = multiply(&pivot, &matrix[i][j], work)?;
                let b = multiply(&matrix[i][k], &matrix[k][j], work)?;
                let numerator = add(&a, &scale(&b, &minus_one), work)?;
                matrix[i][j] = match constant_value(&previous) {
                    Some(value) => scale(&numerator, &value.recip()),
                    None => RationalFunction::new(numerator, previous.clone())?.to_polynomial()?,
                };
                work.validate_polynomial(&matrix[i][j])?;
            }
        }
        previous = pivot;
    }
    let result = matrix
        .pop()
        .expect("nonempty determinant")
        .pop()
        .expect("square determinant");
    Ok(if negative {
        scale(&result, &minus_one)
    } else {
        result
    })
}
