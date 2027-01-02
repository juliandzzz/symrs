use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::polynomial::{Monomial, canonical_support, union_variables};
use crate::{Polynomial, Symbol};

use super::RationalFunctionError;

pub(super) fn polynomial_is_one(polynomial: &Polynomial) -> bool {
    polynomial.terms.len() == 1
        && polynomial
            .terms
            .iter()
            .next()
            .is_some_and(|(monomial, coefficient)| {
                monomial.0.iter().all(|exponent| *exponent == 0) && coefficient.is_one()
            })
}

pub(super) fn reindex_to(
    polynomial: &Polynomial,
    variables: &[Symbol],
) -> Result<Polynomial, RationalFunctionError> {
    let positions = polynomial
        .variables
        .iter()
        .map(|symbol| {
            variables.binary_search(symbol).map_err(|_| {
                RationalFunctionError::GcdInvariant("variable reindexing lost a symbol")
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut terms = BTreeMap::new();
    for (monomial, coefficient) in &polynomial.terms {
        let mut exponents = vec![0; variables.len()];
        for (old_index, new_index) in positions.iter().enumerate() {
            exponents[*new_index] = monomial.0[old_index];
        }
        terms.insert(Monomial(exponents.into_boxed_slice()), coefficient.clone());
    }
    Ok(Polynomial {
        variables: variables.to_vec(),
        terms,
    })
}

pub(super) fn aligned(
    left: &Polynomial,
    right: &Polynomial,
) -> Result<(Polynomial, Polynomial, Vec<Symbol>), RationalFunctionError> {
    let variables = union_variables(&left.variables, &right.variables);
    Ok((
        reindex_to(left, &variables)?,
        reindex_to(right, &variables)?,
        variables,
    ))
}

pub(super) fn add_term(
    terms: &mut BTreeMap<Monomial, BigRational>,
    monomial: Monomial,
    coefficient: BigRational,
) {
    if coefficient.is_zero() {
        return;
    }
    let entry = terms
        .entry(monomial.clone())
        .or_insert_with(BigRational::zero);
    *entry += coefficient;
    if entry.is_zero() {
        terms.remove(&monomial);
    }
}

pub(crate) fn subtract_polynomials(
    left: &Polynomial,
    right: &Polynomial,
) -> Result<Polynomial, RationalFunctionError> {
    let (left, right, variables) = aligned(left, right)?;
    let mut terms = left.terms;
    for (monomial, coefficient) in right.terms {
        add_term(&mut terms, monomial, -coefficient);
    }
    Ok(Polynomial { variables, terms })
}

pub(super) fn monic_polynomial(
    polynomial: &Polynomial,
) -> Result<Polynomial, RationalFunctionError> {
    if polynomial.is_zero() {
        return Ok(Polynomial::zero());
    }
    let (_, leading_coefficient) =
        polynomial
            .terms
            .last_key_value()
            .ok_or(RationalFunctionError::GcdInvariant(
                "nonzero polynomial has no leading term",
            ))?;
    let mut result = canonical_support(polynomial.clone());
    if !leading_coefficient.is_one() {
        for coefficient in result.terms.values_mut() {
            *coefficient /= leading_coefficient;
        }
    }
    Ok(result)
}
