use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

use super::RationalFunctionError;

pub(super) fn constant_polynomial(value: BigRational) -> Polynomial {
    let terms = if value.is_zero() {
        BTreeMap::new()
    } else {
        BTreeMap::from([(Monomial(Vec::new().into_boxed_slice()), value)])
    };
    Polynomial {
        variables: Vec::new(),
        terms,
    }
}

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

pub(super) fn canonical_support(polynomial: Polynomial) -> Polynomial {
    if polynomial.terms.is_empty() {
        return Polynomial::zero();
    }
    let used = (0..polynomial.variables.len())
        .filter(|index| {
            polynomial
                .terms
                .keys()
                .any(|monomial| monomial.0[*index] != 0)
        })
        .collect::<Vec<_>>();
    if used.len() == polynomial.variables.len() {
        return polynomial;
    }
    let variables = used
        .iter()
        .map(|index| polynomial.variables[*index].clone())
        .collect::<Vec<_>>();
    let mut terms = BTreeMap::new();
    for (monomial, coefficient) in polynomial.terms {
        let exponents = used
            .iter()
            .map(|index| monomial.0[*index])
            .collect::<Vec<_>>();
        add_term(
            &mut terms,
            Monomial(exponents.into_boxed_slice()),
            coefficient,
        );
    }
    Polynomial { variables, terms }
}

pub(super) fn union_variables(left: &[Symbol], right: &[Symbol]) -> Vec<Symbol> {
    let mut variables = left.iter().chain(right).cloned().collect::<Vec<_>>();
    variables.sort_unstable();
    variables.dedup();
    variables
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

pub(super) fn add_polynomials(
    left: &Polynomial,
    right: &Polynomial,
) -> Result<Polynomial, RationalFunctionError> {
    let (left, right, variables) = aligned(left, right)?;
    let mut terms = left.terms;
    for (monomial, coefficient) in right.terms {
        add_term(&mut terms, monomial, coefficient);
    }
    Ok(Polynomial { variables, terms })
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

pub(crate) fn multiply_polynomials(
    left: &Polynomial,
    right: &Polynomial,
) -> Result<Polynomial, RationalFunctionError> {
    Ok(left.mul(right)?)
}

pub(super) fn scale_polynomial(polynomial: &Polynomial, scalar: &BigRational) -> Polynomial {
    if scalar.is_zero() || polynomial.is_zero() {
        return Polynomial::zero();
    }
    Polynomial {
        variables: polynomial.variables.clone(),
        terms: polynomial
            .terms
            .iter()
            .map(|(monomial, coefficient)| (monomial.clone(), coefficient * scalar))
            .collect(),
    }
}

pub(super) fn leading_term(polynomial: &Polynomial) -> Option<(&Monomial, &BigRational)> {
    polynomial.terms.last_key_value()
}

pub(crate) fn exact_quotient(
    dividend: &Polynomial,
    divisor: &Polynomial,
) -> Result<Polynomial, RationalFunctionError> {
    if divisor.is_zero() {
        return Err(RationalFunctionError::ZeroDenominator);
    }
    if dividend.is_zero() {
        return Ok(Polynomial::zero());
    }
    // Avoid repeated long-division rebuilding when the exact quotient is the dividend.
    if polynomial_is_one(divisor) {
        return Ok(canonical_support(dividend.clone()));
    }
    let variables = union_variables(&dividend.variables, &divisor.variables);
    let mut remainder = reindex_to(dividend, &variables)?;
    let divisor = reindex_to(divisor, &variables)?;
    let mut quotient = Polynomial {
        variables: variables.clone(),
        terms: BTreeMap::new(),
    };

    while let Some((remainder_monomial, remainder_coefficient)) = leading_term(&remainder) {
        let (divisor_monomial, divisor_coefficient) = leading_term(&divisor).ok_or(
            RationalFunctionError::GcdInvariant("exact divisor has no leading term"),
        )?;
        if remainder_monomial.0.len() != divisor_monomial.0.len()
            || !remainder_monomial
                .0
                .iter()
                .zip(divisor_monomial.0.iter())
                .all(|(numerator, denominator)| numerator >= denominator)
        {
            return Err(RationalFunctionError::GcdInvariant(
                "exact quotient leading monomial is not divisible",
            ));
        }
        let exponents = remainder_monomial
            .0
            .iter()
            .zip(divisor_monomial.0.iter())
            .map(|(numerator, denominator)| numerator - denominator)
            .collect::<Vec<_>>();
        let term = Polynomial {
            variables: variables.clone(),
            terms: BTreeMap::from([(
                Monomial(exponents.into_boxed_slice()),
                remainder_coefficient / divisor_coefficient,
            )]),
        };
        quotient = add_polynomials(&quotient, &term)?;
        let product = reindex_to(&multiply_polynomials(&term, &divisor)?, &variables)?;
        let next = reindex_to(&subtract_polynomials(&remainder, &product)?, &variables)?;
        if next
            .terms
            .last_key_value()
            .is_some_and(|(next_lead, _)| next_lead >= remainder_monomial)
        {
            return Err(RationalFunctionError::GcdInvariant(
                "exact division did not lower the leading monomial",
            ));
        }
        remainder = next;
    }
    Ok(canonical_support(quotient))
}

pub(super) fn monic_polynomial(
    polynomial: &Polynomial,
) -> Result<Polynomial, RationalFunctionError> {
    if polynomial.is_zero() {
        return Ok(Polynomial::zero());
    }
    let (_, leading_coefficient) = leading_term(polynomial).ok_or(
        RationalFunctionError::GcdInvariant("nonzero polynomial has no leading term"),
    )?;
    Ok(canonical_support(scale_polynomial(
        polynomial,
        &(BigRational::one() / leading_coefficient),
    )))
}
