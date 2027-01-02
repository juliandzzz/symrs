//! Exact rational-root extraction via bounded integer factorization.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::modular::{Zp64, large_primes};

use crate::Polynomial;

use super::context::{SolverContext, solver_limit_error};
use super::{PolynomialSolveError, PolynomialSolverResource};

pub(super) fn rational_roots(
    polynomial: &Polynomial,
    context: &mut SolverContext,
) -> Result<Vec<BigRational>, PolynomialSolveError> {
    let integer_coefficients = primitive_integer_coefficients(polynomial, context)?;
    if integer_coefficients.is_empty() {
        return Err(PolynomialSolveError::InvariantViolation(
            "zero polynomial selected as a univariate eliminant",
        ));
    }

    let mut roots = BTreeSet::new();
    let first_degree = *integer_coefficients
        .first_key_value()
        .ok_or(PolynomialSolveError::InvariantViolation(
            "univariate eliminant has no coefficients",
        ))?
        .0;
    let mut coefficients = integer_coefficients;
    if first_degree > 0 {
        roots.insert(BigRational::zero());
        coefficients = coefficients
            .into_iter()
            .map(|(degree, coefficient)| (degree - first_degree, coefficient))
            .collect();
    }
    let degree = *coefficients
        .last_key_value()
        .ok_or(PolynomialSolveError::InvariantViolation(
            "univariate eliminant became empty",
        ))?
        .0;
    if degree == 0 {
        return Ok(roots.into_iter().collect());
    }

    if degree == 1 {
        let constant = coefficients
            .get(&0)
            .ok_or(PolynomialSolveError::InvariantViolation(
                "linear eliminant lacks a constant coefficient",
            ))?;
        let leading = coefficients
            .get(&1)
            .ok_or(PolynomialSolveError::InvariantViolation(
                "linear eliminant lacks a leading coefficient",
            ))?;
        let root = BigRational::new(-constant.clone(), leading.clone());
        context.check_rational(&root)?;
        roots.insert(root);
        context.charge_candidates(1)?;
        return Ok(roots.into_iter().collect());
    }

    let constant = coefficients
        .get(&0)
        .ok_or(PolynomialSolveError::InvariantViolation(
            "nonzero-root eliminant has zero constant coefficient",
        ))?
        .abs();
    let leading = coefficients
        .get(&degree)
        .ok_or(PolynomialSolveError::InvariantViolation(
            "univariate eliminant lacks a leading coefficient",
        ))?
        .abs();
    let numerator_factors = factor_integer(&constant, context)?;
    let denominator_factors = factor_integer(&leading, context)?;
    let numerator_divisors = positive_divisors(&numerator_factors, context)?;
    let denominator_divisors = positive_divisors(&denominator_factors, context)?;
    let candidate_count = numerator_divisors
        .len()
        .checked_mul(denominator_divisors.len())
        .and_then(|count| count.checked_mul(2))
        .ok_or_else(|| {
            solver_limit_error(
                PolynomialSolverResource::RationalRootCandidates,
                context.limits.max_rational_root_candidates,
            )
        })?;
    context.charge_candidates(candidate_count)?;

    let candidates = modular_candidates(
        &coefficients,
        degree,
        &numerator_divisors,
        &denominator_divisors,
        context,
    )?;
    for candidate in candidates {
        crate::check_cancelled()?;
        if evaluate_integer_polynomial(&coefficients, &candidate, context)?.is_zero() {
            roots.insert(candidate);
        }
    }
    Ok(roots.into_iter().collect())
}

// A nonzero value modulo any good prime excludes a rational root. Charge
// the full candidate count before filtering, then exactly check survivors
// and candidates whose denominator vanishes modulo this prime.
fn modular_candidates(
    coefficients: &BTreeMap<u32, BigInt>,
    degree: u32,
    numerator_divisors: &[BigInt],
    denominator_divisors: &[BigInt],
    context: &mut SolverContext,
) -> Result<BTreeSet<BigRational>, PolynomialSolveError> {
    let field = large_primes(1)
        .find_map(Zp64::new)
        .expect("available prime");
    let mut previous = degree;
    let reduced: Vec<_> = coefficients
        .iter()
        .rev()
        .map(|(&power, value)| {
            let gap = previous - power;
            previous = power;
            (gap, field.reduce_bigint(value))
        })
        .collect();
    let denominators: Vec<_> = denominator_divisors
        .iter()
        .map(|d| (d, field.inv(field.reduce_bigint(d))))
        .collect();
    let mut candidates = BTreeSet::new();
    for numerator in numerator_divisors {
        let residue = field.reduce_bigint(numerator);
        for &(denominator, inverse) in &denominators {
            crate::check_cancelled()?;
            let positive = inverse.map(|d| field.mul(residue, d));
            for sign in [1, -1] {
                if let Some(value) = positive {
                    let x = if sign > 0 { value } else { field.neg(value) };
                    if modular_image(field, &reduced, x) != 0 {
                        continue;
                    }
                }
                let signed_numerator = if sign > 0 {
                    numerator.clone()
                } else {
                    -numerator
                };
                let candidate = BigRational::new(signed_numerator, denominator.clone());
                context.check_rational(&candidate)?;
                candidates.insert(candidate);
            }
        }
    }
    Ok(candidates)
}

fn modular_image(field: Zp64, terms: &[(u32, u64)], x: u64) -> u64 {
    terms.iter().fold(0, |acc, &(gap, c)| {
        let power = if gap == 1 {
            x
        } else {
            field.pow(x, gap.into())
        };
        field.add(field.mul(acc, power), c)
    })
}

fn primitive_integer_coefficients(
    polynomial: &Polynomial,
    context: &mut SolverContext,
) -> Result<BTreeMap<u32, BigInt>, PolynomialSolveError> {
    if polynomial.variables().len() != 1 {
        return Err(PolynomialSolveError::InvariantViolation(
            "rational-root extraction requires a univariate polynomial",
        ));
    }
    let mut rational_coefficients = BTreeMap::new();
    for (exponents, coefficient) in polynomial.terms() {
        if exponents.len() != 1 {
            return Err(PolynomialSolveError::InvariantViolation(
                "univariate term has the wrong exponent vector",
            ));
        }
        context.check_rational(coefficient)?;
        rational_coefficients.insert(exponents[0], coefficient.clone());
    }
    if rational_coefficients.is_empty() {
        return Ok(BTreeMap::new());
    }

    let mut common_denominator = BigInt::one();
    for coefficient in rational_coefficients.values() {
        let denominator = coefficient.denom();
        let divisor = positive_gcd(common_denominator.clone(), denominator.clone());
        common_denominator *= denominator / divisor;
        context.check_bigint(&common_denominator)?;
    }

    let mut integer_coefficients = BTreeMap::new();
    for (degree, coefficient) in rational_coefficients {
        let scale = &common_denominator / coefficient.denom();
        let integer = coefficient.numer() * scale;
        context.check_bigint(&integer)?;
        if !integer.is_zero() {
            integer_coefficients.insert(degree, integer);
        }
    }
    let content = integer_coefficients
        .values()
        .fold(BigInt::zero(), |content, coefficient| {
            positive_gcd(content, coefficient.clone())
        });
    if content.is_zero() {
        return Ok(BTreeMap::new());
    }
    for coefficient in integer_coefficients.values_mut() {
        *coefficient /= &content;
    }
    if integer_coefficients
        .last_key_value()
        .is_some_and(|(_, coefficient)| coefficient.sign() == Sign::Minus)
    {
        for coefficient in integer_coefficients.values_mut() {
            *coefficient = -std::mem::take(coefficient);
        }
    }
    Ok(integer_coefficients)
}

fn positive_gcd(mut left: BigInt, mut right: BigInt) -> BigInt {
    left = left.abs();
    right = right.abs();
    while !right.is_zero() {
        let remainder = left % &right;
        left = right;
        right = remainder;
    }
    left
}

fn factor_integer(
    value: &BigInt,
    context: &mut SolverContext,
) -> Result<Vec<(BigInt, u32)>, PolynomialSolveError> {
    let mut remaining = value.abs();
    context.check_bigint(&remaining)?;
    if remaining <= BigInt::one() {
        return Ok(Vec::new());
    }

    let mut factors = Vec::new();
    let mut divisor = BigInt::from(2u8);
    loop {
        let quotient = &remaining / &divisor;
        if divisor > quotient {
            break;
        }
        context.factorization_step()?;
        if (&remaining % &divisor).is_zero() {
            let mut exponent = 0u32;
            loop {
                context.factorization_step()?;
                if !(&remaining % &divisor).is_zero() {
                    break;
                }
                remaining /= &divisor;
                exponent = exponent.checked_add(1).ok_or_else(|| {
                    solver_limit_error(
                        PolynomialSolverResource::FactorizationSteps,
                        context.limits.max_factorization_steps,
                    )
                })?;
            }
            factors.push((divisor.clone(), exponent));
        } else if divisor == BigInt::from(2u8) {
            divisor = BigInt::from(3u8);
        } else {
            divisor += 2u8;
        }
    }
    if remaining > BigInt::one() {
        factors.push((remaining, 1));
    }
    Ok(factors)
}

fn positive_divisors(
    factors: &[(BigInt, u32)],
    context: &mut SolverContext,
) -> Result<Vec<BigInt>, PolynomialSolveError> {
    let mut count = 1usize;
    for (_, exponent) in factors {
        let choices = usize::try_from(*exponent)
            .ok()
            .and_then(|exponent| exponent.checked_add(1))
            .ok_or_else(|| {
                solver_limit_error(
                    PolynomialSolverResource::IntegerDivisors,
                    context.limits.max_integer_divisors,
                )
            })?;
        count = count.checked_mul(choices).ok_or_else(|| {
            solver_limit_error(
                PolynomialSolverResource::IntegerDivisors,
                context.limits.max_integer_divisors,
            )
        })?;
        if count > context.limits.max_integer_divisors {
            return Err(solver_limit_error(
                PolynomialSolverResource::IntegerDivisors,
                context.limits.max_integer_divisors,
            ));
        }
    }

    let mut divisors = vec![BigInt::one()];
    for (prime, exponent) in factors {
        let old_divisors = divisors;
        let mut next_divisors = Vec::new();
        let mut prime_power = BigInt::one();
        for _ in 0..=*exponent {
            for divisor in &old_divisors {
                let product = divisor * &prime_power;
                context.check_bigint(&product)?;
                next_divisors.push(product);
            }
            prime_power *= prime;
        }
        divisors = next_divisors;
    }
    divisors.sort_unstable();
    divisors.dedup();
    Ok(divisors)
}

fn evaluate_integer_polynomial(
    coefficients: &BTreeMap<u32, BigInt>,
    value: &BigRational,
    context: &mut SolverContext,
) -> Result<BigRational, PolynomialSolveError> {
    let mut terms = coefficients.iter().rev();
    let (mut previous_degree, leading) =
        terms
            .next()
            .ok_or(PolynomialSolveError::InvariantViolation(
                "cannot evaluate an empty polynomial",
            ))?;
    let mut result = BigRational::from_integer(leading.clone());
    context.check_rational(&result)?;
    for (degree, coefficient) in terms {
        let gap = *previous_degree - *degree;
        let power = rational_power(value, gap, context)?;
        result *= power;
        context.check_rational(&result)?;
        result += BigRational::from_integer(coefficient.clone());
        context.check_rational(&result)?;
        previous_degree = degree;
    }
    if *previous_degree != 0 {
        return Err(PolynomialSolveError::InvariantViolation(
            "primitive eliminant has no nonzero constant coefficient",
        ));
    }
    Ok(result)
}

pub(super) fn rational_power(
    value: &BigRational,
    exponent: u32,
    context: &mut SolverContext,
) -> Result<BigRational, PolynomialSolveError> {
    let mut exponent = exponent;
    let mut factor = value.clone();
    let mut result = BigRational::one();
    context.check_rational(&factor)?;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result *= &factor;
            context.check_rational(&result)?;
        }
        exponent >>= 1;
        if exponent > 0 {
            factor = &factor * &factor;
            context.check_rational(&factor)?;
        }
    }
    Ok(result)
}
