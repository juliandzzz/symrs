use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::Polynomial;

use super::{
    FactorizationLimits, FactorizationResource, InternalFailure, PolynomialFactor,
    PolynomialFactorization, Work, WorkFailure, as_u64, dense, polynomial_from_coefficients,
};

pub(super) fn factor_roots_of_unity(
    polynomial: &Polynomial,
    variable: usize,
    limits: FactorizationLimits,
    work: &mut Work,
) -> Result<Option<PolynomialFactorization>, InternalFailure> {
    if polynomial.term_count() != 2 {
        return Ok(None);
    }
    let mut terms = polynomial.terms();
    let (constant_powers, constant) = terms.next().expect("binomial constant candidate");
    let (exponents, unit) = terms.next().expect("binomial leading term");
    let order = exponents[variable] as usize;
    if order <= limits.max_degree || constant_powers[variable] != 0 || *constant != -unit {
        return Ok(None);
    }
    if unit.numer().bits().max(unit.denom().bits()) > limits.max_coefficient_bits {
        return Err(WorkFailure {
            resource: FactorizationResource::CoefficientBits,
            limit: limits.max_coefficient_bits,
        }
        .into());
    }

    let primes = distinct_prime_divisors(order);
    let degree = primes
        .iter()
        .fold(order, |value, prime| value - value / prime);
    if degree > limits.max_degree {
        return Ok(None);
    }

    let mut coefficients = cyclotomic_coefficients(order, &primes, limits, work)?;
    coefficients.sort_by(|left, right| left.len().cmp(&right.len()).then_with(|| left.cmp(right)));
    let symbol = &polynomial.variables()[variable];
    let factors = coefficients
        .into_iter()
        .map(|coefficients| {
            let coefficients: Vec<_> = coefficients
                .into_iter()
                .map(BigRational::from_integer)
                .collect();
            Ok(PolynomialFactor {
                polynomial: polynomial_from_coefficients(symbol, &coefficients)?,
                multiplicity: 1,
            })
        })
        .collect::<Result<_, InternalFailure>>()?;
    Ok(Some(PolynomialFactorization {
        unit: unit.clone(),
        factors,
    }))
}

fn cyclotomic_coefficients(
    order: usize,
    primes: &[usize],
    limits: FactorizationLimits,
    work: &mut Work,
) -> Result<Vec<dense::IntegerPolynomial>, InternalFailure> {
    let mut cyclotomic = BTreeMap::from([(1, vec![-BigInt::one(), BigInt::one()])]);
    work.charge_factorization_node(limits.max_factorization_nodes)?;
    // For p | d and m = d/p, Φ_d = Φ_m(x^p) divided by Φ_m(x) exactly when p ∤ m.
    for d in divisors(order).into_iter().skip(1) {
        work.charge_factorization_node(limits.max_factorization_nodes)?;
        let p = *primes
            .iter()
            .find(|&&p| d.is_multiple_of(p))
            .expect("nonunit divisor has a prime");
        let m = d / p;
        let previous = &cyclotomic[&m];
        let substituted_degree = (previous.len() - 1)
            .checked_mul(p)
            .and_then(|d| d.checked_add(1))
            .ok_or(WorkFailure {
                resource: FactorizationResource::Degree,
                limit: as_u64(limits.max_degree),
            })?;
        let mut substituted = vec![BigInt::zero(); substituted_degree];
        for (index, coefficient) in previous.iter().enumerate() {
            substituted[index * p] = coefficient.clone();
        }
        let next = if m.is_multiple_of(p) {
            substituted
        } else {
            dense::exact_divide_monic(&substituted, previous, limits.max_coefficient_bits)?.ok_or(
                InternalFailure::Invariant("cyclotomic quotient is not exact"),
            )?
        };
        dense::check_coefficient_bits(&next, limits.max_coefficient_bits)?;
        cyclotomic.insert(d, next);
    }
    Ok(cyclotomic.into_values().collect())
}

fn distinct_prime_divisors(mut remaining: usize) -> Vec<usize> {
    let mut primes = Vec::new();
    let mut candidate = 2;
    while candidate <= remaining / candidate {
        if remaining.is_multiple_of(candidate) {
            primes.push(candidate);
            while remaining.is_multiple_of(candidate) {
                remaining /= candidate;
            }
        }
        candidate += 1;
    }
    if remaining > 1 {
        primes.push(remaining);
    }
    primes
}

fn divisors(order: usize) -> Vec<usize> {
    let mut divisors = Vec::new();
    for d in 1.. {
        if d > order / d {
            break;
        }
        if order.is_multiple_of(d) {
            divisors.push(d);
            if order / d != d {
                divisors.push(order / d);
            }
        }
    }
    divisors.sort_unstable();
    divisors
}
