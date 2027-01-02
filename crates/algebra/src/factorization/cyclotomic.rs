use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::{Polynomial, UniPolynomial};

use super::{
    FactorizationLimits, FactorizationResource, InternalFailure, PolynomialFactor,
    PolynomialFactorization, Work, WorkFailure, as_u64, dense, polynomial_from_coefficients,
};

/// The order or workspace for a cyclotomic polynomial is invalid, or work was cancelled.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CyclotomicError {
    #[error("cyclotomic order must be positive")]
    ZeroOrder,
    #[error("cannot reserve cyclotomic polynomial coefficients")]
    Allocation,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
}

/// Returns Φₙ over the rationals for a positive order n.
pub fn cyclotomic_polynomial(order: usize) -> Result<UniPolynomial, CyclotomicError> {
    if order == 0 {
        return Err(CyclotomicError::ZeroOrder);
    }
    symrs_core::check_cancelled()?;
    let len = order.checked_add(1).ok_or(CyclotomicError::Allocation)?;
    std::alloc::Layout::array::<BigRational>(len).map_err(|_| CyclotomicError::Allocation)?;
    let primes = distinct_prime_divisors(order)?;
    let coefficients = cyclotomic_coefficients(order, &primes)?;
    Ok(UniPolynomial::from_coefficients(
        coefficients.into_iter().map(BigRational::from_integer),
    ))
}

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
    let exponent = exponents[variable] as usize;
    // Keep small binomials on the generic path unless only their factors fit.
    if (exponent <= 256 && exponent <= limits.max_degree)
        || constant_powers[variable] != 0
        || (constant != unit && *constant != -unit)
    {
        return Ok(None);
    }
    if unit.numer().bits().max(unit.denom().bits()) > limits.max_coefficient_bits {
        return Err(WorkFailure {
            resource: FactorizationResource::CoefficientBits,
            limit: limits.max_coefficient_bits,
        }
        .into());
    }

    // xⁿ + 1 contains precisely the factors of x²ⁿ − 1 absent from xⁿ − 1.
    let order = if constant == unit {
        exponent.checked_mul(2).ok_or(WorkFailure {
            resource: FactorizationResource::Degree,
            limit: as_u64(limits.max_degree),
        })?
    } else {
        exponent
    };
    let primes = distinct_prime_divisors(order)?;
    let degree = primes
        .iter()
        .fold(order, |value, prime| value - value / prime);
    if degree > limits.max_degree {
        return Ok(None);
    }

    super::check_dense_degree(exponent)?;
    let mut coefficients = Vec::new();
    for divisor in divisors(order)? {
        if order != exponent && exponent.is_multiple_of(divisor) {
            continue;
        }
        symrs_core::check_cancelled()?;
        work.charge_factorization_node(limits.max_factorization_nodes)?;
        let factor = cyclotomic_coefficients(divisor, &primes).map_err(|err| match err {
            CyclotomicError::Cancelled(reason) => InternalFailure::Cancelled(reason),
            CyclotomicError::Allocation => WorkFailure {
                resource: FactorizationResource::Degree,
                limit: as_u64(limits.max_degree),
            }
            .into(),
            CyclotomicError::ZeroOrder => unreachable!("positive divisor"),
        })?;
        dense::check_coefficient_bits(&factor, limits.max_coefficient_bits)?;
        coefficients.push(factor);
    }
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
) -> Result<dense::IntegerPolynomial, CyclotomicError> {
    if order == 1 {
        return Ok(vec![-BigInt::one(), BigInt::one()]);
    }
    // Only square-free n/d contribute to Φₙ(x) = ∏ (1 − xᵈ)^μ(n/d).
    let mut divisors = vec![(order, true)];
    let mut degree = order;
    for &prime in primes {
        if !order.is_multiple_of(prime) {
            continue;
        }
        degree -= degree / prime;
        for i in 0..divisors.len() {
            symrs_core::check_cancelled()?;
            let (divisor, positive) = divisors[i];
            divisors.push((divisor / prime, !positive));
        }
    }
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(degree + 1)
        .map_err(|_| CyclotomicError::Allocation)?;
    coefficients.resize(degree + 1, BigInt::zero());
    coefficients[0] = BigInt::one();
    // Multiply backwards and divide forwards, truncating at the known degree φ(n).
    for (divisor, positive) in divisors {
        if positive {
            for j in (divisor..=degree).rev() {
                symrs_core::check_cancelled()?;
                let (low, high) = coefficients.split_at_mut(j);
                high[0] -= &low[j - divisor];
            }
        } else {
            for j in divisor..=degree {
                symrs_core::check_cancelled()?;
                let (low, high) = coefficients.split_at_mut(j);
                high[0] += &low[j - divisor];
            }
        }
    }
    Ok(coefficients)
}

fn distinct_prime_divisors(mut remaining: usize) -> Result<Vec<usize>, symrs_core::Cancelled> {
    let mut primes = Vec::new();
    let mut candidate = 2;
    while candidate <= remaining / candidate {
        symrs_core::check_cancelled()?;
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
    Ok(primes)
}

fn divisors(order: usize) -> Result<Vec<usize>, symrs_core::Cancelled> {
    let mut divisors = Vec::new();
    for d in 1.. {
        symrs_core::check_cancelled()?;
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
    Ok(divisors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_cyclotomic_factors_reconstruct_roots_of_unity() {
        for n in [1, 2, 8, 15, 36, 105] {
            let mut product = UniPolynomial::one();
            for d in divisors(n).unwrap() {
                product = product.mul(&cyclotomic_polynomial(d).unwrap());
            }
            assert_eq!(
                product,
                UniPolynomial::monomial(n, BigRational::one()).sub(&UniPolynomial::one())
            );
        }
        assert_eq!(cyclotomic_polynomial(0), Err(CyclotomicError::ZeroOrder));
        assert_eq!(
            cyclotomic_polynomial(usize::MAX),
            Err(CyclotomicError::Allocation)
        );
    }
}
