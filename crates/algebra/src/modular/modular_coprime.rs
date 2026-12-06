//! One-sided modular certificates for multivariate polynomial coprimality.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

use crate::Polynomial;

const FIELD_PRIMES: [u64; 3] = [2_147_483_647, 1_000_000_007, 998_244_353];
const MAX_KRONECKER_DEGREE: usize = 256;

/// Returns true only when a degree-preserving finite-field image proves the
/// inputs coprime over Q. Failure to certify is not evidence of a common factor.
pub(crate) fn certifies_coprime(left: &Polynomial, right: &Polynomial) -> bool {
    if left.is_zero() || right.is_zero() || left.variables() != right.variables() {
        return false;
    }
    let Some(weights) = kronecker_weights(left, right) else {
        return false;
    };

    for prime in FIELD_PRIMES {
        let Some(left_image) = encode_mod_prime(left, &weights, prime) else {
            continue;
        };
        let Some(right_image) = encode_mod_prime(right, &weights, prime) else {
            continue;
        };
        if polynomial_gcd_is_constant(left_image, right_image, prime) {
            return true;
        }
    }
    false
}

/// A common factor of primitive integer lifts maps to a common univariate
/// factor. If both input degrees survive modulo p, additivity of univariate
/// degrees forces the common factor's degree to survive too. Thus a constant
/// modular GCD proves the Q-polynomial GCD is constant; a lost input degree is
/// rejected, and all inconclusive cases use the exact PRS caller.
///
/// Substitution x_i = t^(B^i) is injective on every polynomial whose
/// exponent in each variable is at most the corresponding input bound.
fn kronecker_weights(left: &Polynomial, right: &Polynomial) -> Option<Vec<usize>> {
    if left.variables().len() < 2 || left.variables() != right.variables() {
        return None;
    }

    let mut max_exponents = vec![0usize; left.variables().len()];
    for (monomial, _) in left.terms().chain(right.terms()) {
        for (maximum, exponent) in max_exponents.iter_mut().zip(monomial) {
            *maximum = (*maximum).max(*exponent as usize);
        }
    }
    let base = max_exponents.iter().copied().max()?.checked_add(1)?;
    if base < 2 {
        return None;
    }

    let mut weights = Vec::with_capacity(max_exponents.len());
    let variable_count = max_exponents.len();
    let mut weight = 1usize;
    let mut degree_bound = 0usize;
    for (index, maximum) in max_exponents.into_iter().enumerate() {
        weights.push(weight);
        degree_bound = degree_bound.checked_add(weight.checked_mul(maximum)?)?;
        if degree_bound > MAX_KRONECKER_DEGREE {
            return None;
        }
        if index + 1 < variable_count {
            weight = weight.checked_mul(base)?;
        }
    }
    Some(weights)
}

fn encoded_degree(polynomial: &Polynomial, weights: &[usize]) -> Option<usize> {
    polynomial
        .terms()
        .map(|(monomial, _)| {
            monomial
                .iter()
                .zip(weights)
                .try_fold(0usize, |degree, (exponent, weight)| {
                    degree.checked_add((*exponent as usize).checked_mul(*weight)?)
                })
        })
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .max()
}

/// A modular image is usable only if the encoded leading term survives. This
/// excludes unlucky primes that could erase a nonconstant common factor.
fn encode_mod_prime(polynomial: &Polynomial, weights: &[usize], prime: u64) -> Option<Vec<u64>> {
    let degree = encoded_degree(polynomial, weights)?;
    let mut coefficients = vec![0; degree.checked_add(1)?];
    for (monomial, coefficient) in polynomial.terms() {
        let exponent = monomial
            .iter()
            .zip(weights)
            .try_fold(0usize, |sum, (power, weight)| {
                sum.checked_add((*power as usize).checked_mul(*weight)?)
            })?;
        let coefficient = rational_mod_prime(coefficient, prime)?;
        coefficients[exponent] = add_mod(coefficients[exponent], coefficient, prime);
    }
    trim(&mut coefficients);
    (coefficients.len().checked_sub(1) == Some(degree)).then_some(coefficients)
}

fn rational_mod_prime(value: &BigRational, prime: u64) -> Option<u64> {
    let numerator = bigint_mod_prime(value.numer(), prime);
    let denominator = bigint_mod_prime(value.denom(), prime);
    (denominator != 0).then(|| multiply_mod(numerator, inverse_mod(denominator, prime), prime))
}

fn bigint_mod_prime(value: &BigInt, prime: u64) -> u64 {
    let modulus = BigInt::from(prime);
    let mut remainder = value % &modulus;
    if remainder.is_negative() {
        remainder += &modulus;
    }
    remainder
        .to_u64()
        .expect("nonnegative modular remainder fits in u64")
}

fn polynomial_gcd_is_constant(mut left: Vec<u64>, mut right: Vec<u64>, prime: u64) -> bool {
    while !right.is_empty() {
        let remainder = remainder_mod_prime(&left, &right, prime);
        left = right;
        right = remainder;
    }
    left.len() == 1
}

fn remainder_mod_prime(dividend: &[u64], divisor: &[u64], prime: u64) -> Vec<u64> {
    let mut remainder = dividend.to_vec();
    let inverse_lead = inverse_mod(*divisor.last().expect("nonzero divisor"), prime);
    while remainder.len() >= divisor.len() {
        let offset = remainder.len() - divisor.len();
        let factor = multiply_mod(
            *remainder.last().expect("nonzero remainder"),
            inverse_lead,
            prime,
        );
        for (index, coefficient) in divisor.iter().enumerate() {
            let product = multiply_mod(factor, *coefficient, prime);
            let position = offset + index;
            remainder[position] = (remainder[position] + prime - product) % prime;
        }
        trim(&mut remainder);
    }
    remainder
}

fn trim(polynomial: &mut Vec<u64>) {
    while polynomial.last() == Some(&0) {
        polynomial.pop();
    }
}

fn add_mod(left: u64, right: u64, prime: u64) -> u64 {
    ((left as u128 + right as u128) % prime as u128) as u64
}

fn multiply_mod(left: u64, right: u64, prime: u64) -> u64 {
    ((left as u128 * right as u128) % prime as u128) as u64
}

fn inverse_mod(value: u64, prime: u64) -> u64 {
    modular_power(value, prime - 2, prime)
}

fn modular_power(mut base: u64, mut exponent: u64, prime: u64) -> u64 {
    let mut result = 1;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = multiply_mod(result, base, prime);
        }
        exponent >>= 1;
        if exponent > 0 {
            base = multiply_mod(base, base, prime);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("polynomial expression")
    }

    #[test]
    fn modular_kronecker_image_certifies_multivariate_coprimality() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let left = polynomial(Expr::add([
            Expr::pow(x.clone(), 2).expect("square"),
            Expr::pow(y.clone(), 2).expect("square"),
            Expr::integer(1),
        ]));
        let right = polynomial(Expr::add([
            Expr::mul([x.clone(), y.clone()]),
            x,
            y,
            Expr::integer(2),
        ]));

        assert!(certifies_coprime(&left, &right));
    }

    #[test]
    fn common_factor_blocks_a_coprimality_certificate() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let factor = Expr::add([x.clone(), y.clone(), Expr::integer(1)]);
        let left = polynomial(Expr::mul([
            factor.clone(),
            Expr::add([x, Expr::integer(1)]),
        ]));
        let right = polynomial(Expr::mul([factor, Expr::add([y, Expr::integer(2)])]));

        assert!(!certifies_coprime(&left, &right));
    }

    #[test]
    fn degree_losing_prime_is_rejected_before_testing_the_gcd() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let factor = Expr::add([
            Expr::mul([Expr::integer(FIELD_PRIMES[0] as i64), x.clone()]),
            Expr::integer(1),
        ]);
        let left = polynomial(Expr::mul([
            factor.clone(),
            Expr::add([x, y.clone(), Expr::integer(1)]),
        ]));
        let right = polynomial(Expr::mul([factor, Expr::add([y, Expr::integer(1)])]));
        let weights = kronecker_weights(&left, &right).expect("bounded encoding");

        assert!(encode_mod_prime(&left, &weights, FIELD_PRIMES[0]).is_none());
        let left_image = encode_mod_prime(&left, &weights, FIELD_PRIMES[1])
            .expect("second prime preserves the input degree");
        let right_image = encode_mod_prime(&right, &weights, FIELD_PRIMES[1])
            .expect("second prime preserves the input degree");
        assert!(!polynomial_gcd_is_constant(
            left_image,
            right_image,
            FIELD_PRIMES[1]
        ));
        assert!(!certifies_coprime(&left, &right));
    }
}
