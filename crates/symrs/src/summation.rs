use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::{Expr, ExprError, Polynomial, PolynomialError, Symbol};

/// Maximum degree supported by the quadratic-cost Bernoulli recurrence.
pub const MAX_POWER_SUM_DEGREE: u32 = 128;

/// Errors returned by exact finite power summation.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SumError {
    /// The chosen exact Bernoulli construction has an explicit practical bound.
    #[error("power-sum degree {degree} exceeds the supported maximum {maximum}")]
    DegreeLimit { degree: u32, maximum: u32 },
    /// Expression construction failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Conversion or evaluation through the sparse polynomial ring failed.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
}

/// Builds the polynomial F_m(n) = sum(k^m, k=1..n), extended as a polynomial.
///
/// For m=0, k^0 is interpreted as the constant polynomial 1, including at
/// k=0. No numerical summation or floating-point evaluation is performed.
///
/// # Errors
/// Returns DegreeLimit when degree exceeds MAX_POWER_SUM_DEGREE.
pub fn power_sum_polynomial(degree: u32, upper: &Expr) -> Result<Expr, SumError> {
    check_degree(degree)?;
    let bernoulli = bernoulli_numbers(degree);
    let m_plus_one = BigInt::from(degree + 1);
    let denominator = BigRational::from_integer(m_plus_one.clone());
    let mut terms = Vec::with_capacity(degree as usize + 1);

    for j in 0..=degree {
        let mut coefficient =
            bernoulli[j as usize].clone() * BigRational::from_integer(binomial(degree + 1, j));
        if j % 2 == 1 {
            coefficient = -coefficient;
        }
        coefficient /= denominator.clone();
        if coefficient.is_zero() {
            continue;
        }
        let exponent = BigInt::from(degree + 1 - j);
        let power = Expr::pow(upper.clone(), exponent)?;
        terms.push(Expr::mul([
            Expr::from_normalized_rational(coefficient),
            power,
        ]));
    }
    Ok(Expr::add(terms))
}

/// Computes the exact inclusive finite sum sum(k^degree, k=lower..=upper).
///
/// Uses the Faulhaber polynomial, converts it to the kernel's sparse exact
/// polynomial form, then evaluates at upper and lower-1. Descending bounds
/// denote an empty sum. Negative integer bounds are supported by the polynomial
/// extension of F_m.
///
/// # Errors
/// Returns DegreeLimit when degree exceeds MAX_POWER_SUM_DEGREE.
pub fn finite_power_sum(
    degree: u32,
    lower: &BigInt,
    upper: &BigInt,
) -> Result<BigRational, SumError> {
    check_degree(degree)?;
    if upper < lower {
        return Ok(BigRational::zero());
    }

    let bound = Expr::symbol("__sum_bound");
    let sum_expr = power_sum_polynomial(degree, &bound)?;
    let polynomial = Polynomial::from_expr(&sum_expr)?;
    let variable = Symbol::new("__sum_bound");
    let high = polynomial.evaluate(&[(variable.clone(), upper.clone())].into())?;
    let low_bound = lower - BigInt::one();
    let low = polynomial.evaluate(&[(variable, low_bound)].into())?;
    Ok(high - low)
}

fn check_degree(degree: u32) -> Result<(), SumError> {
    if degree > MAX_POWER_SUM_DEGREE {
        return Err(SumError::DegreeLimit {
            degree,
            maximum: MAX_POWER_SUM_DEGREE,
        });
    }
    Ok(())
}

fn bernoulli_numbers(maximum: u32) -> Vec<BigRational> {
    let mut numbers = Vec::with_capacity(maximum as usize + 1);
    numbers.push(BigRational::one());
    for m in 1..=maximum {
        let mut sum = BigRational::zero();
        for k in 0..m {
            sum += BigRational::from_integer(binomial(m + 1, k)) * &numbers[k as usize];
        }
        sum /= BigRational::from_integer(BigInt::from(m + 1));
        numbers.push(-sum);
    }
    numbers
}

fn binomial(n: u32, k: u32) -> BigInt {
    if k > n {
        return BigInt::zero();
    }
    let k = k.min(n - k);
    let mut result = BigInt::one();
    for i in 0..k {
        result *= BigInt::from(n - i);
        result /= BigInt::from(i + 1);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_sum_polynomial_obeys_the_discrete_difference_identity() {
        for degree in 0..=12 {
            let n = Expr::symbol("n");
            let polynomial =
                Polynomial::from_expr(&power_sum_polynomial(degree, &n).expect("supported degree"))
                    .expect("power sum is polynomial");
            for value in -3_i64..=8 {
                let evaluate = |n: i64| {
                    polynomial
                        .evaluate(&[(Symbol::new("n"), BigInt::from(n))].into())
                        .expect("assignment")
                };
                let difference = evaluate(value) - evaluate(value - 1);
                assert_eq!(
                    difference,
                    BigRational::from_integer(BigInt::from(value).pow(degree))
                );
            }
        }
    }

    #[test]
    fn finite_sums_match_direct_integer_enumeration() {
        for degree in 0..=10 {
            for lower in -5_i64..=4 {
                for upper in lower..=5 {
                    let direct = (lower..=upper)
                        .map(|k| BigInt::from(k).pow(degree))
                        .fold(BigInt::zero(), |sum, term| sum + term);
                    let computed =
                        finite_power_sum(degree, &BigInt::from(lower), &BigInt::from(upper))
                            .expect("supported finite sum");
                    assert_eq!(computed, BigRational::from_integer(direct));
                }
            }
        }
        assert_eq!(
            finite_power_sum(2, &BigInt::from(5), &BigInt::from(4)).expect("empty range"),
            BigRational::zero()
        );
    }

    #[test]
    fn degree_limit_is_explicit() {
        assert!(matches!(
            power_sum_polynomial(MAX_POWER_SUM_DEGREE + 1, &Expr::symbol("n")),
            Err(SumError::DegreeLimit { .. })
        ));
    }
}
