//! Finite products and Gaussian coefficients over Q(q).

use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::UniPolynomial;

use crate::Symbol;
use crate::math::rational_function::RationalFunction as Rat;

use super::field::{QHypergeometricError, QHypergeometricLimits, validate_variables};

/// The finite q-Pochhammer symbol `(a;q)_n` for `a` in `Q(q)`.
pub fn q_pochhammer(
    a: &Rat,
    q: &Symbol,
    n: usize,
    limits: QHypergeometricLimits,
) -> Result<Rat, QHypergeometricError> {
    validate_variables(a, &[q], limits)?;
    limits.check_degree(n)?;
    let value = Rat::variable(q.clone());
    let mut product = Rat::one();
    let mut power = Rat::one();
    for _ in 0..n {
        product = product.mul(&Rat::one().sub(&a.mul(&power)?)?)?;
        limits.check_size(&product)?;
        power = power.mul(&value)?;
    }
    Ok(product)
}

/// The q-factorial `[n]_q!` as a polynomial (also valid at q=1).
pub fn q_factorial(
    n: usize,
    q: &Symbol,
    limits: QHypergeometricLimits,
) -> Result<Rat, QHypergeometricError> {
    limits.check_degree(n.saturating_mul(n.saturating_sub(1)) / 2)?;
    let mut result = UniPolynomial::one();
    for j in 1..=n {
        let factor = UniPolynomial::from_coefficients(std::iter::repeat_n(BigRational::one(), j));
        result = result.mul(&factor);
    }
    let result = Rat::from_polynomial(result.to_polynomial(q));
    limits.check_size(&result)?;
    Ok(result)
}

/// Gaussian binomial with the convention that `k > n` gives zero.
pub fn q_binomial(
    n: usize,
    k: usize,
    q: &Symbol,
    limits: QHypergeometricLimits,
) -> Result<Rat, QHypergeometricError> {
    if k > n {
        return Ok(Rat::zero());
    }
    let k = k.min(n - k);
    if k == 0 {
        return Ok(Rat::one());
    }
    limits.check_degree(k.saturating_mul(n - k))?;
    let mut row = vec![UniPolynomial::zero(); k + 1];
    row[0] = UniPolynomial::one();
    for i in 1..=n {
        for j in (1..=i.min(k)).rev() {
            let power = UniPolynomial::monomial(i - j, BigRational::one());
            row[j] = row[j].sub(&row[j - 1].mul(&power).neg());
        }
    }
    let result = Rat::from_polynomial(row[k].to_polynomial(q));
    limits.check_size(&result)?;
    Ok(result)
}
