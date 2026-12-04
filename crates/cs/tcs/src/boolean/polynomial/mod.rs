//! Direct Minsky–Papert symmetrization of a sparse polynomial on a Boolean cube.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::Polynomial;

use super::{WeightPolynomial, normalize_rational, require_work_product};
use crate::{TcsError, TcsLimits};

/// Returns the Hamming-layer average of `polynomial` on `{0,1}^variables`,
/// allowing unused coordinates. A monomial supported on `j` distinct variables
/// has layer-w mean `binom(w,j)/binom(variables,j)` regardless of the positive
/// exponents. The algorithm groups sparse coefficients by support size and
/// never materializes the cube; the result uses the binomial polynomial basis.
pub fn symmetrize_polynomial(
    polynomial: &Polynomial,
    variables: usize,
    limits: &TcsLimits,
) -> Result<WeightPolynomial, TcsError> {
    let active = polynomial.variables();
    if active.len() > variables || !active.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(TcsError::InvalidInput(
            "polynomial ring does not embed in the Boolean cube",
        ));
    }
    let count = active
        .len()
        .checked_add(1)
        .ok_or(TcsError::LimitExceeded("support sizes"))?;
    limits.require_states(count)?;
    require_work_product(limits, &[polynomial.term_count().saturating_add(1), count])?;
    let mut totals = vec![BigRational::zero(); count];
    for (powers, coefficient) in polynomial {
        if powers.len() != active.len() {
            return Err(TcsError::InvalidInput("monomial has wrong arity"));
        }
        let order = powers.iter().filter(|&&e| e != 0).count();
        totals[order] += normalize_rational(coefficient.clone())?;
    }
    let mut choose = BigInt::one();
    for (k, coefficient) in totals.iter_mut().enumerate() {
        if k != 0 {
            choose = choose * (variables - k + 1) / k;
        }
        *coefficient /= &choose;
    }
    WeightPolynomial::from_binomial_coefficients(totals, limits)
}

#[cfg(test)]
mod tests;
