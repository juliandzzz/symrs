use num_rational::BigRational;
use num_traits::{Signed, Zero};

use super::ExtensionError;
use crate::Symbol;
use crate::factorization::{
    FactorizationLimits, FactorizationOutcome, factor_univariate_polynomial_with_limits,
};
use crate::univariate::UniPolynomial;

pub(super) fn factor_rational(
    poly: &UniPolynomial,
) -> Result<Vec<(UniPolynomial, u32)>, ExtensionError> {
    // The global prime budget is shared by every split of the norm, which
    // can have many more rational factors than the polynomial we started with.
    let limits = FactorizationLimits {
        max_prime_candidates: 256,
        ..FactorizationLimits::default()
    };
    let maximum = limits.max_degree;
    if poly.degree().is_some_and(|degree| degree > maximum) {
        return Err(ExtensionError::ResourceLimit);
    }
    let x = Symbol::new("_extension_factor");
    match factor_univariate_polynomial_with_limits(&poly.to_polynomial(&x), limits)
        .map_err(|_| ExtensionError::CertificationFailed)?
    {
        FactorizationOutcome::Complete(result) => result
            .factors()
            .iter()
            .map(|factor| {
                let polynomial = UniPolynomial::from_polynomial(factor.polynomial(), &x, maximum)
                    .map_err(|_| ExtensionError::CertificationFailed)?;
                Ok((polynomial, factor.multiplicity()))
            })
            .collect(),
        FactorizationOutcome::ResourceExhausted(_) => Err(ExtensionError::ResourceLimit),
        _ => Err(ExtensionError::CertificationFailed),
    }
}

pub(super) fn validated_modulus(
    coefficients: Vec<BigRational>,
) -> Result<UniPolynomial, ExtensionError> {
    let poly = UniPolynomial::from_coefficients(coefficients);
    let leading = poly
        .leading_coefficient()
        .filter(|_| poly.degree() != Some(0))
        .ok_or(ExtensionError::InvalidMinimalPolynomial)?;
    let monic = poly.scale(&leading.recip());
    if !matches!(factor_rational(&monic)?.as_slice(), [(_, 1)]) {
        return Err(ExtensionError::ReducibleMinimalPolynomial);
    }
    Ok(monic)
}

pub(super) fn inverse_mod(value: &UniPolynomial, modulus: &UniPolynomial) -> UniPolynomial {
    debug_assert!(!value.is_zero());
    let (mut r, mut next_r) = (modulus.clone(), value.clone());
    let (mut s, mut next_s) = (UniPolynomial::zero(), UniPolynomial::one());
    while let Some((q, remainder)) = r.div_rem(&next_r) {
        (r, next_r) = (next_r, remainder);
        let remainder = s.sub(&q.mul(&next_s));
        (s, next_s) = (next_s, remainder);
    }
    assert_eq!(r.degree(), Some(0), "nonzero element of a certified field");
    s.scale(&r.coefficient(0).recip())
}

pub(super) fn is_square_free(poly: &UniPolynomial) -> bool {
    poly.gcd(&poly.derivative()) == UniPolynomial::one()
}

pub(super) fn coefficients(poly: &UniPolynomial) -> impl Iterator<Item = BigRational> + '_ {
    (0..poly.degree().map_or(0, |degree| degree + 1)).map(|degree| poly.coefficient(degree))
}

pub(super) fn add(left: &UniPolynomial, right: &UniPolynomial) -> UniPolynomial {
    left.sub(&right.neg())
}

pub(super) fn signed_remainders(first: UniPolynomial, second: UniPolynomial) -> Vec<UniPolynomial> {
    let mut sequence = vec![first];
    if second.is_zero() {
        return sequence;
    }
    sequence.push(second);
    loop {
        let len = sequence.len();
        let (_, remainder) = sequence[len - 2]
            .div_rem(&sequence[len - 1])
            .expect("nonzero remainder sequence divisor");
        if remainder.is_zero() {
            return sequence;
        }
        sequence.push(remainder.neg());
    }
}

pub(super) fn sign_variations(sequence: &[UniPolynomial], point: &BigRational) -> usize {
    let mut previous = None;
    let mut count = 0;
    for polynomial in sequence {
        let value = polynomial.evaluate(point);
        if !value.is_zero() {
            let sign = value.is_positive();
            count += usize::from(previous.is_some_and(|last| last != sign));
            previous = Some(sign);
        }
    }
    count
}
