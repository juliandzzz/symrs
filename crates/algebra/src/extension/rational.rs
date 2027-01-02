use num_rational::BigRational;

use super::ExtensionError;
use crate::Symbol;
use crate::factorization::{
    FactorizationError, FactorizationLimits, FactorizationOutcome,
    factor_univariate_polynomial_with_limits,
};
use crate::univariate::UniPolynomial;

pub(super) fn factor_rational(
    poly: &UniPolynomial,
    limits: FactorizationLimits,
) -> Result<Vec<(UniPolynomial, u32)>, ExtensionError> {
    let maximum = limits.max_degree;
    if poly
        .degree()
        .is_some_and(|degree| degree > maximum || u32::try_from(degree).is_err())
    {
        return Err(ExtensionError::ResourceLimit);
    }
    let x = Symbol::new("_extension_factor");
    match factor_univariate_polynomial_with_limits(&poly.to_polynomial(&x), limits).map_err(
        |error| match error {
            FactorizationError::Cancelled(cancelled) => ExtensionError::Cancelled(cancelled),
            FactorizationError::InvariantViolation(_) => ExtensionError::CertificationFailed,
        },
    )? {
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
    limits: FactorizationLimits,
) -> Result<UniPolynomial, ExtensionError> {
    let poly = UniPolynomial::from_coefficients(coefficients);
    let leading = poly
        .leading_coefficient()
        .filter(|_| poly.degree() != Some(0))
        .ok_or(ExtensionError::InvalidMinimalPolynomial)?;
    if poly.degree() > Some(limits.max_degree)
        || poly.coefficient_bits() > limits.max_coefficient_bits
    {
        return Err(ExtensionError::ResourceLimit);
    }
    let monic = poly.scale(&leading.recip());
    if !matches!(factor_rational(&monic, limits)?.as_slice(), [(_, 1)]) {
        return Err(ExtensionError::ReducibleMinimalPolynomial);
    }
    Ok(monic)
}

pub(super) fn is_square_free(poly: &UniPolynomial) -> bool {
    poly.gcd(&poly.derivative()) == UniPolynomial::one()
}

pub(super) fn coefficients(poly: &UniPolynomial) -> impl Iterator<Item = BigRational> + '_ {
    poly.coefficients().iter().cloned()
}
