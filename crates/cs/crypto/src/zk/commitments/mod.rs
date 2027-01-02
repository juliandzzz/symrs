//! Exact polynomial commitment, proximity testing and secret-sharing algebra.

mod air;
mod fri;
mod kzg;
mod merkle;
mod sharing;

pub use air::air_composition_quotient;
pub use fri::{FriDomain, FriProof, fri_commit, fri_prove, fri_verify};
pub use kzg::{KzgOpening, KzgSrs};
pub use merkle::FriDigest;
pub use sharing::{BeaverTriple, LinearSecretSharing, Shamir, ShamirShare};

use symrs_algebra::modular::finite_field::{FiniteFieldPolynomial, PrimeField};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum CommitmentError {
    #[error("invalid field, domain, degree, or interpolation parameters")]
    Parameters,
    #[error("AIR constraint does not vanish on its activation domain")]
    UnsatisfiedAir,
    #[error("shares do not belong to the same reconstruction domain")]
    Shares,
    #[error(transparent)]
    Polynomial(#[from] symrs_algebra::modular::finite_field::FiniteFieldError),
    #[error(transparent)]
    Curve(#[from] crate::ecc::EccError),
    #[error(transparent)]
    Air(#[from] super::table::TableAuditError),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
}

fn evaluate(poly: &FiniteFieldPolynomial, x: u64) -> u64 {
    let field = poly.field();
    poly.coefficients()
        .iter()
        .rev()
        .fold(0, |v, &c| field.add(c, field.multiply(x, v)))
}

fn vanishing(field: PrimeField, points: &[u64]) -> Result<FiniteFieldPolynomial, CommitmentError> {
    points
        .iter()
        .try_fold(FiniteFieldPolynomial::one(field), |poly, &x| {
            Ok(poly.multiply(&FiniteFieldPolynomial::from_coefficients(
                field,
                &[field.negate(x), 1],
            )?)?)
        })
}

fn interpolate(
    field: PrimeField,
    points: &[u64],
    values: &[u64],
) -> Result<FiniteFieldPolynomial, CommitmentError> {
    if points.len() != values.len()
        || points
            .iter()
            .chain(values)
            .any(|&v| v >= field.characteristic())
    {
        return Err(CommitmentError::Parameters);
    }
    let mut result = FiniteFieldPolynomial::zero(field);
    let mut basis = FiniteFieldPolynomial::one(field);
    for (&x, &value) in points.iter().zip(values) {
        let denominator = evaluate(&basis, x);
        if denominator == 0 {
            return Err(CommitmentError::Parameters);
        }
        let c = field.divide(field.subtract(value, evaluate(&result, x)), denominator)?;
        result = result
            .add(&basis.multiply(&FiniteFieldPolynomial::from_coefficients(field, &[c])?)?)?;
        basis = basis.multiply(&FiniteFieldPolynomial::from_coefficients(
            field,
            &[field.negate(x), 1],
        )?)?;
    }
    Ok(result)
}
