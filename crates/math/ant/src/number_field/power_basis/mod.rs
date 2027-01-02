use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::factorization::{
    FactorizationError, FactorizationLimits, FactorizationOutcome,
    factor_univariate_polynomial_with_limits,
};
use symrs_algebra::linear::{dense_modular::determinant_rational, normal_forms::DenseMatrix};
use symrs_algebra::{Symbol, UniPolynomial};

use crate::{AntError, Result};

pub(crate) fn certify_irreducible(modulus: &UniPolynomial) -> Result<()> {
    let polynomial = modulus.to_polynomial(&Symbol::new("_number_field_generator"));
    match factor_univariate_polynomial_with_limits(&polynomial, FactorizationLimits::unbounded())
        .map_err(|error| match error {
            FactorizationError::Cancelled(reason) => AntError::Cancelled(reason),
            _ => AntError::Arithmetic("number field polynomial factorization"),
        })? {
        FactorizationOutcome::Complete(factors) => match factors.factors() {
            [factor] if factor.multiplicity() == 1 => Ok(()),
            _ => Err(AntError::InvalidInput(
                "defining polynomial is reducible over Q",
            )),
        },
        FactorizationOutcome::ResourceExhausted(_) => Err(AntError::ResourceLimit(
            "number field polynomial factorization",
        )),
        _ => Err(AntError::Arithmetic(
            "positive-degree univariate polynomial factorization",
        )),
    }
}

pub(super) fn norm_in_power_basis(
    modulus: &UniPolynomial,
    values: &[BigRational],
) -> Result<BigRational> {
    symrs_core::check_cancelled()?;
    let degree = values.len();
    let size = degree
        .checked_mul(degree)
        .ok_or(AntError::ResourceLimit("norm matrix size"))?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(size)
        .map_err(|_| AntError::ResourceLimit("norm matrix size"))?;
    // Row i is the residue of x^i times the element in the power basis.
    entries.extend_from_slice(values);
    for i in 1..degree {
        let previous = &entries[(i - 1) * degree..];
        let shifted = UniPolynomial::from_coefficients(
            std::iter::once(BigRational::zero()).chain(previous.iter().cloned()),
        );
        let row = shifted
            .try_residue(modulus)?
            .expect("nonzero field modulus");
        entries.extend_from_slice(row.coefficients());
        entries.resize_with((i + 1) * degree, BigRational::zero);
    }
    let action = DenseMatrix::new(degree, degree, entries)
        .map_err(|_| AntError::Arithmetic("norm matrix shape"))?;
    determinant_rational(&action)?.ok_or(AntError::Arithmetic("number field norm determinant"))
}

pub(super) fn inverse(
    modulus: &UniPolynomial,
    coefficients: &[BigRational],
) -> Result<Vec<BigRational>> {
    let element = UniPolynomial::from_coefficients(coefficients.iter().cloned());
    let inverse = element.inverse_mod(modulus)?.ok_or(AntError::InvalidInput(
        "cannot invert zero in a number field",
    ))?;
    Ok(coordinates(modulus, inverse))
}

pub(super) fn mul_reduced(
    modulus: &UniPolynomial,
    left: &[BigRational],
    right: &[BigRational],
) -> Vec<BigRational> {
    let left = UniPolynomial::from_coefficients(left.iter().cloned());
    let right = UniPolynomial::from_coefficients(right.iter().cloned());
    reduce(modulus, left.mul(&right))
}

pub(super) fn reduce(modulus: &UniPolynomial, polynomial: UniPolynomial) -> Vec<BigRational> {
    coordinates(
        modulus,
        polynomial.residue(modulus).expect("nonzero field modulus"),
    )
}

fn coordinates(modulus: &UniPolynomial, reduced: UniPolynomial) -> Vec<BigRational> {
    let mut coefficients = reduced.coefficients().to_vec();
    coefficients.resize_with(modulus.coefficients().len() - 1, BigRational::zero);
    coefficients
}
