use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::factorization::{FactorizationOutcome, factor_univariate_polynomial};
use symrs_algebra::linear::matrix::RationalFunctionMatrix;
use symrs_algebra::{RationalFunction, Symbol, UniPolynomial};

use crate::{AntError, Result};

pub(super) fn certify_irreducible(modulus: &UniPolynomial) -> Result<()> {
    let polynomial = modulus.to_polynomial(&Symbol::new("_number_field_generator"));
    match factor_univariate_polynomial(&polynomial)
        .map_err(|_| AntError::Arithmetic("number field polynomial factorization"))?
    {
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

pub(super) fn signature(modulus: &UniPolynomial) -> (usize, usize) {
    let degree = modulus.coefficients().len() - 1;
    let mut at_minus_infinity = 0;
    let mut at_plus_infinity = 0;
    let mut previous_plus = true;
    let mut previous_minus = degree.is_multiple_of(2);
    let (mut current, mut next) = (modulus.clone(), modulus.derivative());
    while let Some(leading) = next.leading_coefficient() {
        let positive = leading.is_positive();
        let positive_at_minus = positive != next.coefficients().len().is_multiple_of(2);
        at_plus_infinity += usize::from(positive != previous_plus);
        at_minus_infinity += usize::from(positive_at_minus != previous_minus);
        previous_plus = positive;
        previous_minus = positive_at_minus;
        let (_, remainder) = current.div_rem(&next).expect("nonzero Sturm divisor");
        (current, next) = (next, remainder.neg());
    }
    let real = at_minus_infinity - at_plus_infinity;
    (real, (degree - real) / 2)
}

pub(super) fn norm_in_power_basis(modulus: &UniPolynomial, values: &[BigRational]) -> BigRational {
    multiplication_action(modulus, values)
        .determinant()
        .expect("exact determinant of a constant rational matrix")
        .as_rational()
        .expect("the constant matrix determinant is rational")
}

pub(super) fn inverse(
    modulus: &UniPolynomial,
    coefficients: &[BigRational],
) -> Result<Vec<BigRational>> {
    if coefficients.iter().all(Zero::is_zero) {
        return Err(AntError::InvalidInput(
            "cannot invert zero in a number field",
        ));
    }
    let inverse = multiplication_action(modulus, coefficients)
        .inverse()
        .map_err(|_| AntError::Arithmetic("number field element inversion"))?;
    // The first row maps the coordinates of 1 back through multiplication.
    Ok((0..coefficients.len())
        .map(|i| {
            inverse[(0, i)]
                .as_rational()
                .expect("inverse of a constant rational matrix")
        })
        .collect())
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
    let (_, reduced) = polynomial.div_rem(modulus).expect("nonzero field modulus");
    let mut coefficients = reduced.coefficients().to_vec();
    coefficients.resize(modulus.coefficients().len() - 1, BigRational::zero());
    coefficients
}

fn multiplication_action(
    modulus: &UniPolynomial,
    values: &[BigRational],
) -> RationalFunctionMatrix {
    let degree = modulus.coefficients().len() - 1;
    let element = UniPolynomial::from_coefficients(values.iter().cloned());
    let entries = (0..degree)
        .flat_map(|i| {
            reduce(
                modulus,
                element.mul(&UniPolynomial::monomial(i, BigRational::one())),
            )
            .into_iter()
            .map(RationalFunction::from_rational)
        })
        .collect();
    RationalFunctionMatrix::new(degree, degree, entries).expect("a multiplication matrix is square")
}
