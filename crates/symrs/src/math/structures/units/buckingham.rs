//! Integer dimensionless monomials from the Buckingham π theorem.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::lattice::{ExactReductionError, LllRows};
use symrs_algebra::linear::DenseMatrix;
use symrs_algebra::linear::exact_field::{FieldError, nullspace};
use symrs_algebra::linear::normal_forms::{
    NormalFormError, NormalFormLimits, integer_row_hermite_form_with_limits,
};
use symrs_core::{Expr, check_cancelled};

use super::{AnalysisError, Dimension, dimension_matrix};

/// One dimensionless monomial in a Buckingham π basis.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PiGroup {
    /// Primitive integer powers in input order, with the first nonzero power positive.
    pub exponents: Vec<BigInt>,
    /// The product of the supplied expressions raised to their nonzero powers.
    pub expression: Expr,
}

/// Find a short basis for all dimensionless products of `variables` with integer powers.
///
/// For `n` variables of dimensional rank `r`, the `n - r` exponent vectors generate
/// the entire integer kernel. The basis depends on input order and is not unique.
/// For example, speed, gravity and length give the squared Froude number `v²/(g L)`.
///
/// # Errors
/// Returns an error on cancellation, failed exact reduction or an undefined power.
pub fn buckingham_pi(variables: &[(Expr, Dimension)]) -> Result<Vec<PiGroup>, AnalysisError> {
    check_cancelled()?;
    let dimensions: Vec<_> = variables.iter().map(|(_, dimension)| *dimension).collect();
    let mut basis = integer_kernel(&dimension_matrix(&dimensions)?)?;
    // Rank-one lattices and the coordinate basis of a zero matrix are already reduced.
    if basis.len() > 1 && basis.len() < variables.len() {
        LllRows::basis_only(&mut basis)
            .reduce_4tier(&BigRational::new(3.into(), 4.into()))
            .map_err(|error| match error {
                ExactReductionError::Cancelled(reason) => AnalysisError::from(reason),
                other => AnalysisError::Algebra(other.to_string()),
            })?;
    }
    basis
        .into_iter()
        .map(|exponents| monomial(variables, exponents))
        .collect()
}

fn integer_kernel(matrix: &DenseMatrix<BigRational>) -> Result<Vec<Vec<BigInt>>, AnalysisError> {
    let kernel = nullspace(matrix).map_err(|error| match error {
        FieldError::Cancelled(reason) => AnalysisError::from(reason),
        other => AnalysisError::Algebra(other.to_string()),
    })?;
    // The free coordinates form an identity block. Integral rows thus already span
    // the integer kernel; for a single row the least common denominator is minimal.
    if kernel.len() <= 1 || kernel.iter().flatten().all(BigRational::is_integer) {
        return kernel
            .into_iter()
            .map(|row| clear_denominators(&row))
            .collect();
    }
    let rank = matrix.cols() - kernel.len();
    drop(kernel);

    // Clearing each kernel vector separately could miss cancellations between them.
    // Scale the *equations* instead. If H = U Aᵀ, the final zero rows of H select
    // a saturated kernel basis from the unimodular rows of U.
    let mut entries = Vec::with_capacity(matrix.as_slice().len());
    for row in matrix.as_slice().chunks_exact(matrix.cols()) {
        entries.extend(clear_denominators(row)?);
    }
    let equations = DenseMatrix::new(matrix.rows(), matrix.cols(), entries)
        .map_err(|error| AnalysisError::Algebra(error.to_string()))?;
    let (_, transform) =
        integer_row_hermite_form_with_limits(&equations.transpose(), NormalFormLimits::unbounded())
            .map_err(|error| match error {
                NormalFormError::Cancelled(reason) => AnalysisError::from(reason),
                other => AnalysisError::Algebra(other.to_string()),
            })?;
    let mut rows = transform
        .into_entries()
        .into_iter()
        .skip(rank * matrix.cols());
    Ok((rank..matrix.cols())
        .map(|_| rows.by_ref().take(matrix.cols()).collect())
        .collect())
}

fn clear_denominators(row: &[BigRational]) -> Result<Vec<BigInt>, AnalysisError> {
    check_cancelled()?;
    let scale = row
        .iter()
        .filter(|value| !value.is_integer())
        .fold(BigInt::one(), |d, x| d.lcm(x.denom()));
    if scale.is_one() {
        return Ok(row.iter().map(|x| x.numer().clone()).collect());
    }
    Ok(row
        .iter()
        .map(|x| x.numer() * (&scale / x.denom()))
        .collect())
}

fn monomial(
    variables: &[(Expr, Dimension)],
    mut exponents: Vec<BigInt>,
) -> Result<PiGroup, AnalysisError> {
    check_cancelled()?;
    let negate = exponents
        .iter()
        .find(|power| !power.is_zero())
        .is_some_and(Signed::is_negative);
    let mut factors = Vec::new();
    for ((variable, _), power) in variables.iter().zip(&mut exponents) {
        if power.is_zero() {
            continue;
        }
        if negate {
            *power = -std::mem::take(power);
        }
        check_cancelled()?;
        factors.push(Expr::pow(variable.clone(), power.clone())?);
    }
    Ok(PiGroup {
        exponents,
        expression: Expr::mul(factors),
    })
}

#[cfg(test)]
#[path = "buckingham_tests.rs"]
mod tests;
