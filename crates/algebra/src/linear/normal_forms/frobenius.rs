//! Rational canonical form and exact similarity certificates over Q.

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use super::limits::{NormalFormError, NormalFormLimits};
use super::matrix::DenseMatrix;
use super::polynomial::smith_polynomial_with_inverse;
use crate::factorization::{
    FactorizationError, FactorizationLimits, FactorizationOutcome, FactorizationResource,
    factor_univariate_polynomial_with_limits,
};
use crate::{Symbol, UniPolynomial};

/// The Frobenius form of a rational matrix and a change of basis to that form.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct RationalCanonicalForm {
    /// Nonconstant monic invariant factors in divisibility order.
    pub invariant_factors: Vec<UniPolynomial>,
    /// Monic irreducible powers, grouped by invariant factor; repetitions are retained.
    pub elementary_divisors: Vec<UniPolynomial>,
    /// Block diagonal companion matrix, with one block per invariant factor.
    pub f: DenseMatrix<BigRational>,
    /// Change of basis with the cyclic Krylov vectors as its columns.
    pub p: DenseMatrix<BigRational>,
    /// Inverse change of basis, so that `p_inv * A * p = f`.
    pub p_inv: DenseMatrix<BigRational>,
}

/// A rational canonical form could not be computed.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FrobeniusError {
    /// Similarity is defined here only for square matrices.
    #[error("rational canonical form requires a square matrix, got {rows} by {cols}")]
    NonSquare { rows: usize, cols: usize },
    /// The polynomial Smith form could not be computed.
    #[error(transparent)]
    Smith(#[from] NormalFormError),
    /// The factorization API cannot represent an invariant factor of this degree.
    #[error("invariant factor degree {degree} exceeds the polynomial exponent range")]
    PolynomialDegreeOutOfRange { degree: usize },
    /// A finite factorization bound prevented the elementary-divisor calculation.
    #[error("elementary-divisor factorization exceeded the {resource} limit ({limit})")]
    FactorizationLimit {
        resource: FactorizationResource,
        limit: u64,
    },
    /// The irreducible factorization algorithm failed to certify its result.
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
}

/// Computes the exact rational canonical form under default limits.
///
/// Returns an error for a nonsquare matrix or if the Smith form or complete
/// irreducible factorization cannot be computed under their respective limits.
pub fn rational_canonical_form(
    matrix: &DenseMatrix<BigRational>,
) -> Result<RationalCanonicalForm, FrobeniusError> {
    rational_canonical_form_with_limits(
        matrix,
        NormalFormLimits::default(),
        FactorizationLimits::default(),
    )
}

/// Computes the exact rational canonical form under explicit Smith and factorization limits.
///
/// The factorization limits apply independently to each invariant factor.
pub fn rational_canonical_form_with_limits(
    matrix: &DenseMatrix<BigRational>,
    smith_limits: NormalFormLimits,
    factorization_limits: FactorizationLimits,
) -> Result<RationalCanonicalForm, FrobeniusError> {
    let n = matrix.rows();
    if matrix.cols() != n {
        return Err(FrobeniusError::NonSquare {
            rows: n,
            cols: matrix.cols(),
        });
    }

    smith_limits.check_shape(n, n)?;
    let pencil = characteristic_pencil(matrix);
    let (smith, left_inverse) = smith_polynomial_with_inverse(&pencil, smith_limits)?;
    let mut f = DenseMatrix::new(n, n, vec![BigRational::zero(); matrix.as_slice().len()])
        .expect("the input shape is preserved");
    let mut p = f.clone();
    let mut invariant_factors = Vec::new();
    let mut offset = 0;
    for i in 0..n {
        let invariant = &smith[(i, i)];
        let degree = invariant
            .degree()
            .expect("the characteristic pencil has full rank");
        if degree == 0 {
            continue;
        }
        write_companion_block(&mut f, offset, &invariant.coefficients()[..degree]);
        write_cyclic_basis(&mut p, offset, degree, matrix, &left_inverse, i);
        invariant_factors.push(invariant.clone());
        offset += degree;
    }
    assert_eq!(
        offset, n,
        "the invariant-factor degrees sum to the dimension"
    );

    let elementary_divisors = factor_elementary_divisors(&invariant_factors, factorization_limits)?;
    let p_inv = invert_basis(&p);
    Ok(RationalCanonicalForm {
        invariant_factors,
        elementary_divisors,
        f,
        p,
        p_inv,
    })
}

fn characteristic_pencil(matrix: &DenseMatrix<BigRational>) -> DenseMatrix<UniPolynomial> {
    let n = matrix.rows();
    DenseMatrix::from_fn(n, n, |row, col| {
        let constant = -&matrix[(row, col)];
        if row == col {
            UniPolynomial::from_coefficients([constant, BigRational::one()])
        } else {
            UniPolynomial::constant(constant)
        }
    })
    .expect("the pencil has the input matrix shape")
}

fn write_companion_block(
    form: &mut DenseMatrix<BigRational>,
    offset: usize,
    coefficients: &[BigRational],
) {
    let last = offset + coefficients.len() - 1;
    for i in offset..last {
        form[(i + 1, i)] = BigRational::one();
    }
    for (i, coefficient) in coefficients.iter().enumerate() {
        form[(offset + i, last)] = -coefficient;
    }
}

fn write_cyclic_basis(
    basis: &mut DenseMatrix<BigRational>,
    offset: usize,
    degree: usize,
    action: &DenseMatrix<BigRational>,
    left_inverse: &DenseMatrix<UniPolynomial>,
    column: usize,
) {
    // The cokernel map from Smith coordinates is U^-1. Evaluation sends
    // a polynomial column (q_j) to sum_j q_j(A)e_j in the original coordinates.
    let coefficients: Vec<_> = (0..action.rows())
        .map(|row| left_inverse[(row, column)].coefficients())
        .collect();
    let leading = coefficients
        .iter()
        .filter_map(|row| row.len().checked_sub(1))
        .max()
        .expect("a column of a unimodular matrix is nonzero");
    let mut current: Vec<_> = coefficients
        .iter()
        .map(|row| row.get(leading).cloned().unwrap_or_default())
        .collect();
    let mut next = vec![BigRational::zero(); action.rows()];
    for power in (0..leading).rev() {
        apply_matrix(action, &current, &mut next);
        for (value, row) in next.iter_mut().zip(&coefficients) {
            if let Some(coefficient) = row.get(power) {
                *value += coefficient;
            }
        }
        std::mem::swap(&mut current, &mut next);
    }
    for power in 0..degree {
        for (row, value) in current.iter().enumerate() {
            basis[(row, offset + power)].clone_from(value);
        }
        if power + 1 < degree {
            apply_matrix(action, &current, &mut next);
            std::mem::swap(&mut current, &mut next);
        }
    }
}

fn apply_matrix(
    matrix: &DenseMatrix<BigRational>,
    input: &[BigRational],
    output: &mut [BigRational],
) {
    for (row, value) in matrix.as_slice().chunks_exact(matrix.cols()).zip(output) {
        *value = row
            .iter()
            .zip(input)
            .map(|(entry, coordinate)| entry * coordinate)
            .sum();
    }
}

fn factor_elementary_divisors(
    invariants: &[UniPolynomial],
    limits: FactorizationLimits,
) -> Result<Vec<UniPolynomial>, FrobeniusError> {
    let variable = Symbol::new("symrs::frobenius");
    let mut divisors = Vec::new();
    for invariant in invariants {
        let degree = invariant.coefficients().len() - 1;
        u32::try_from(degree).map_err(|_| FrobeniusError::PolynomialDegreeOutOfRange { degree })?;
        let result = match factor_univariate_polynomial_with_limits(
            &invariant.to_polynomial(&variable),
            limits,
        )? {
            FactorizationOutcome::Complete(result) => result,
            FactorizationOutcome::ResourceExhausted(bound) => {
                return Err(FrobeniusError::FactorizationLimit {
                    resource: bound.resource,
                    limit: bound.limit,
                });
            }
            FactorizationOutcome::Zero | FactorizationOutcome::Unsupported(_) => {
                unreachable!("invariant factors are nonzero and univariate")
            }
        };
        for factor in result.factors() {
            let irreducible =
                UniPolynomial::from_polynomial(factor.polynomial(), &variable, degree)
                    .expect("the factor has the input variable and no greater degree");
            let mut power = irreducible.clone();
            for _ in 1..factor.multiplicity() {
                power *= &irreducible;
            }
            divisors.push(power);
        }
    }
    Ok(divisors)
}

fn invert_basis(basis: &DenseMatrix<BigRational>) -> DenseMatrix<BigRational> {
    let n = basis.rows();
    let mut augmented: Vec<Vec<_>> = (0..n)
        .map(|row| {
            basis.as_slice()[row * n..(row + 1) * n]
                .iter()
                .cloned()
                .chain((0..n).map(|col| {
                    if row == col {
                        BigRational::one()
                    } else {
                        BigRational::zero()
                    }
                }))
                .collect()
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n)
            .find(|&row| !augmented[row][col].is_zero())
            .expect("the cyclic vectors form a basis");
        augmented.swap(col, pivot);
        let (above, remaining) = augmented.split_at_mut(col);
        let (pivot_row, below) = remaining.split_first_mut().expect("the pivot row exists");
        let inverse_pivot = pivot_row[col].recip();
        pivot_row[col] = BigRational::one();
        let pivot_tail = &mut pivot_row[col + 1..];
        for value in pivot_tail.iter_mut() {
            *value *= &inverse_pivot;
        }
        for row in above.iter_mut().chain(below) {
            if !row[col].is_zero() {
                let multiplier = std::mem::take(&mut row[col]);
                for (value, pivot_value) in row[col + 1..].iter_mut().zip(pivot_tail.iter()) {
                    *value -= &multiplier * pivot_value;
                }
            }
        }
    }
    let entries = augmented
        .into_iter()
        .flat_map(|row| row.into_iter().skip(n))
        .collect();
    DenseMatrix::new(n, n, entries).expect("the inverse has the basis matrix shape")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rational(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn square<const N: usize>(values: [[i32; N]; N]) -> DenseMatrix<BigRational> {
        DenseMatrix::new(N, N, values.into_iter().flatten().map(rational).collect()).unwrap()
    }

    fn polynomial(values: &[i32]) -> UniPolynomial {
        UniPolynomial::from_coefficients(values.iter().copied().map(rational))
    }

    fn assert_similarity(a: &DenseMatrix<BigRational>, form: &RationalCanonicalForm) {
        let n = a.rows();
        let mut identity = DenseMatrix::new(n, n, vec![BigRational::zero(); n * n]).unwrap();
        for i in 0..n {
            identity[(i, i)] = BigRational::one();
        }
        assert_eq!(form.p_inv.multiply(&form.p).unwrap(), identity);
        assert_eq!(form.p.multiply(&form.p_inv).unwrap(), identity);
        assert_eq!(
            form.p_inv.multiply(a).unwrap().multiply(&form.p).unwrap(),
            form.f
        );
    }

    #[test]
    fn frobenius_splits_irreducible_powers_and_certifies_exact_similarity() {
        let a = square([
            [1, 1, 3, 0, 1],
            [0, 1, -3, 0, -3],
            [0, 0, 0, -1, 1],
            [0, 0, 1, 0, 3],
            [0, 0, 0, 0, 1],
        ]);
        let form = rational_canonical_form(&a).unwrap();
        assert_eq!(
            form.invariant_factors,
            [polynomial(&[-1, 1]), polynomial(&[1, -2, 2, -2, 1])]
        );
        assert_eq!(
            form.elementary_divisors,
            [
                polynomial(&[-1, 1]),
                polynomial(&[1, -2, 1]),
                polynomial(&[1, 0, 1])
            ]
        );
        assert_eq!(
            form.f,
            square([
                [1, 0, 0, 0, 0],
                [0, 0, 0, 0, -1],
                [0, 1, 0, 0, 2],
                [0, 0, 1, 0, -2],
                [0, 0, 0, 1, 2],
            ])
        );
        assert_similarity(&a, &form);
    }

    #[test]
    fn frobenius_matches_the_characteristic_polynomial_for_small_matrices() {
        for a in -1..=1 {
            for b in -1..=1 {
                for c in -1..=1 {
                    for d in -1..=1 {
                        let input = square([[a, b], [c, d]]);
                        let form = rational_canonical_form(&input).unwrap();
                        let expected = if a == d && b == 0 && c == 0 {
                            vec![polynomial(&[-a, 1]); 2]
                        } else {
                            vec![polynomial(&[a * d - b * c, -a - d, 1])]
                        };
                        assert_eq!(form.invariant_factors, expected, "matrix {input:?}");
                        assert_similarity(&input, &form);
                    }
                }
            }
        }
    }

    #[test]
    fn frobenius_uses_exact_rational_coefficients() {
        let half = BigRational::new(1.into(), 2.into());
        let a = DenseMatrix::new(
            2,
            2,
            vec![
                half.clone(),
                BigRational::one(),
                BigRational::zero(),
                half.clone(),
            ],
        )
        .unwrap();
        let form = rational_canonical_form(&a).unwrap();
        let expected =
            UniPolynomial::from_coefficients([&half * &half, -(&half + &half), BigRational::one()]);
        assert_eq!(form.elementary_divisors, std::slice::from_ref(&expected));
        assert_eq!(form.invariant_factors, [expected]);
        assert_similarity(&a, &form);
    }

    #[test]
    fn frobenius_handles_empty_and_rejects_rectangular_matrices() {
        let empty = square([]);
        let form = rational_canonical_form(&empty).unwrap();
        assert!(form.invariant_factors.is_empty());
        assert!(form.elementary_divisors.is_empty());
        assert_similarity(&empty, &form);
        assert!(matches!(
            rational_canonical_form(&DenseMatrix::new(0, 1, vec![]).unwrap()),
            Err(FrobeniusError::NonSquare { rows: 0, cols: 1 })
        ));
    }

    #[test]
    fn frobenius_reports_elementary_divisor_factorization_limits() {
        let a = square([[0, -1], [1, 0]]);
        let limits = FactorizationLimits {
            max_degree: 1,
            ..FactorizationLimits::default()
        };
        assert!(matches!(
            rational_canonical_form_with_limits(&a, NormalFormLimits::default(), limits),
            Err(FrobeniusError::FactorizationLimit {
                resource: FactorizationResource::Degree,
                limit: 1,
            })
        ));
    }
}
