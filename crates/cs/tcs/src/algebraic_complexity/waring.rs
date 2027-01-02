//! Binary catalecticants and the Sylvester apolarity rank test.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{RationalFunction, RationalFunctionMatrix, UniPolynomial};

use super::{ExactWork, matrix_error};
use crate::{TcsError, TcsLimits};

/// A squarefree apolar form witnessing the Waring rank over the algebraic closure of Q.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BinaryWaringCertificate {
    /// Coefficients of `U^(r-j)V^j` in ascending `j`, including trailing zeros
    /// (which encode roots at infinity). `U` and `V` act as ordinary derivatives.
    pub apolar_form: Vec<BigRational>,
}

impl BinaryWaringCertificate {
    /// The claimed minimal number of powers of linear forms over the algebraic closure of Q.
    pub fn rank(&self) -> usize {
        self.apolar_form.len().saturating_sub(1)
    }

    /// Verifies squarefreeness, annihilation and minimality for the given binary form.
    pub fn verify(
        &self,
        coefficients: &[BigRational],
        limits: TcsLimits,
    ) -> Result<bool, TcsError> {
        let mut work = ExactWork::new(limits);
        let normalized = normalize(coefficients, &mut work)?;
        let width = self.apolar_form.len();
        let rank = self.rank();
        if width == 0 || rank > normalized.len() {
            return Ok(false);
        }
        work.require_space(width)?;
        work.charge(&[width])?;
        let Some(apolar) = self
            .apolar_form
            .iter()
            .map(canonical_rational)
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(false);
        };
        if !is_squarefree(&apolar, &mut work)? {
            return Ok(false);
        }
        let rows = normalized.len().saturating_sub(rank);
        work.charge(&[rows, width])?;
        if (0..rows).any(|i| !dot(&normalized[i..i + width], &apolar).is_zero()) {
            return Ok(false);
        }
        if normalized.iter().all(Zero::is_zero) {
            return Ok(rank == 0);
        }
        let minimum = minimal_apolar_kernel(&normalized, &mut work)?;
        let generator = basis_vector(&minimum, 0, &mut work)?;
        Ok(rank == sylvester_rank(normalized.len(), &generator, &mut work)?)
    }
}

/// For `f = sum_i a_i x^(d-i)y^i`, returns the Hankel matrix
/// `C_order[i,j] = a_(i+j) / binom(d, i+j)` of shape
/// `max(d + 1 - order, 0) × (order + 1)`. It represents the order-`order`
/// apolar derivative map in a scaled output basis.
/// A coefficient slice is nonempty and has length `d + 1`, including zeros.
pub fn binary_catalecticant(
    coefficients: &[BigRational],
    order: usize,
    limits: TcsLimits,
) -> Result<RationalFunctionMatrix, TcsError> {
    let mut work = ExactWork::new(limits);
    let normalized = normalize(coefficients, &mut work)?;
    catalecticant(&normalized, order, &mut work)
}

/// Computes the exact Waring rank of a rational binary form over the algebraic
/// closure of Q. The input coefficient order is that of [`binary_catalecticant`].
/// The witness is a squarefree form in the apolar ideal, not a decomposition
/// over Q. The rank of the zero form is zero.
pub fn binary_waring_rank(
    coefficients: &[BigRational],
    limits: TcsLimits,
) -> Result<BinaryWaringCertificate, TcsError> {
    let mut work = ExactWork::new(limits);
    let normalized = normalize(coefficients, &mut work)?;
    if normalized.iter().all(Zero::is_zero) {
        return Ok(BinaryWaringCertificate {
            apolar_form: vec![BigRational::one()],
        });
    }
    let minimum = minimal_apolar_kernel(&normalized, &mut work)?;
    let least = basis_vector(&minimum, 0, &mut work)?;
    if is_squarefree(&least, &mut work)? {
        return Ok(BinaryWaringCertificate { apolar_form: least });
    }
    let rank = complementary_degree(normalized.len(), least.len() - 1);
    let kernel = if rank + 1 == minimum.rows() {
        minimum
    } else {
        apolar_kernel(&normalized, rank, &mut work)?
    };
    let other = complementary_generator(&least, &kernel, &mut work)?;
    let apolar_form = squarefree_pencil_member(&least, other, &mut work)?;
    Ok(BinaryWaringCertificate { apolar_form })
}

fn normalize(
    coefficients: &[BigRational],
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, TcsError> {
    let width = coefficients.len();
    let degree = width
        .checked_sub(1)
        .ok_or(TcsError::InvalidInput("empty binary form"))?;
    work.require_space(width)?;
    work.charge(&[width])?;
    let mut binomial = BigInt::one();
    coefficients
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let a = canonical_rational(a).ok_or(TcsError::InvalidInput(
                "binary coefficient has zero denominator",
            ))?;
            let normalized = a / &binomial;
            binomial = (&binomial * (degree - i)) / (i + 1);
            Ok(normalized)
        })
        .collect()
}

fn canonical_rational(value: &BigRational) -> Option<BigRational> {
    (!value.denom().is_zero())
        .then(|| BigRational::new(value.numer().clone(), value.denom().clone()))
}

fn catalecticant(
    normalized: &[BigRational],
    order: usize,
    work: &mut ExactWork,
) -> Result<RationalFunctionMatrix, TcsError> {
    let rows = normalized.len().saturating_sub(order);
    let columns = order
        .checked_add(1)
        .ok_or(TcsError::LimitExceeded("catalecticant order"))?;
    work.require_space(columns)?;
    work.charge_matrix(rows, columns)?;
    let entries = (0..rows)
        .flat_map(|i| &normalized[i..i + columns])
        .cloned()
        .map(RationalFunction::from_rational)
        .collect();
    RationalFunctionMatrix::new(rows, columns, entries).map_err(matrix_error)
}

fn minimal_apolar_kernel(
    normalized: &[BigRational],
    work: &mut ExactWork,
) -> Result<RationalFunctionMatrix, TcsError> {
    let mut low = 1;
    let mut high = normalized.len().div_ceil(2);
    // Kernel existence is monotone: multiplying an annihilator by U preserves it.
    while low < high {
        let order = low + (high - low) / 2;
        let matrix = catalecticant(normalized, order, work)?;
        work.charge_elimination(matrix.rows(), matrix.columns())?;
        if matrix.rank().map_err(matrix_error)? < matrix.columns() {
            high = order;
        } else {
            low = order + 1;
        }
    }
    apolar_kernel(normalized, low, work)
}

fn apolar_kernel(
    normalized: &[BigRational],
    order: usize,
    work: &mut ExactWork,
) -> Result<RationalFunctionMatrix, TcsError> {
    let matrix = catalecticant(normalized, order, work)?;
    let columns = matrix.columns();
    work.charge_elimination(matrix.rows(), columns)?;
    work.charge_matrix(columns, columns)?;
    matrix.nullspace_basis().map_err(matrix_error)
}

fn basis_vector(
    matrix: &RationalFunctionMatrix,
    col: usize,
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, TcsError> {
    work.charge(&[matrix.rows()])?;
    (0..matrix.rows())
        .map(|i| {
            matrix
                .get(i, col)
                .and_then(RationalFunction::as_rational)
                .ok_or(TcsError::Unsupported(
                    "expected a rational apolar basis vector",
                ))
        })
        .collect()
}

fn sylvester_rank(
    width: usize,
    minimum: &[BigRational],
    work: &mut ExactWork,
) -> Result<usize, TcsError> {
    let degree = minimum.len() - 1;
    if is_squarefree(minimum, work)? {
        Ok(degree)
    } else {
        Ok(complementary_degree(width, degree))
    }
}

fn complementary_degree(width: usize, degree: usize) -> usize {
    // The apolar ideal is a complete intersection with generator degrees summing to d + 2.
    width - degree + 1
}

fn complementary_generator(
    least: &[BigRational],
    kernel: &RationalFunctionMatrix,
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, TcsError> {
    let f = UniPolynomial::from_coefficients(least.iter().cloned());
    let least_has_infinity = least.last().is_some_and(Zero::is_zero);
    for column in 0..kernel.columns() {
        let other = basis_vector(kernel, column, work)?;
        if least_has_infinity && other.last().is_some_and(Zero::is_zero) {
            continue;
        }
        let g = UniPolynomial::from_coefficients(other.iter().cloned());
        if gcd_degree(&f, &g, kernel.rows(), work)? == Some(0) {
            return Ok(other);
        }
    }
    Err(TcsError::Unsupported(
        "coprime Sylvester generator absent from apolar basis",
    ))
}

fn squarefree_pencil_member(
    least: &[BigRational],
    other: Vec<BigRational>,
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, TcsError> {
    if is_squarefree(&other, work)? {
        return Ok(other);
    }
    let lifted = lift_coprime(least, &other, work)?;
    // A coprime pencil has a nonzero discriminant in characteristic zero.
    // Its degree in the pencil parameter is at most 2r - 2 for binary r-ics.
    let degree = other.len() - 1;
    let trials = (degree - 1)
        .checked_mul(2)
        .and_then(|d| d.checked_add(1))
        .ok_or(TcsError::LimitExceeded("apolar pencil trials"))?;
    work.charge(&[trials])?;
    for t in 1..=trials {
        work.charge(&[other.len()])?;
        let t = BigInt::from(t);
        let candidate = other
            .iter()
            .zip(&lifted)
            .map(|(b, a)| b + a * &t)
            .collect::<Vec<_>>();
        if is_squarefree(&candidate, work)? {
            return Ok(candidate);
        }
    }
    Err(TcsError::Unsupported(
        "no squarefree member in the coprime apolar pencil",
    ))
}

fn lift_coprime(
    least: &[BigRational],
    other: &[BigRational],
    work: &mut ExactWork,
) -> Result<Vec<BigRational>, TcsError> {
    let width = other.len();
    let extra_degree = width - least.len();
    if extra_degree == 0 {
        work.charge(&[width])?;
        return Ok(least.to_vec());
    }
    let g = UniPolynomial::from_coefficients(other.iter().cloned());
    let mut linear = None;
    for root in 0..width {
        work.charge(&[width])?;
        let root = BigRational::from_integer(root.into());
        if !g.evaluate(&root).is_zero() {
            linear = Some(UniPolynomial::from_coefficients([
                -root,
                BigRational::one(),
            ]));
            break;
        }
    }
    let linear = linear.ok_or(TcsError::Unsupported(
        "failed to avoid the roots of an apolar form",
    ))?;
    work.charge(&[width, extra_degree, 2])?;
    let mut lifted = UniPolynomial::from_coefficients(least.iter().cloned());
    for _ in 0..extra_degree {
        lifted *= &linear;
    }
    let mut coefficients = lifted.coefficients().to_vec();
    coefficients.resize(width, BigRational::zero());
    Ok(coefficients)
}

fn is_squarefree(homogeneous: &[BigRational], work: &mut ExactWork) -> Result<bool, TcsError> {
    work.charge(&[homogeneous.len()])?;
    let p = UniPolynomial::from_coefficients(homogeneous.iter().cloned());
    let Some(degree) = p.degree() else {
        return Ok(false);
    };
    let homogeneous_degree = homogeneous.len() - 1;
    if homogeneous_degree - degree > 1 {
        return Ok(false);
    }
    Ok(gcd_degree(&p, &p.derivative(), homogeneous.len(), work)? == Some(0))
}

fn gcd_degree(
    f: &UniPolynomial,
    g: &UniPolynomial,
    width: usize,
    work: &mut ExactWork,
) -> Result<Option<usize>, TcsError> {
    work.charge(&[width, width, 2])?;
    Ok(f.gcd(g).degree())
}

fn dot(left: &[BigRational], right: &[BigRational]) -> BigRational {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}
