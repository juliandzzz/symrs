//! Exact Schur and SVD formulas using rational comparisons and real radicals.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::{Expr, ExprError, int};
use thiserror::Error;

use super::DenseMatrix;

/// Exact factors of a real 2×2 matrix, `A = Q T Qᵀ`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactRealSchur {
    pub q: DenseMatrix<Expr>,
    pub t: DenseMatrix<Expr>,
    /// When true, `T` consists of a single block for a conjugate eigenvalue pair.
    pub has_complex_pair: bool,
}

/// Exact factors of a real 2×2 matrix, `A = U diag(σ) Vᵀ`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactSvd {
    pub u: DenseMatrix<Expr>,
    /// Nonnegative exact singular values in descending order.
    pub singular_values: [Expr; 2],
    pub v_t: DenseMatrix<Expr>,
}

/// Failure to construct a symbolic 2×2 decomposition.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExactDecompositionError {
    #[error("exact decomposition requires a 2 × 2 matrix, got {rows} × {cols}")]
    NotTwoByTwo { rows: usize, cols: usize },
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Computes real Schur factors of a 2×2 rational matrix as exact expressions.
///
/// For a nonreal pair, `Q = I` and `T = A` is the admissible 2×2 real block.
/// Eigenvalue classification and all branches use exact rational tests.
pub fn exact_real_schur_2x2(
    input: &DenseMatrix<BigRational>,
) -> Result<ExactRealSchur, ExactDecompositionError> {
    let [a, b, c, d] = rational_entries(input)?;
    let difference = a - d;
    let discriminant = &difference * &difference + (b * c) * BigInt::from(4);
    let has_complex_pair = discriminant.is_negative();
    if c.is_zero() || has_complex_pair {
        return Ok(ExactRealSchur {
            q: rotation(int(1), int(0)),
            t: matrix_2x2([a, b, c, d].map(rational)),
            has_complex_pair,
        });
    }

    let half_trace = Expr::from((a + d) * half_exponent());
    let root = Expr::mul([half(), square_root(Expr::from(discriminant))?]);
    let component = Expr::add([Expr::from(difference.abs() * half_exponent()), root.clone()]);
    let vector = if difference.is_negative() {
        [rational(b), component]
    } else {
        [component, rational(c)]
    };
    let [x, y] = normalize_nonzero(vector)?;
    let lambda = Expr::add([half_trace.clone(), root.clone()]);
    let other = Expr::add([half_trace, negate(root)]);
    // The skew part is invariant under the chosen orientation-preserving rotation.
    let t = matrix_2x2([lambda, Expr::from(b - c), int(0), other]);
    Ok(ExactRealSchur {
        q: rotation(x, y),
        t,
        has_complex_pair,
    })
}

/// Computes exact SVD factors of a 2×2 rational matrix by diagonalizing `Aᵀ A`.
///
/// Handles rank zero, rank one, and repeated singular values without rounding
/// or generic-pivot assumptions. All radicals are principal real roots.
pub fn exact_svd_2x2(
    input: &DenseMatrix<BigRational>,
) -> Result<ExactSvd, ExactDecompositionError> {
    let [a, b, c, d] = rational_entries(input)?;
    let g11 = a * a + c * c;
    let g12 = a * b + c * d;
    let g22 = b * b + d * d;
    if g11.is_zero() && g22.is_zero() {
        let identity = rotation(int(1), int(0));
        return Ok(ExactSvd {
            u: identity.clone(),
            singular_values: [int(0), int(0)],
            v_t: identity,
        });
    }

    let (lambda, [x, y]) = largest_gram_pair(g11, g12, g22)?;
    let sigma = square_root(lambda)?;
    let inverse = Expr::pow(sigma.clone(), -1)?.without_conditions();
    let v_t = rotation(x.clone(), y.clone()).transpose();
    let left_x = Expr::mul([linear_combination(a, &x, b, &y), inverse.clone()]);
    let left_y = Expr::mul([linear_combination(c, &x, d, &y), inverse.clone()]);
    let determinant = a * d - b * c;
    let second = Expr::mul([Expr::from(determinant.abs()), inverse]);
    let u = if determinant.is_negative() {
        matrix_2x2([left_x.clone(), left_y.clone(), left_y, negate(left_x)])
    } else {
        rotation(left_x, left_y)
    };
    Ok(ExactSvd {
        u,
        singular_values: [sigma, second],
        v_t,
    })
}

fn largest_gram_pair(
    a: BigRational,
    b: BigRational,
    d: BigRational,
) -> Result<(Expr, [Expr; 2]), ExprError> {
    if b.is_zero() {
        return Ok(if a >= d {
            (Expr::from(a), [int(1), int(0)])
        } else {
            (Expr::from(d), [int(0), int(1)])
        });
    }
    let diff = &a - &d;
    let twice_b = &b + &b;
    let root = square_root(Expr::from(&diff * &diff + &twice_b * &twice_b))?;
    let component = Expr::add([Expr::from(diff.abs()), root.clone()]);
    let vector = if diff.is_negative() {
        [Expr::from(twice_b), component]
    } else {
        [component, Expr::from(twice_b)]
    };
    let lambda = Expr::mul([half(), Expr::add([Expr::from(a + d), root])]);
    let vector = normalize_nonzero(vector)?;
    Ok((lambda, vector))
}

fn normalize_nonzero([x, y]: [Expr; 2]) -> Result<[Expr; 2], ExprError> {
    let norm_squared = Expr::add([Expr::pow(x.clone(), 2)?, Expr::pow(y.clone(), 2)?]);
    let inverse_norm = Expr::pow_rational(norm_squared, -half_exponent())?.without_conditions();
    Ok([x, y].map(|entry| Expr::mul([entry, inverse_norm.clone()])))
}

fn linear_combination(a: &BigRational, x: &Expr, b: &BigRational, y: &Expr) -> Expr {
    Expr::add([
        Expr::mul([rational(a), x.clone()]),
        Expr::mul([rational(b), y.clone()]),
    ])
}

fn rational_entries(
    input: &DenseMatrix<BigRational>,
) -> Result<[&BigRational; 4], ExactDecompositionError> {
    if (input.rows(), input.cols()) != (2, 2) {
        return Err(ExactDecompositionError::NotTwoByTwo {
            rows: input.rows(),
            cols: input.cols(),
        });
    }
    Ok(std::array::from_fn(|i| &input.as_slice()[i]))
}

fn matrix_2x2(entries: [Expr; 4]) -> DenseMatrix<Expr> {
    DenseMatrix::new(2, 2, Vec::from(entries)).expect("four entries fit a 2 × 2 matrix")
}

fn rotation(x: Expr, y: Expr) -> DenseMatrix<Expr> {
    matrix_2x2([x.clone(), negate(y.clone()), y, x])
}

fn square_root(value: Expr) -> Result<Expr, ExprError> {
    // Each radicand is proved nonnegative by the rational branch or Gram identity.
    Ok(Expr::pow_rational(value, half_exponent())?.without_conditions())
}

fn half_exponent() -> BigRational {
    BigRational::new(1.into(), 2.into())
}

fn half() -> Expr {
    Expr::from(half_exponent())
}

fn rational(value: &BigRational) -> Expr {
    Expr::from(value.clone())
}

fn negate(value: Expr) -> Expr {
    Expr::mul([int(-1), value])
}
