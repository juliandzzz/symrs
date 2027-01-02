//! Exact 2×2 formulas for rational inputs and checked floating-point decompositions.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::{Expr, ExprError, int};
use thiserror::Error;

use super::{DenseMatrix, MatrixShapeError};

/// Acceptance tolerances and iteration budget for approximate decompositions.
#[derive(Clone, Copy, Debug)]
pub struct DecompositionOptions {
    residual_tolerance: f64,
    orthogonality_tolerance: f64,
    max_iterations: usize,
}

impl Default for DecompositionOptions {
    fn default() -> Self {
        Self {
            residual_tolerance: 1e-12,
            orthogonality_tolerance: 1e-12,
            max_iterations: 1_024,
        }
    }
}

impl DecompositionOptions {
    /// Sets the maximum relative Frobenius reconstruction residual.
    #[must_use]
    pub const fn with_residual_tolerance(mut self, tolerance: f64) -> Self {
        self.residual_tolerance = tolerance;
        self
    }

    /// Sets the maximum Frobenius defect of an orthonormal factor.
    #[must_use]
    pub const fn with_orthogonality_tolerance(mut self, tolerance: f64) -> Self {
        self.orthogonality_tolerance = tolerance;
        self
    }

    /// Caps Schur QR steps between deflations, or SVD Jacobi sweeps in total.
    /// Zero permits only an input requiring no such steps.
    #[must_use]
    pub const fn with_max_iterations(mut self, iterations: usize) -> Self {
        self.max_iterations = iterations;
        self
    }

    fn validate(self) -> Result<(), NumericDecompositionError> {
        symrs_core::check_cancelled()?;
        if [self.residual_tolerance, self.orthogonality_tolerance]
            .into_iter()
            .all(|tolerance| tolerance.is_finite() && tolerance >= 0.0)
        {
            Ok(())
        } else {
            Err(NumericDecompositionError::InvalidTolerance)
        }
    }

    fn check_accuracy(
        self,
        accuracy: DecompositionAccuracy,
    ) -> Result<DecompositionAccuracy, NumericDecompositionError> {
        if accuracy.relative_residual <= self.residual_tolerance
            && accuracy.orthogonality_error <= self.orthogonality_tolerance
        {
            Ok(accuracy)
        } else {
            Err(NumericDecompositionError::AccuracyNotMet {
                accuracy,
                residual_tolerance: self.residual_tolerance,
                orthogonality_tolerance: self.orthogonality_tolerance,
            })
        }
    }
}

/// Measured floating-point errors of the returned factors, not exact certificates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecompositionAccuracy {
    /// `‖A − reconstructed A‖_F / ‖A‖_F`, with denominator one for zero input.
    pub relative_residual: f64,
    /// The largest `‖QᵀQ − I‖_F` among the (column-wise) orthonormal factors.
    pub orthogonality_error: f64,
}

/// Input, convergence, representation, or accuracy failure in a numeric decomposition.
#[derive(Clone, Copy, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum NumericDecompositionError {
    /// The caller interrupted the computation or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("decomposition requires a square matrix, got {rows} × {cols}")]
    NotSquare { rows: usize, cols: usize },
    #[error("incompatible matrix or vector dimensions")]
    DimensionMismatch,
    #[error("matrix is singular or rank deficient")]
    Singular,
    #[error("matrix is not positive definite")]
    NotPositiveDefinite,
    #[error("matrix is not Hermitian")]
    NotHermitian,
    #[error("input entry ({row}, {col}) is not finite")]
    NonFiniteInput { row: usize, col: usize },
    #[error("decomposition tolerances must be finite and nonnegative")]
    InvalidTolerance,
    #[error("decomposition did not converge within its iteration limit ({limit})")]
    NonConvergence { limit: usize },
    #[error("decomposition factors contain a non-finite value")]
    NonFiniteFactor,
    #[error(
        "decomposition accuracy {accuracy:?} exceeds tolerances ({residual_tolerance}, {orthogonality_tolerance})"
    )]
    AccuracyNotMet {
        accuracy: DecompositionAccuracy,
        residual_tolerance: f64,
        orthogonality_tolerance: f64,
    },
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
}

/// Scale at which to compute and verify the factors. Dividing by the maximum
/// magnitude (rather than multiplying by its reciprocal) admits subnormals.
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

/// Approximate real Schur factors, `A ≈ Q T Qᵀ`.
#[derive(Clone, Debug, PartialEq)]
pub struct RealSchur {
    /// Approximately orthogonal change of basis.
    pub q: DenseMatrix<f64>,
    /// Upper quasi-triangular factor: paired nonreal eigenvalues occupy 2×2 blocks.
    pub t: DenseMatrix<f64>,
    /// Errors measured against the input from the returned factors.
    pub accuracy: DecompositionAccuracy,
}

/// Computes a checked real Schur decomposition of a finite square matrix.
///
/// Diagonal blocks are not sorted or standardized. The normwise checks do not
/// bound forward eigenvalue errors, including the classification near repeated roots.
pub fn real_schur(
    input: &DenseMatrix<f64>,
    options: DecompositionOptions,
) -> Result<RealSchur, NumericDecompositionError> {
    let n = input.rows();
    if n != input.cols() {
        return Err(NumericDecompositionError::NotSquare {
            rows: n,
            cols: input.cols(),
        });
    }
    options.validate()?;
    let scale = input_scale(input)?;
    let mut h = DenseMatrix::from_fn(n, n, |i, j| input[(i, j)] / scale)?;
    let mut q = DenseMatrix::from_fn(n, n, |i, j| f64::from(i == j))?;
    reduce_hessenberg(&mut h, &mut q)?;
    reduce_schur(&mut h, &mut q, options.max_iterations)?;

    let t = DenseMatrix::from_fn(n, n, |i, j| h[(i, j)] * scale)?;
    require_finite(t.as_slice())?;
    require_finite(q.as_slice())?;
    let qt = DenseMatrix::from_fn(n, n, |i, j| {
        (0..n).fold(0.0, |sum, k| q[(i, k)].mul_add(t[(k, j)] / scale, sum))
    })?;
    let relative_residual = reconstruction_residual(input, scale, |row, col| {
        (0..n).fold(0.0, |sum, k| qt[(row, k)].mul_add(q[(col, k)], sum))
    });
    let accuracy = options.check_accuracy(DecompositionAccuracy {
        relative_residual,
        orthogonality_error: orthogonality_error(&q),
    })?;
    Ok(RealSchur { q, t, accuracy })
}

fn reduce_hessenberg(
    h: &mut DenseMatrix<f64>,
    q: &mut DenseMatrix<f64>,
) -> Result<(), NumericDecompositionError> {
    let n = h.rows();
    let mut work = vec![0.0; n];
    for col in 0..n.saturating_sub(2) {
        symrs_core::check_cancelled()?;
        let start = col + 1;
        let reflector = &mut work[..n - start];
        for (i, entry) in reflector.iter_mut().enumerate() {
            *entry = h[(start + i, col)];
        }
        if householder(reflector) {
            reflect_similarity(h, q, start, col, reflector);
            for row in start + 1..n {
                h[(row, col)] = 0.0;
            }
        }
    }
    Ok(())
}

fn reduce_schur(
    h: &mut DenseMatrix<f64>,
    q: &mut DenseMatrix<f64>,
    limit: usize,
) -> Result<(), NumericDecompositionError> {
    let mut end = h.rows();
    let mut active_start = 0;
    let mut steps = 0;
    while end > 1 {
        symrs_core::check_cancelled()?;
        let start = (1..end).rev().find(|&i| can_deflate(h, i)).unwrap_or(0);
        if start > 0 {
            h[(start, start - 1)] = 0.0;
        }
        if end - start <= 2 {
            if end - start == 2 {
                finish_two_by_two(h, q, start);
            }
            end = start;
            steps = 0;
            active_start = 0;
            continue;
        }
        if start != active_start {
            active_start = start;
            steps = 0;
        }
        if steps == limit {
            return Err(NumericDecompositionError::NonConvergence { limit });
        }
        steps += 1;
        francis_step(h, q, start, end, steps.is_multiple_of(10));
    }
    Ok(())
}

fn can_deflate(h: &DenseMatrix<f64>, i: usize) -> bool {
    let sub = h[(i, i - 1)].abs();
    if sub == 0.0 {
        return true;
    }
    let a = h[(i - 1, i - 1)];
    let d = h[(i, i)];
    let eps = 8.0 * f64::EPSILON;
    if sub > eps * (a.abs() + d.abs()) {
        return false;
    }
    // The local nonnormality test prevents discarding a tiny subdiagonal
    // paired with a large superdiagonal across nearly equal diagonal entries.
    let sup = h[(i - 1, i)].abs();
    let off_hi = sup.max(sub);
    let off_lo = sup.min(sub);
    let diagonal_difference = (a - d).abs();
    let diag_hi = d.abs().max(diagonal_difference);
    let diag_lo = d.abs().min(diagonal_difference);
    let scale = off_hi.max(diag_hi);
    off_lo * (off_hi / scale) <= eps * (diag_lo * (diag_hi / scale))
}

fn finish_two_by_two(h: &mut DenseMatrix<f64>, q: &mut DenseMatrix<f64>, i: usize) {
    let j = i + 1;
    let b = h[(i, j)];
    let c = h[(j, i)];
    let half_diff = (h[(i, i)] - h[(j, j)]) * 0.5;
    let cross = b.abs().sqrt() * c.abs().sqrt();
    let root = if b.is_sign_negative() == c.is_sign_negative() {
        half_diff.hypot(cross)
    } else {
        if half_diff.abs() < cross {
            return;
        }
        (half_diff.abs() - cross).sqrt() * (half_diff.abs() + cross).sqrt()
    };
    let offset = root.copysign(half_diff);
    let first = (b, offset - half_diff);
    let second = (offset + half_diff, c);
    let scale = first
        .0
        .abs()
        .max(first.1.abs())
        .max(second.0.abs())
        .max(second.1.abs());
    let first = (first.0 / scale, first.1 / scale);
    let second = (second.0 / scale, second.1 / scale);
    let first_norm = first.0.hypot(first.1);
    let second_norm = second.0.hypot(second.1);
    let ((x, y), norm) = if first_norm > second_norm {
        (first, first_norm)
    } else {
        (second, second_norm)
    };
    let cosine = x / norm;
    let sine = y / norm;
    for col in i..h.cols() {
        let x = h[(i, col)];
        let y = h[(j, col)];
        h[(i, col)] = sine.mul_add(y, cosine * x);
        h[(j, col)] = (-sine).mul_add(x, cosine * y);
    }
    rotate_columns(h, i, cosine, sine);
    rotate_columns(q, i, cosine, sine);
    h[(j, i)] = 0.0;
}

fn francis_step(
    h: &mut DenseMatrix<f64>,
    q: &mut DenseMatrix<f64>,
    start: usize,
    end: usize,
    exceptional: bool,
) {
    let mut vector = francis_seed(h, start, end);
    let mut width = 3;
    if exceptional || vector.iter().all(|&x| x == 0.0) {
        // A periodic exceptional single shift breaks cycles of the double shift.
        let bottom = end - 1;
        let shift = h[(bottom, bottom)]
            + 0.75 * (h[(bottom, bottom - 1)].abs() + h[(bottom - 1, bottom - 2)].abs());
        vector = [h[(start, start)] - shift, h[(start + 1, start)], 0.0];
        width = 2;
    }
    for k in start..end - 1 {
        let reflector = &mut vector[..width.min(end - k)];
        if k != start {
            for (i, x) in reflector.iter_mut().enumerate() {
                *x = h[(k + i, k - 1)];
            }
        }
        let first_col = if k == start { start } else { k - 1 };
        if householder(reflector) {
            reflect_similarity(h, q, k, first_col, reflector);
        }
        if k != start {
            for i in 1..reflector.len() {
                h[(k + i, k - 1)] = 0.0;
            }
        }
    }
}

fn francis_seed(h: &DenseMatrix<f64>, start: usize, end: usize) -> [f64; 3] {
    let bottom = end - 1;
    let previous = bottom - 1;
    let entries = [
        h[(start, start)],
        h[(start, start + 1)],
        h[(start + 1, start)],
        h[(start + 1, start + 1)],
        h[(start + 2, start + 1)],
        h[(previous, previous)],
        h[(previous, bottom)],
        h[(bottom, previous)],
        h[(bottom, bottom)],
    ];
    let scale = entries
        .iter()
        .fold(0.0_f64, |max, value| max.max(value.abs()));
    let [a, b, c, d, e, u, v, w, x] = entries.map(|value| value / scale);
    // First column of the trailing block's characteristic polynomial in H.
    [
        b.mul_add(c, (a - u).mul_add(a - x, -v * w)),
        c * ((a - u) + (d - x)),
        c * e,
    ]
}

fn householder(vector: &mut [f64]) -> bool {
    if vector[1..].iter().all(|&x| x == 0.0) {
        return false;
    }
    let scale = vector.iter().fold(0.0_f64, |max, x| max.max(x.abs()));
    for entry in &mut *vector {
        *entry /= scale;
    }
    let norm = vector.iter().fold(0.0_f64, |norm, &x| norm.hypot(x));
    vector[0] += norm.copysign(vector[0]);
    let norm = vector.iter().fold(0.0_f64, |norm, &x| norm.hypot(x));
    for entry in vector {
        *entry /= norm;
    }
    true
}

fn reflect_similarity(
    h: &mut DenseMatrix<f64>,
    q: &mut DenseMatrix<f64>,
    start: usize,
    first_col: usize,
    reflector: &[f64],
) {
    for col in first_col..h.cols() {
        let dot = reflector
            .iter()
            .enumerate()
            .fold(0.0, |sum, (i, &v)| v.mul_add(h[(start + i, col)], sum));
        for (i, &v) in reflector.iter().enumerate() {
            h[(start + i, col)] = (-2.0 * dot).mul_add(v, h[(start + i, col)]);
        }
    }
    reflect_columns(h, start, reflector);
    reflect_columns(q, start, reflector);
}

fn reflect_columns(matrix: &mut DenseMatrix<f64>, start: usize, reflector: &[f64]) {
    for row in 0..matrix.rows() {
        let dot = reflector
            .iter()
            .enumerate()
            .fold(0.0, |sum, (i, &v)| v.mul_add(matrix[(row, start + i)], sum));
        for (i, &v) in reflector.iter().enumerate() {
            matrix[(row, start + i)] = (-2.0 * dot).mul_add(v, matrix[(row, start + i)]);
        }
    }
}

fn rotate_columns(matrix: &mut DenseMatrix<f64>, i: usize, cosine: f64, sine: f64) {
    let j = i + 1;
    for row in 0..matrix.rows() {
        let x = matrix[(row, i)];
        let y = matrix[(row, j)];
        matrix[(row, i)] = sine.mul_add(y, cosine * x);
        matrix[(row, j)] = (-sine).mul_add(x, cosine * y);
    }
}

/// Approximate thin SVD, `A ≈ U diag(σ) Vᵀ`.
#[derive(Clone, Debug, PartialEq)]
pub struct ThinSvd {
    /// `m × min(m, n)` matrix with approximately orthonormal columns.
    pub u: DenseMatrix<f64>,
    /// Nonnegative approximations in descending order.
    pub singular_values: Vec<f64>,
    /// `min(m, n) × n` matrix with approximately orthonormal rows.
    pub v_t: DenseMatrix<f64>,
    /// Errors measured against the input from the returned factors.
    pub accuracy: DecompositionAccuracy,
}

/// Computes a checked thin singular value decomposition of a finite real matrix.
///
/// The checks are normwise: they do not bound the relative errors of individual
/// singular values, nor do zeros determine an exact rank.
pub fn thin_svd(
    input: &DenseMatrix<f64>,
    options: DecompositionOptions,
) -> Result<ThinSvd, NumericDecompositionError> {
    options.validate()?;
    let scale = input_scale(input)?;
    let size = input.rows().min(input.cols());
    let wide = input.rows() < input.cols();
    let mut columns = DenseMatrix::from_fn(size, input.rows().max(input.cols()), |i, j| {
        (if wide { input[(i, j)] } else { input[(j, i)] }) / scale
    })?;
    let mut right_t = DenseMatrix::from_fn(size, size, |i, j| f64::from(i == j))?;
    let norms = jacobi_sweeps(&mut columns, &mut right_t, options.max_iterations)?;

    let mut order: Vec<_> = (0..size).collect();
    order.sort_by(|&i, &j| {
        norms[j]
            .at_scale(scale)
            .total_cmp(&norms[i].at_scale(scale))
            .then_with(|| norms[i].is_zero().cmp(&norms[j].is_zero()))
    });
    let singular_values: Vec<_> = order.iter().map(|&i| norms[i].at_scale(scale)).collect();
    require_finite(&singular_values)?;
    let left = left_basis(&columns, &norms, &order)?;
    let right = DenseMatrix::from_fn(size, size, |i, j| right_t[(order[j], i)])?;
    require_finite(left.as_slice())?;
    require_finite(right.as_slice())?;

    let orthogonality_error = orthogonality_error(&left).max(orthogonality_error(&right));
    let (u, v_t) = if wide {
        (right, left.transpose())
    } else {
        (left, right.transpose())
    };
    // Measure using the rescaled (and rounded) singular values that actually leave this API.
    let normalized_values: Vec<_> = singular_values.iter().map(|value| value / scale).collect();
    let relative_residual = reconstruction_residual(input, scale, |row, col| {
        normalized_values
            .iter()
            .enumerate()
            .fold(0.0, |sum, (i, &sigma)| {
                (u[(row, i)] * sigma).mul_add(v_t[(i, col)], sum)
            })
    });
    let accuracy = options.check_accuracy(DecompositionAccuracy {
        relative_residual,
        orthogonality_error,
    })?;
    Ok(ThinSvd {
        u,
        singular_values,
        v_t,
        accuracy,
    })
}

fn jacobi_sweeps(
    columns: &mut DenseMatrix<f64>,
    right_t: &mut DenseMatrix<f64>,
    limit: usize,
) -> Result<Vec<RowNorm>, NumericDecompositionError> {
    let mut norms: Vec<_> = (0..columns.rows()).map(|i| row_norm(columns, i)).collect();
    let orthogonal = 8.0 * f64::EPSILON;
    for sweep in 0..=limit {
        symrs_core::check_cancelled()?;
        let mut rotated = false;
        for p in 0..columns.rows() {
            symrs_core::check_cancelled()?;
            for q in p + 1..columns.rows() {
                if norms[p].is_zero() || norms[q].is_zero() {
                    continue;
                }
                let correlation = (0..columns.cols()).fold(0.0, |sum, k| {
                    norms[p]
                        .normalize(columns[(p, k)])
                        .mul_add(norms[q].normalize(columns[(q, k)]), sum)
                });
                if correlation.abs() <= orthogonal {
                    continue;
                }
                if sweep == limit {
                    return Err(NumericDecompositionError::NonConvergence { limit });
                }
                let p_norm = norms[p].at_scale(1.0);
                let q_norm = norms[q].at_scale(1.0);
                let (cosine, sine) = jacobi_rotation(p_norm, q_norm, correlation);
                if p_norm.min(q_norm) < f64::MIN_POSITIVE || sine == 0.0 {
                    // A correlated subnormal direction cannot be reliably rotated
                    // in the scaled workspace. Deflate it; reconstruction is still checked.
                    let smaller = if p_norm < q_norm { p } else { q };
                    norms[smaller] = RowNorm::ZERO;
                    for k in 0..columns.cols() {
                        columns[(smaller, k)] = 0.0;
                    }
                } else {
                    rotate_rows(columns, p, q, cosine, sine);
                    rotate_rows(right_t, p, q, cosine, sine);
                    norms[p] = row_norm(columns, p);
                    norms[q] = row_norm(columns, q);
                }
                rotated = true;
            }
        }
        if !rotated {
            return Ok(norms);
        }
    }
    unreachable!("the final sweep returns before any rotation")
}

fn jacobi_rotation(p_norm: f64, q_norm: f64, correlation: f64) -> (f64, f64) {
    let ratio = p_norm.min(q_norm) / p_norm.max(q_norm);
    let gamma = ratio * correlation;
    let half_difference = 0.5 * (1.0 - ratio) * (1.0 + ratio);
    let delta = if q_norm >= p_norm {
        half_difference
    } else {
        -half_difference
    };
    let tangent = if delta == 0.0 {
        1.0_f64.copysign(gamma)
    } else {
        gamma / (delta + delta.hypot(gamma).copysign(delta))
    };
    let cosine = 1.0_f64.hypot(tangent).recip();
    (cosine, cosine * tangent)
}

fn rotate_rows(matrix: &mut DenseMatrix<f64>, p: usize, q: usize, cosine: f64, sine: f64) {
    for col in 0..matrix.cols() {
        let x = matrix[(p, col)];
        let y = matrix[(q, col)];
        matrix[(p, col)] = (-sine).mul_add(y, cosine * x);
        matrix[(q, col)] = sine.mul_add(x, cosine * y);
    }
}

fn row_norm(matrix: &DenseMatrix<f64>, row: usize) -> RowNorm {
    let scale = (0..matrix.cols()).fold(0.0_f64, |scale, col| scale.max(matrix[(row, col)].abs()));
    if scale == 0.0 {
        return RowNorm::ZERO;
    }
    let unit_norm = (0..matrix.cols())
        .fold(0.0, |sum, col| {
            let entry = matrix[(row, col)] / scale;
            entry.mul_add(entry, sum)
        })
        .sqrt();
    RowNorm { scale, unit_norm }
}

fn left_basis(
    columns: &DenseMatrix<f64>,
    norms: &[RowNorm],
    order: &[usize],
) -> Result<DenseMatrix<f64>, NumericDecompositionError> {
    let mut left = DenseMatrix::from_fn(columns.cols(), columns.rows(), |row, col| {
        let norm = norms[order[col]];
        if norm.is_zero() {
            0.0
        } else {
            norm.normalize(columns[(order[col], row)])
        }
    })?;
    let independent = order.partition_point(|&i| !norms[i].is_zero());
    for col in independent..left.cols() {
        complete_column(&mut left, col);
    }
    Ok(left)
}

fn complete_column(basis: &mut DenseMatrix<f64>, col: usize) {
    // Select the coordinate axis with largest projection into the complement.
    let pivot = (0..basis.rows())
        .map(|row| (row, (0..col).map(|k| basis[(row, k)].powi(2)).sum::<f64>()))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("a basis with an incomplete column has a nonzero row count")
        .0;
    basis[(pivot, col)] = 1.0;
    for _ in 0..2 {
        for k in 0..col {
            let projection = (0..basis.rows()).fold(0.0, |sum, row| {
                basis[(row, k)].mul_add(basis[(row, col)], sum)
            });
            for row in 0..basis.rows() {
                basis[(row, col)] = (-projection).mul_add(basis[(row, k)], basis[(row, col)]);
            }
        }
    }
    let norm = (0..basis.rows()).fold(0.0_f64, |norm, row| norm.hypot(basis[(row, col)]));
    for row in 0..basis.rows() {
        basis[(row, col)] /= norm;
    }
}

/// Keep the norm factored: a rounded subnormal norm may be too inaccurate
/// to normalize its own direction.
#[derive(Clone, Copy)]
struct RowNorm {
    scale: f64,
    unit_norm: f64,
}

impl RowNorm {
    const ZERO: Self = Self {
        scale: 0.0,
        unit_norm: 1.0,
    };

    fn is_zero(self) -> bool {
        self.scale == 0.0
    }

    fn normalize(self, value: f64) -> f64 {
        (value / self.scale) / self.unit_norm
    }

    fn at_scale(self, input_scale: f64) -> f64 {
        // Apply the factor greater than one first, avoiding intermediate underflow.
        if input_scale >= 1.0 {
            (self.scale * input_scale) * self.unit_norm
        } else {
            (self.scale * self.unit_norm) * input_scale
        }
    }
}

fn input_scale(matrix: &DenseMatrix<f64>) -> Result<f64, NumericDecompositionError> {
    let mut scale: f64 = 0.0;
    for (index, &value) in matrix.as_slice().iter().enumerate() {
        if !value.is_finite() {
            return Err(NumericDecompositionError::NonFiniteInput {
                row: index / matrix.cols(),
                col: index % matrix.cols(),
            });
        }
        scale = scale.max(value.abs());
    }
    Ok(if scale == 0.0 { 1.0 } else { scale })
}

fn require_finite(entries: &[f64]) -> Result<(), NumericDecompositionError> {
    if entries.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(NumericDecompositionError::NonFiniteFactor)
    }
}

fn reconstruction_residual(
    input: &DenseMatrix<f64>,
    scale: f64,
    mut reconstruct_scaled: impl FnMut(usize, usize) -> f64,
) -> f64 {
    let mut residual: f64 = 0.0;
    let mut norm: f64 = 0.0;
    for (index, &entry) in input.as_slice().iter().enumerate() {
        let scaled = entry / scale;
        let reconstructed = reconstruct_scaled(index / input.cols(), index % input.cols());
        residual = residual.hypot(scaled - reconstructed);
        norm = norm.hypot(scaled);
    }
    residual / if norm == 0.0 { 1.0 } else { norm }
}

fn orthogonality_error(factor: &DenseMatrix<f64>) -> f64 {
    let mut norm: f64 = 0.0;
    for i in 0..factor.cols() {
        for j in 0..=i {
            let dot = (0..factor.rows()).fold(0.0, |sum, row| {
                factor[(row, i)].mul_add(factor[(row, j)], sum)
            });
            let defect = if i == j {
                dot - 1.0
            } else {
                dot * std::f64::consts::SQRT_2
            };
            norm = norm.hypot(defect);
        }
    }
    norm
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    use symrs_core::{Expr, ExprView, int};

    use super::*;

    #[test]
    fn exact_schur_distinguishes_real_and_complex_blocks() {
        let a = rational_square([1, 0, 2, 1]);
        let schur = exact_real_schur_2x2(&a).unwrap();
        assert!(!schur.has_complex_pair);
        assert_eq!(schur.q.as_slice(), &[int(0), int(-1), int(1), int(0)]);
        assert_eq!(schur.t.as_slice(), &[int(1), int(-2), int(0), int(1)]);

        let a = rational_square([1, -2, 3, 0]);
        let schur = exact_real_schur_2x2(&a).unwrap();
        assert!(schur.has_complex_pair);
        assert_eq!(schur.q.as_slice(), &[int(1), int(0), int(0), int(1)]);
        assert_eq!(schur.t.as_slice(), &[int(1), int(-2), int(3), int(0)]);

        let a = rational_square([0, 1, 2, 0]);
        let schur = exact_real_schur_2x2(&a).unwrap();
        assert!(!schur.has_complex_pair);
        assert_eq!(schur.t[(1, 0)], int(0));
        assert_eq!(schur.t[(0, 1)], int(-1));
        assert_eq!(
            schur.t[(0, 0)],
            Expr::mul([
                Expr::from(BigRational::new(1.into(), 2.into())),
                Expr::pow_rational(int(8), BigRational::new(1.into(), 2.into())).unwrap(),
            ]),
        );
        let q = approximate(&schur.q);
        let t = approximate(&schur.t);
        assert_reconstruction(&approximate_rationals(&a), &q, &t, &q.transpose());
    }

    #[test]
    fn exact_schur_sign_test_does_not_round_tiny_complex_pair() {
        let tiny = BigRational::new(1.into(), BigInt::from(1) << 1500);
        let one = BigRational::from_integer(1.into());
        let a = DenseMatrix::new(2, 2, vec![one.clone(), -tiny.clone(), tiny, one]).unwrap();
        assert!(exact_real_schur_2x2(&a).unwrap().has_complex_pair);
    }

    #[test]
    fn exact_svd_covers_degenerate_and_irrational_cases() {
        for (entries, sigma) in [
            ([0, 0, 0, 0], [int(0), int(0)]),
            ([3, 4, 0, 0], [int(5), int(0)]),
            ([-2, 0, 0, 2], [int(2), int(2)]),
            ([0, 3, -2, 0], [int(3), int(2)]),
        ] {
            let a = rational_square(entries);
            let svd = exact_svd_2x2(&a).unwrap();
            assert_eq!(svd.singular_values, sigma);
            assert_exact_svd_approximately(&a, &svd);
        }

        let a = rational_square([1, 2, 3, -1]);
        let svd = exact_svd_2x2(&a).unwrap();
        assert!(matches!(
            svd.singular_values[0].view(),
            ExprView::RationalPow { .. }
        ));
        assert_exact_svd_approximately(&a, &svd);
    }

    #[test]
    fn schur_reconstructs_dense_inputs_and_keeps_real_block_structure() {
        let mut state = 349_u64;
        for n in 2..12 {
            for _ in 0..6 {
                let a = DenseMatrix::from_fn(n, n, |_, _| next_sample(&mut state)).unwrap();
                let schur = real_schur(&a, DecompositionOptions::default()).unwrap();
                assert!(schur.accuracy.relative_residual < 1e-13);
                assert!(schur.accuracy.orthogonality_error < 1e-13);
                assert_reconstruction(&a, &schur.q, &schur.t, &schur.q.transpose());
                assert_quasi_triangular(&schur.t);
            }
        }
    }

    #[test]
    fn schur_handles_complex_pairs_defective_blocks_and_extreme_input_scales() {
        for scale in [1.0, 1e-300, 1e300] {
            let a = DenseMatrix::new(
                4,
                4,
                [
                    0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                ]
                .map(|value| scale * value)
                .to_vec(),
            )
            .unwrap();
            let schur = real_schur(&a, DecompositionOptions::default()).unwrap();
            assert_quasi_triangular(&schur.t);
            let scaled = DenseMatrix::from_fn(4, 4, |i, j| schur.t[(i, j)] / scale).unwrap();
            assert_eq!((1..4).filter(|&i| scaled[(i, i - 1)] != 0.0).count(), 1);
            for i in 1..4 {
                if scaled[(i, i - 1)] != 0.0 {
                    assert!((scaled[(i, i - 1)] * scaled[(i - 1, i)] + 1.0).abs() < 1e-12);
                }
            }
        }
        let defective = DenseMatrix::new(2, 2, vec![1.0, 0.0, 2.0, 1.0]).unwrap();
        let schur = real_schur(&defective, DecompositionOptions::default()).unwrap();
        assert_eq!(schur.t.as_slice(), &[1.0, -2.0, 0.0, 1.0]);
    }

    #[test]
    fn thin_svd_reconstructs_wide_tall_and_rank_deficient_inputs() {
        let mut state = 23_u64;
        for (m, n) in [(5, 5), (11, 4), (4, 12), (1, 25), (25, 1), (10, 10)] {
            let a = DenseMatrix::from_fn(m, n, |_, _| next_sample(&mut state)).unwrap();
            assert_numeric_svd(&a);
        }
        let rank_one = DenseMatrix::new(
            4,
            3,
            vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0, 4.0, 8.0, 12.0],
        )
        .unwrap();
        let svd = assert_numeric_svd(&rank_one);
        assert!((svd.singular_values[0] - 420.0_f64.sqrt()).abs() < 1e-13);
        assert!(svd.singular_values[1] < 1e-13);
        assert!(svd.singular_values[2] < 1e-13);
        assert_numeric_svd(&rank_one.transpose());
        let zero = DenseMatrix::new(4, 3, vec![0.0; 12]).unwrap();
        assert_eq!(assert_numeric_svd(&zero).singular_values, [0.0; 3]);
    }

    #[test]
    fn thin_svd_preserves_resolvable_small_values_and_rejects_unrepresentable_results() {
        let diagonal = DenseMatrix::new(2, 2, vec![1.0, 0.0, 0.0, 1e-200]).unwrap();
        assert_eq!(assert_numeric_svd(&diagonal).singular_values, [1.0, 1e-200]);
        for x in [1e-310, 1e300] {
            let tall = DenseMatrix::new(2, 1, vec![3.0 * x, 4.0 * x]).unwrap();
            let svd = thin_svd(&tall, DecompositionOptions::default()).unwrap();
            assert!((svd.singular_values[0] / x - 5.0).abs() < 1e-12);
        }
        let large = DenseMatrix::new(2, 1, vec![f64::MAX; 2]).unwrap();
        assert_eq!(
            thin_svd(&large, DecompositionOptions::default()),
            Err(NumericDecompositionError::NonFiniteFactor)
        );
        let minimum = f64::from_bits(1);
        let small = DenseMatrix::new(2, 1, vec![minimum; 2]).unwrap();
        assert!(matches!(
            thin_svd(&small, DecompositionOptions::default()),
            Err(NumericDecompositionError::AccuracyNotMet { .. })
        ));
    }

    #[test]
    fn tiny_blocks_next_to_unit_entries_keep_orthonormal_directions() {
        let tiny = f64::from_bits(1);
        let a =
            DenseMatrix::new(3, 3, vec![1.0, 0.0, 0.0, 0.0, 0.0, tiny, 0.0, tiny, 0.0]).unwrap();
        let schur = real_schur(&a, DecompositionOptions::default()).unwrap();
        assert!(schur.accuracy.orthogonality_error < 1e-14);
        assert_eq!(schur.t[(2, 1)], 0.0);

        let a = DenseMatrix::new(3, 2, vec![1.0, 0.0, 0.0, tiny, 0.0, tiny]).unwrap();
        let svd = assert_numeric_svd(&a);
        assert_eq!(svd.singular_values, [1.0, tiny]);
    }

    #[test]
    fn checks_shapes_nonfinite_inputs_iteration_limits_and_accuracy() {
        let default = DecompositionOptions::default();
        let empty = DenseMatrix::new(0, 0, vec![]).unwrap();
        assert_eq!(real_schur(&empty, default).unwrap().t, empty);
        for (m, n) in [(0, 5), (5, 0)] {
            let empty = DenseMatrix::new(m, n, vec![]).unwrap();
            let svd = thin_svd(&empty, default).unwrap();
            assert_eq!((svd.u.rows(), svd.u.cols()), (m, 0));
            assert_eq!((svd.v_t.rows(), svd.v_t.cols()), (0, n));
            assert_eq!(
                real_schur(&empty, default),
                Err(NumericDecompositionError::NotSquare { rows: m, cols: n })
            );
        }
        let rank_one = DenseMatrix::new(1, 1, vec![-3.0]).unwrap();
        assert_eq!(real_schur(&rank_one, default).unwrap().t, rank_one);
        let bad = DenseMatrix::new(1, 1, vec![f64::NAN]).unwrap();
        assert_eq!(
            real_schur(&bad, default),
            Err(NumericDecompositionError::NonFiniteInput { row: 0, col: 0 })
        );
        let bad = DenseMatrix::new(1, 2, vec![0.0, f64::INFINITY]).unwrap();
        assert_eq!(
            thin_svd(&bad, default),
            Err(NumericDecompositionError::NonFiniteInput { row: 0, col: 1 })
        );
        assert_eq!(
            thin_svd(&empty, default.with_residual_tolerance(f64::NAN)),
            Err(NumericDecompositionError::InvalidTolerance)
        );
        assert_eq!(
            real_schur(&empty, default.with_orthogonality_tolerance(-1.0)),
            Err(NumericDecompositionError::InvalidTolerance)
        );

        let a = DenseMatrix::new(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 8.0, 3.0]).unwrap();
        let no_steps = default.with_max_iterations(0);
        assert_eq!(
            real_schur(&a, no_steps),
            Err(NumericDecompositionError::NonConvergence { limit: 0 })
        );
        assert_eq!(
            thin_svd(&a, no_steps),
            Err(NumericDecompositionError::NonConvergence { limit: 0 })
        );
        assert!(matches!(
            real_schur(&a, default.with_residual_tolerance(0.0)),
            Err(NumericDecompositionError::AccuracyNotMet { .. })
        ));
        assert!(matches!(
            thin_svd(&a, default.with_orthogonality_tolerance(0.0)),
            Err(NumericDecompositionError::AccuracyNotMet { .. })
        ));

        let a = DenseMatrix::new(0, 2, vec![]).unwrap();
        assert_eq!(
            exact_svd_2x2(&a),
            Err(ExactDecompositionError::NotTwoByTwo { rows: 0, cols: 2 })
        );
        assert_eq!(
            exact_real_schur_2x2(&a),
            Err(ExactDecompositionError::NotTwoByTwo { rows: 0, cols: 2 })
        );
    }

    fn assert_numeric_svd(a: &DenseMatrix<f64>) -> ThinSvd {
        let svd = thin_svd(a, DecompositionOptions::default()).unwrap();
        let k = a.rows().min(a.cols());
        assert_eq!((svd.u.rows(), svd.u.cols()), (a.rows(), k));
        assert_eq!((svd.v_t.rows(), svd.v_t.cols()), (k, a.cols()));
        assert!(svd.accuracy.relative_residual < 1e-13);
        assert!(svd.accuracy.orthogonality_error < 1e-13);
        assert!(svd.singular_values.iter().all(|&s| s >= 0.0));
        assert!(svd.singular_values.windows(2).all(|s| s[0] >= s[1]));
        assert_reconstruction(a, &svd.u, &diagonal(&svd.singular_values), &svd.v_t);
        svd
    }

    fn assert_exact_svd_approximately(a: &DenseMatrix<BigRational>, svd: &ExactSvd) {
        let u = approximate(&svd.u);
        let v_t = approximate(&svd.v_t);
        let sigma = svd.singular_values.each_ref().map(approximate_expr);
        assert!(sigma[0] >= sigma[1] && sigma[1] >= 0.0);
        assert!(orthogonality_error(&u) < 1e-13);
        assert!(orthogonality_error(&v_t.transpose()) < 1e-13);
        assert_reconstruction(&approximate_rationals(a), &u, &diagonal(&sigma), &v_t);
    }

    fn assert_reconstruction(
        original: &DenseMatrix<f64>,
        left: &DenseMatrix<f64>,
        center: &DenseMatrix<f64>,
        right: &DenseMatrix<f64>,
    ) {
        let product = left.multiply(center).unwrap().multiply(right).unwrap();
        let relative_residual = original
            .as_slice()
            .iter()
            .zip(product.as_slice())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
            / original
                .as_slice()
                .iter()
                .map(|a| a.powi(2))
                .sum::<f64>()
                .sqrt()
                .max(1.0);
        assert!(relative_residual < 1e-13, "residual = {relative_residual}");
    }

    fn assert_quasi_triangular(t: &DenseMatrix<f64>) {
        let mut previous_block = false;
        for row in 1..t.rows() {
            for col in 0..row - 1 {
                assert_eq!(t[(row, col)], 0.0);
            }
            let block = t[(row, row - 1)] != 0.0;
            assert!(!(block && previous_block));
            if block {
                let half_diff = (t[(row, row)] - t[(row - 1, row - 1)]) * 0.5;
                let a = t[(row - 1, row)];
                let b = t[(row, row - 1)];
                assert_ne!(a.is_sign_negative(), b.is_sign_negative());
                assert!(half_diff.abs() < a.abs().sqrt() * b.abs().sqrt());
            }
            previous_block = block;
        }
    }

    fn diagonal(values: &[f64]) -> DenseMatrix<f64> {
        DenseMatrix::from_fn(values.len(), values.len(), |i, j| {
            if i == j { values[i] } else { 0.0 }
        })
        .unwrap()
    }

    fn rational_square(values: [i64; 4]) -> DenseMatrix<BigRational> {
        DenseMatrix::new(
            2,
            2,
            values
                .into_iter()
                .map(|x| BigRational::from_integer(x.into()))
                .collect(),
        )
        .unwrap()
    }

    fn approximate_rationals(a: &DenseMatrix<BigRational>) -> DenseMatrix<f64> {
        DenseMatrix::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)].to_f64().unwrap()).unwrap()
    }

    fn approximate(a: &DenseMatrix<Expr>) -> DenseMatrix<f64> {
        DenseMatrix::from_fn(a.rows(), a.cols(), |i, j| approximate_expr(&a[(i, j)])).unwrap()
    }

    fn approximate_expr(expr: &Expr) -> f64 {
        match expr.view() {
            ExprView::Rational(value) => value.to_f64().unwrap(),
            ExprView::Add(terms) => terms.iter().map(approximate_expr).sum(),
            ExprView::Mul(factors) => factors.iter().map(approximate_expr).product(),
            ExprView::Pow { base, exponent } => {
                approximate_expr(base).powi(exponent.to_i32().unwrap())
            }
            ExprView::RationalPow { base, exponent } => {
                approximate_expr(base).powf(exponent.to_f64().unwrap())
            }
            _ => panic!("expected a closed radical expression, got {expr}"),
        }
    }

    fn next_sample(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        f64::from((*state >> 32) as i32) / f64::from(i32::MAX)
    }
}
