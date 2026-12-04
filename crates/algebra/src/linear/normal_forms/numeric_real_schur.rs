//! Real Schur reduction by Hessenberg similarity and implicit shifted QR.

use super::{
    DecompositionAccuracy, DecompositionOptions, DenseMatrix, NumericDecompositionError,
    input_scale, orthogonality_error, reconstruction_residual, require_finite,
};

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
    reduce_hessenberg(&mut h, &mut q);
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

fn reduce_hessenberg(h: &mut DenseMatrix<f64>, q: &mut DenseMatrix<f64>) {
    let n = h.rows();
    let mut work = vec![0.0; n];
    for col in 0..n.saturating_sub(2) {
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
