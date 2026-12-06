//! Symmetric Jacobi rotations for PSD separation in the dense Gram lift.

pub(super) struct Spectrum {
    pub(super) lower: f64,
    pub(super) direction: Vec<f64>,
    pub(super) rayleigh: f64,
}

pub(super) fn probe(matrix: &[f64], order: usize, tolerance: f64) -> Option<Spectrum> {
    let scale = matrix.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let scale = if scale > 0.0 { scale } else { 1.0 };
    let mut work: Vec<_> = matrix.iter().map(|x| x / scale).collect();
    let mut vectors = vec![0.0; order * order];
    for i in 0..order {
        vectors[i * order + i] = 1.0;
    }
    let threshold = (tolerance / scale / (8 * order) as f64).max(f64::EPSILON);
    for _ in 0..32 {
        let mut rotated = false;
        for p in 0..order {
            for q in p + 1..order {
                if work[p * order + q].abs() > threshold {
                    rotate(&mut work, &mut vectors, order, p, q);
                    rotated = true;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let lowest = (0..order).min_by(|&i, &j| work[i * order + i].total_cmp(&work[j * order + j]))?;
    let lower = work
        .chunks_exact(order)
        .enumerate()
        .map(|(i, row)| {
            let radius: f64 = row
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, x)| x.abs())
                .sum();
            row[i] - radius
        })
        .fold(f64::INFINITY, f64::min)
        * scale;
    let direction: Vec<_> = (0..order).map(|i| vectors[i * order + lowest]).collect();
    let rayleigh = matrix
        .chunks_exact(order)
        .zip(&direction)
        .map(|(row, v)| {
            v * row
                .iter()
                .zip(&direction)
                .map(|(a, w)| (a / scale) * w)
                .sum::<f64>()
        })
        .sum::<f64>()
        * scale;
    (lower.is_finite() && rayleigh.is_finite()).then_some(Spectrum {
        lower,
        direction,
        rayleigh,
    })
}

fn rotate(a: &mut [f64], vectors: &mut [f64], order: usize, p: usize, q: usize) {
    let off = a[p * order + q];
    let gap = 0.5 * (a[q * order + q] - a[p * order + p]);
    let t = off / (gap + gap.hypot(off).copysign(gap));
    let c = 1.0 / 1.0_f64.hypot(t);
    let s = t * c;
    a[p * order + p] -= t * off;
    a[q * order + q] += t * off;
    a[p * order + q] = 0.0;
    a[q * order + p] = 0.0;
    for i in 0..order {
        if i != p && i != q {
            let (left, right) = rotated_columns(a[i * order + p], a[i * order + q], c, s);
            a[i * order + p] = left;
            a[p * order + i] = left;
            a[i * order + q] = right;
            a[q * order + i] = right;
        }
        let (left, right) = rotated_columns(vectors[i * order + p], vectors[i * order + q], c, s);
        vectors[i * order + p] = left;
        vectors[i * order + q] = right;
    }
}

fn rotated_columns(left: f64, right: f64, c: f64, s: f64) -> (f64, f64) {
    (c * left - s * right, s * left + c * right)
}
