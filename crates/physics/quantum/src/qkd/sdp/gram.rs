//! Factor the constraint Gram operator without forming normal equations.

use super::matrix::norm;

pub(super) struct GramFactor {
    columns: Vec<Vec<f64>>,
    tau: Vec<f64>,
    scales: Vec<f64>,
    rows: usize,
}

impl GramFactor {
    pub(super) fn factor(mut columns: Vec<Vec<f64>>, rows: usize) -> Option<Self> {
        if columns.len() > rows {
            return None;
        }
        let mut scales = Vec::with_capacity(columns.len());
        for column in &mut columns {
            let length = norm(column);
            if length == 0.0 || !length.is_finite() {
                return None;
            }
            let scale = length.recip();
            for v in column {
                *v *= scale;
            }
            scales.push(scale);
        }
        let mut tau = Vec::with_capacity(columns.len());
        for i in 0..columns.len() {
            let (left, right) = columns.split_at_mut(i + 1);
            let reflector = &mut left[i][i..];
            let lead = reflector[0];
            let length = norm(reflector);
            if length <= f64::EPSILON * rows as f64 {
                return None;
            }
            let diagonal = -length.copysign(lead);
            let t = (diagonal - lead) / diagonal;
            for v in &mut reflector[1..] {
                *v /= lead - diagonal;
            }
            reflector[0] = diagonal;
            tau.push(t);
            for next in right {
                reflect(reflector, t, &mut next[i..]);
            }
        }
        Some(Self {
            columns,
            tau,
            scales,
            rows,
        })
    }

    /// Solve Bᵀ B y = rhs and return both y and B y. Compute B y from Q
    /// directly so ill-conditioned multipliers do not cancel in the matrix step.
    pub(super) fn solve(&self, rhs: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut work = vec![0.0; self.rows];
        for (i, (column, scale)) in self.columns.iter().zip(&self.scales).enumerate() {
            work[i] = (rhs[i] * scale - dot(&column[..i], &work[..i])) / column[i];
        }
        let mut y = work[..rhs.len()].to_vec();
        for i in (0..y.len()).rev() {
            y[i] /= self.columns[i][i];
            let (before, at) = y.split_at_mut(i);
            for (prev, r) in before.iter_mut().zip(&self.columns[i]) {
                *prev = (-at[0]).mul_add(*r, *prev);
            }
            at[0] *= self.scales[i];
            reflect(&self.columns[i][i..], self.tau[i], &mut work[i..]);
        }
        (y, work)
    }
}

fn reflect(reflector: &[f64], tau: f64, vector: &mut [f64]) {
    let amount = tau * (vector[0] + dot(&reflector[1..], &vector[1..]));
    vector[0] -= amount;
    for (x, v) in vector[1..].iter_mut().zip(&reflector[1..]) {
        *x = (-amount).mul_add(*v, *x);
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
